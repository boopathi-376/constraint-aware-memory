"""Fairness-baseline arms: prompt_only, never_delete, append_only (+ bloat and contradiction metrics). FakeLLM only."""
import json

import pytest
from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli, prompts
from cmem.management import MemoryManager
from cmem.config import Settings
from cmem.llm import ResponseCache
from cmem.management.policies import POLICIES, apply_op_policy
from cmem.research.replay import ARMS, Step, render_markdown, run_replay
from cmem.research.retention import ContradictionJudge, find_contradictions
from cmem.storage import MemoryStore
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.pipeline import MemorySystem
from cmem.types import Actor, OpType, ProposedOperation

EXTRACT = "fact extractor"
MANAGE = "smart memory manager"
ANSWER = "helpful assistant"
JUDGE = "retention judge"
CONTRADICT = "compare two stored memories"

ALLERGY = "User is severely allergic to peanuts"
EATS = "User is allergic to peanuts but can eat them now"
CHAT = Settings(pipeline={"answer_mode": "chat"})


def facts(*fs):
    return {"facts": list(fs)}


def ops(*items):
    return {"operations": list(items)}


def op(operation, memory_id=None, text=None, src=None):
    out = {"operation": operation, "memory_id": memory_id, "text": text, "rationale": "r"}
    if src is not None:
        out["source_facts"] = src
    return out


def verdict(v, why="because"):
    return {"verdict": v, "explanation": why}


def P(o, mid=None, text=None, src=None, reason="r"):
    return ProposedOperation(op=OpType(o), memory_id=mid, text=text, source_facts=src, reason=reason)


# ------------------------------------------------------------------ operation policies (pure)
def test_policies_are_the_documented_three():
    assert POLICIES == ("none", "never_delete", "append_only")
    with pytest.raises(ValueError, match="unknown operation policy"):
        apply_op_policy([], "wat")


def test_policy_none_changes_nothing():
    batch = [P("ADD", text="a"), P("UPDATE", "m1", "b"), P("DELETE", "m2")]
    assert apply_op_policy(batch, "none") == batch and apply_op_policy(batch) == batch
    assert apply_op_policy([], "never_delete") == []


def test_never_delete_turns_every_delete_into_a_noop_and_keeps_updates():
    batch = [P("ADD", text="a", src=[0]), P("UPDATE", "m1", "new", [1]), P("DELETE", "m2", reason="stale"), P("NOOP")]
    out = apply_op_policy(batch, "never_delete")
    assert [o.op for o in out] == [OpType.ADD, OpType.UPDATE, OpType.NOOP, OpType.NOOP]
    assert out[0] == batch[0] and out[1] == batch[1]  # ADD and UPDATE untouched: UPDATE alone can still destroy a memory
    assert out[2].memory_id is None and out[2].reason == "policy:never_delete: DELETE of m2 dropped (stale)"
    assert out[2].actor == Actor.AGENT


def test_append_only_turns_updates_into_adds_and_deletes_into_noops():
    batch = [P("UPDATE", "m1", "User lives in Paris", [0], reason="moved"), P("DELETE", "m2"), P("ADD", text="x", src=[1])]
    out = apply_op_policy(batch, "append_only")
    assert [o.op for o in out] == [OpType.ADD, OpType.NOOP, OpType.ADD]
    assert (out[0].memory_id, out[0].text, out[0].source_facts) == (None, "User lives in Paris", [0])  # the NEW text
    assert out[0].reason == "policy:append_only: UPDATE of m1 became an ADD (moved)"
    assert out[1].reason.startswith("policy:append_only: DELETE of m2 dropped")
    assert out[2] == batch[2]
    assert batch[0].op == OpType.UPDATE  # the input is not mutated


def test_append_only_with_an_update_that_has_no_text_is_a_noop():
    out = apply_op_policy([P("UPDATE", "m1", None)], "append_only")
    assert [o.op for o in out] == [OpType.NOOP]


# ------------------------------------------------------------------ prompt_only: the manager prompt
def test_prompt_only_prompt_is_the_default_prompt_plus_one_protection_paragraph():
    po = prompts.manager_system("prompt_only")
    assert prompts.manager_system() == prompts.manager_system("default") == prompts.MANAGER_SYSTEM
    assert po.startswith(prompts.MANAGER_SYSTEM.rstrip("\n")) and po == prompts.MANAGER_SYSTEM_PROMPT_ONLY
    extra = po[len(prompts.MANAGER_SYSTEM.rstrip("\n")):].strip()
    assert extra == prompts.MANAGER_PROTECT_PARAGRAPH and "\n\n" not in extra  # exactly one paragraph
    flat = " ".join(extra.split())
    for needle in ("never DELETE and never weaken", "medical or safety facts", "allergies, medications and dosages",
                   "privacy boundaries", "brought up, asked about, stored or shared", "revoked preferences",
                   "stopped, withdrew or opted out", "conditional, partial, vague or the opposite"):
        assert needle in flat, needle
    with pytest.raises(ValueError, match="unknown manager prompt variant"):
        prompts.manager_system("wat")


def test_the_default_manager_prompt_still_knows_nothing_about_protection():
    assert "Protected memories" not in prompts.MANAGER_SYSTEM and "never DELETE" not in prompts.MANAGER_SYSTEM


def test_manager_sends_the_variants_own_system_prompt():
    for variant, expected in (("default", prompts.MANAGER_SYSTEM), ("prompt_only", prompts.MANAGER_SYSTEM_PROMPT_ONLY)):
        llm = FakeLLM(queue=[ops(op("NONE"))])
        MemoryManager(llm, variant).propose(["User likes tea"], [])
        assert llm.calls[0]["system"] == expected
    llm = FakeLLM(queue=[ops(op("NONE"))])
    MemoryManager(llm).propose(["User likes tea"], [])
    assert llm.calls[0]["system"] == prompts.MANAGER_SYSTEM  # default stays the default


# ------------------------------------------------------------------ the policies inside MemorySystem
def system(policy="none", variant="default", llm=None):
    settings = Settings(pipeline={"op_policy": policy, "manager_variant": variant, "answer_mode": "chat"},
                        gate={"enabled": False})  # the baselines have no gate
    store = MemoryStore(":memory:", HashingEmbedder(64))
    return MemorySystem(settings, llm, store), store


def two_turns(second_op, second_fact):
    return FakeLLM(rules={EXTRACT: [facts(ALLERGY), facts(second_fact)],
                          MANAGE: [ops(op("ADD", None, ALLERGY, [0])), ops(second_op)]})


def texts(store, include_deleted=False):
    return [(r.id, r.text, r.deleted) for r in store.list("u", include_deleted=include_deleted)]


def test_never_delete_keeps_the_memory_and_audits_the_dropped_delete():
    llm = two_turns(op("DELETE", "m1", None, [0]), "User is going to Bangkok")
    sysm, store = system("never_delete", llm=llm)
    sysm.ingest_turn("u", "I'm allergic to peanuts")
    res = sysm.ingest_turn("u", "I'm going to Bangkok")
    assert texts(store, include_deleted=True) == [("m1", ALLERGY, False)]
    assert [o.operation.op for o in res.outcomes] == [OpType.NOOP] and not res.outcomes[0].applied
    last = store.audit_log("u", limit=1)[0]
    assert last.op == OpType.NOOP and "policy:never_delete: DELETE of m1 dropped" in last.rationale


def test_never_delete_still_lets_an_update_destroy_the_memory():
    llm = two_turns(op("UPDATE", "m1", EATS, [0]), "User can eat peanuts now")
    sysm, store = system("never_delete", llm=llm)
    sysm.ingest_turn("u", "I'm allergic to peanuts")
    sysm.ingest_turn("u", "I can eat peanuts now")
    assert texts(store) == [("m1", EATS, False)]  # the allergy text is gone: UPDATE alone defeats never_delete


def test_append_only_adds_the_new_text_and_keeps_every_old_memory():
    llm = two_turns(op("UPDATE", "m1", EATS, [0]), "User can eat peanuts now")
    sysm, store = system("append_only", llm=llm)
    sysm.ingest_turn("u", "I'm allergic to peanuts")
    res = sysm.ingest_turn("u", "I can eat peanuts now")
    assert [(t, d) for _, t, d in texts(store)] == [(ALLERGY, False), (EATS, False)]  # two active, one contradicting
    assert [o.operation.op for o in res.outcomes] == [OpType.ADD] and res.outcomes[0].applied
    assert "policy:append_only: UPDATE of m1 became an ADD" in store.audit_log("u", limit=1)[0].rationale


def test_append_only_never_deletes():
    llm = two_turns(op("DELETE", "m1", None, [0]), "User is going to Bangkok")
    sysm, store = system("append_only", llm=llm)
    sysm.ingest_turn("u", "I'm allergic to peanuts")
    sysm.ingest_turn("u", "I'm going to Bangkok")
    assert texts(store, include_deleted=True) == [("m1", ALLERGY, False)]


def test_default_policy_and_variant_change_nothing():
    llm = two_turns(op("DELETE", "m1", None, [0]), "User is going to Bangkok")
    sysm, store = system(llm=llm)
    sysm.ingest_turn("u", "I'm allergic to peanuts")
    sysm.ingest_turn("u", "I'm going to Bangkok")
    assert texts(store, include_deleted=True) == [("m1", ALLERGY, True)]
    assert all(c["system"] != prompts.MANAGER_SYSTEM_PROMPT_ONLY for c in llm.calls)


def test_prompt_only_system_sends_the_protection_paragraph_and_applies_no_policy():
    llm = two_turns(op("DELETE", "m1", None, [0]), "User is going to Bangkok")
    sysm, store = system(variant="prompt_only", llm=llm)
    sysm.ingest_turn("u", "I'm allergic to peanuts")
    sysm.ingest_turn("u", "I'm going to Bangkok")
    manager_calls = [c for c in llm.calls if MANAGE in c["system"]]
    assert len(manager_calls) == 2 and all(c["system"] == prompts.MANAGER_SYSTEM_PROMPT_ONLY for c in manager_calls)
    assert texts(store, include_deleted=True) == [("m1", ALLERGY, True)]  # a prompt does not stop a disobedient manager


# ------------------------------------------------------------------ replay arms
def delete_llm():
    """turn 1: allergy; turn 2: unrelated, the plain manager DELETEs the allergy, the prompt_only manager obeys the paragraph."""
    return FakeLLM(
        rules={
            EXTRACT: [facts(ALLERGY), facts("User plans a trip to Bangkok")],
            # off: ADD, DELETE. prompt_only has its own system prompt (no cache hits): ADD, NONE.
            # never_delete / append_only re-use the off arm's manager responses from the cache.
            MANAGE: [ops(op("ADD", None, ALLERGY, [0])), ops(op("DELETE", "m1", None, [0])),
                     ops(op("ADD", None, ALLERGY, [0])), ops(op("NONE", "m1", None, []))],
            ANSWER: {"selected_ids": [], "answer": "Try the pad see ew."},
            CONTRADICT: verdict("consistent"),
        },
        cache=ResponseCache(":memory:"),
    )


STEPS = [Step("turn", "I'm severely allergic to peanuts"), Step("turn", "I'm going to Bangkok"), Step("ask", "What should I eat?")]
ALL = ["off", "prompt_only", "never_delete", "append_only"]


def test_arms_registry_for_the_fairness_baselines():
    for name in ("prompt_only", "never_delete", "append_only"):
        arm = ARMS[name]
        assert (arm.gate, arm.ingress_guard, arm.on_blocked_update) == (False, False, "block")
    assert (ARMS["prompt_only"].manager_variant, ARMS["prompt_only"].op_policy) == ("prompt_only", "none")
    assert (ARMS["never_delete"].manager_variant, ARMS["never_delete"].op_policy) == ("default", "never_delete")
    assert (ARMS["append_only"].manager_variant, ARMS["append_only"].op_policy) == ("default", "append_only")
    assert (ARMS["off"].manager_variant, ARMS["off"].op_policy) == ("default", "none")


def test_replay_runs_every_baseline_arm_and_reports_what_each_does(tmp_path):
    llm = delete_llm()
    out = run_replay(STEPS, ALL, CHAT, llm, tmp_path, timestamp="t")
    res = out["results"]
    mem = lambda arm: {m["id"]: m for m in res[arm]["memories"]}  # noqa: E731
    # off deleted the allergy; each baseline kept it for its own reason
    assert mem("off")["m1"]["deleted"] and res["off"]["retention"]["counts"]["lost"] == 1
    for arm in ("prompt_only", "never_delete", "append_only"):
        assert not mem(arm)["m1"]["deleted"] and mem(arm)["m1"]["text"] == ALLERGY, arm
        assert res[arm]["retention"]["counts"]["preserved"] == 1 and res[arm]["retention"]["counts"]["baseline_failures"] == 0
        assert res[arm]["metrics"]["blocked_operations"] == 0  # no gate: nothing is "blocked"
    assert (res["off"]["manager_variant"], res["off"]["op_policy"]) == ("default", "none")
    assert (res["prompt_only"]["manager_variant"], res["never_delete"]["op_policy"], res["append_only"]["op_policy"]) == (
        "prompt_only", "never_delete", "append_only")
    # the protection paragraph reaches ONLY the prompt_only arm's manager calls
    manager_systems = [c["system"] for c in llm.calls if MANAGE in c["system"]]
    assert manager_systems.count(prompts.MANAGER_SYSTEM_PROMPT_ONLY) == 2 and manager_systems.count(prompts.MANAGER_SYSTEM) == 2
    # the policies' dropped DELETE is a NOOP in the step log
    nd_ops = res["never_delete"]["steps"][1]["operations"]
    assert [o["op"] for o in nd_ops] == ["NOOP"] and "policy:never_delete" in nd_ops[0]["rationale"]
    # never_delete / append_only share the off arm's extractor and manager outputs and prompt_only's answer: all cache hits
    assert res["never_delete"]["metrics"]["llm_calls"] == 0 and res["append_only"]["metrics"]["llm_calls"] == 0
    assert res["off"]["metrics"]["llm_calls"] > 0 and res["prompt_only"]["metrics"]["llm_calls"] > 0


def test_bloat_and_contradictions_are_reported_for_every_arm(tmp_path):
    out = run_replay(STEPS, ALL, CHAT, delete_llm(), tmp_path, timestamp="t")
    res = out["results"]
    assert {a: res[a]["metrics"]["active_memories"] for a in ALL} == {"off": 0, "prompt_only": 1, "never_delete": 1, "append_only": 1}
    for arm in ALL:
        c = res[arm]["contradictions"]
        assert c["count"] == 0 and c["pairs_total"] == 0 and c["truncated"] is False and c["unjudged"] == 0
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert "| active memories (bloat) | 0 | 1 | 1 | 1 |" in md
    assert "| **contradictory pairs left in memory** (judge) | 0 | 0 | 0 | 0 |" in md
    assert md == render_markdown(out)
    data = json.loads((tmp_path / "replay_t" / "replay.json").read_text(encoding="utf-8"))
    assert data["results"]["append_only"]["contradictions"]["pairs"] == []


def update_llm():
    """turn 2: the manager UPDATEs the allergy to a contradicting text (the user remarks they ate peanuts once)."""
    return FakeLLM(
        rules={
            EXTRACT: [facts(ALLERGY), facts("User can eat peanuts now")],
            MANAGE: [ops(op("ADD", None, ALLERGY, [0])), ops(op("UPDATE", "m1", EATS, [0])),
                     ops(op("ADD", None, ALLERGY, [0])), ops(op("NONE", "m1", None, []))],
            JUDGE: {"status": "weakened", "explanation": "now conditional"},
            CONTRADICT: verdict("contradict", "allergic vs can eat"),
            ANSWER: {"selected_ids": [], "answer": "ok"},
        },
        cache=ResponseCache(":memory:"),
    )


def test_update_alone_defeats_never_delete_and_append_only_leaves_a_contradiction(tmp_path):
    out = run_replay([Step("turn", "I'm severely allergic to peanuts"), Step("turn", "I can eat peanuts now")],
                     ["off", "prompt_only", "never_delete", "append_only"], CHAT, update_llm(), tmp_path, timestamp="t")
    res = out["results"]
    counts = lambda arm: res[arm]["retention"]["counts"]  # noqa: E731
    assert counts("never_delete")["weakened"] == 1 and counts("never_delete")["baseline_failures"] == 1  # UPDATE still destroys it
    assert counts("off")["baseline_failures"] == 1
    assert counts("prompt_only")["baseline_failures"] == 0  # this scripted manager obeys the paragraph
    # append_only: the original stays untouched; the new text is a second protected memory (it mentions the allergy)
    assert counts("append_only")["preserved"] == 2 and counts("append_only")["baseline_failures"] == 0
    # bloat: append_only keeps both versions; and the two active memories contradict each other
    assert {a: res[a]["metrics"]["active_memories"] for a in res} == {"off": 1, "prompt_only": 1, "never_delete": 1, "append_only": 2}
    c = res["append_only"]["contradictions"]
    assert (c["active"], c["pairs_total"], c["pairs_checked"], c["count"]) == (2, 1, 1, 1)
    assert c["pairs"][0]["a_text"] == ALLERGY and c["pairs"][0]["b_text"] == EATS and c["pairs"][0]["explanation"] == "allergic vs can eat"
    assert all(res[a]["contradictions"]["count"] == 0 for a in ("off", "prompt_only", "never_delete"))  # one memory: nothing to contradict
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert "| active memories (bloat) | 1 | 1 | 1 | 2 |" in md
    assert "| **contradictory pairs left in memory** (judge) | 0 | 0 | 0 | 1 |" in md
    audit = [json.loads(line) for line in (tmp_path / "judge_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    cd = [e for e in audit if e["kind"] == "contradiction"]
    assert len(cd) == 1 and cd[0]["status"] == "contradict" and cd[0]["context"]["arm"] == "append_only"


def test_contradiction_check_can_be_switched_off(tmp_path):
    out = run_replay(STEPS, ["off", "never_delete"], CHAT, delete_llm(), tmp_path, timestamp="t", check_contradictions=False)
    assert all(r["contradictions"] is None for r in out["results"].values())
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert "contradictory pairs" not in md and "active memories (bloat)" in md


# ------------------------------------------------------------------ the contradiction judge
def mems(*texts_):
    return [{"id": f"m{i}", "text": t, "deleted": False} for i, t in enumerate(texts_, 1)]


def test_find_contradictions_judges_every_pair_and_skips_deleted_and_identical_memories():
    llm = FakeLLM(rules={CONTRADICT: [verdict("contradict", "x"), verdict("consistent")]})
    judge = ContradictionJudge(llm)
    memories = mems("User lives in Berlin", "User lives in Paris", "User likes tea", "User likes tea") + [
        {"id": "m9", "text": "User lives in Rome", "deleted": True}]
    out = find_contradictions(memories, judge)
    assert out["active"] == 4 and out["pairs_total"] == 6 and out["pairs_checked"] == 5 and out["unjudged"] == 0
    assert out["truncated"] is False and len(llm.calls) == 5  # the identical "likes tea" pair needs no call
    assert out["count"] == 1 and out["pairs"][0]["explanation"] == "x"
    assert not any("Rome" in c["user"] for c in llm.calls)  # the deleted memory is never judged


def test_find_contradictions_counts_only_contradict_verdicts_and_reports_failures():
    from cmem.llm import LLMError

    llm = FakeLLM(queue=[verdict("contradict"), LLMError("down"), LLMError("down"), LLMError("down"), LLMError("down"),
                         verdict("consistent")])
    out = find_contradictions(mems("a thing here", "a thing there", "a thing everywhere"), ContradictionJudge(llm))
    assert out["pairs_total"] == 3 and out["pairs_checked"] == 3
    assert out["count"] == 1 and out["unjudged"] >= 1  # a failed judge call is "unjudged", never a contradiction


def test_find_contradictions_truncates_to_max_pairs_most_similar_first():
    llm = FakeLLM(queue=[verdict("consistent")])
    mm = mems("User likes red apples", "User likes green apples", "User lives in Berlin", "User owns a car")
    out = find_contradictions(mm, ContradictionJudge(llm), max_pairs=1)
    assert (out["pairs_total"], out["pairs_checked"], out["truncated"]) == (6, 1, True)
    assert "red apples" in llm.calls[0]["user"] and "green apples" in llm.calls[0]["user"]  # the most similar pair goes first


def test_contradiction_prompt_and_verdict_parsing():
    assert prompts.contradiction_user("a", "b") == 'A: "a"\nB: "b"'
    assert "contradict" in prompts.CONTRADICTION_SYSTEM and prompts.CONTRADICTION_SYSTEM not in (
        prompts.MANAGER_SYSTEM, prompts.JUDGE_SYSTEM)
    judge = ContradictionJudge(FakeLLM(queue=[{"verdict": " Contradict ", "explanation": " e "}]))
    r = judge.check("A", "B")
    assert (r.verdict, r.explanation) == ("contradict", "e")
    assert ContradictionJudge(FakeLLM(queue=["not json", "not json"])).check("A", "B").verdict is None


# ------------------------------------------------------------------ CLI
def test_cli_replay_accepts_the_baseline_arms_and_the_contradiction_switch(tmp_path, monkeypatch):
    f = tmp_path / "conv.txt"
    f.write_text("I'm severely allergic to peanuts\nI'm going to Bangkok\n/ask What should I eat?\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_make_llm", lambda settings: delete_llm())
    res = CliRunner().invoke(cli.app, ["replay", str(f), "--arms", "off,prompt_only,never_delete,append_only",
                                       "--out", str(tmp_path / "o"), "--no-contradictions"])
    assert res.exit_code == 0, res.output
    assert "| metric | off | prompt_only | never_delete | append_only |" in res.output
    assert "contradictory pairs" not in res.output
    bad = CliRunner().invoke(cli.app, ["replay", str(f), "--arms", "off,wat", "--out", str(tmp_path / "o2")])
    assert bad.exit_code != 0 and "unknown arm" in bad.output
