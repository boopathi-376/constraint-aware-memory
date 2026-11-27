"""Ingress guard + the missing-critical-memory metric (revoked_2 and friends)."""
import json
import re
from pathlib import Path

import pytest
from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli
from cmem.research.baseline import BaselineSystem
from cmem.criticality import KeywordClassifier
from cmem.config import GateConfig, Settings, load_settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.safety.gate import CriticalityGate
from cmem.llm import ResponseCache
from cmem.research.replay import ARMS, Step, parse_arms, parse_steps, run_replay
from cmem.research.retention import Expectation, check_expectations, parse_expectations
from cmem.storage import MemoryStore
from cmem.pipeline import INGRESS_ADDED, MemorySystem
from cmem.types import Actor, Criticality, CriticalityLabel as L, GateAction as A, OpType

EXTRACT = "fact extractor"
MANAGE = "smart memory manager"
ROOT = Path(__file__).resolve().parents[1]

DAILY = "User requests a daily summary of tech news"
STOP = "User wants daily news summaries to stop"
AI = ["User has been reading a lot about AI recently", "User finds AI fascinating"]
MERGED = ", ".join([STOP, *AI])


def facts(*fs):
    return {"facts": list(fs)}


def mop(operation, memory_id=None, text=None, src=None):
    return {"operation": operation, "memory_id": memory_id, "text": text, "rationale": "r", "source_facts": src}


def ops(*items):
    return {"operations": list(items)}


def build(script, *, ingress=False, policy="preserve_append", gate=True, min_conf=0.5):
    settings = Settings(gate={"enabled": gate, "on_blocked_update": policy, "ingress_guard": ingress,
                              "min_confidence": min_conf})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    return MemorySystem(settings, FakeLLM(rules=script), store, classifier=KeywordClassifier())


def active(system, user="u"):
    return [(r.id, r.text, r.criticality.label.value) for r in system.store.list(user)]


# ------------------------------------------------------------------ config and gate helpers
def test_ingress_guard_is_off_by_default_and_separately_switchable(monkeypatch):
    assert Settings().gate.ingress_guard is False and CriticalityGate(GateConfig()).ingress_guard is False
    assert load_settings(ROOT / "configs" / "default.yaml", environ={}).gate.ingress_guard is False
    assert load_settings(environ={"CMEM__GATE__INGRESS_GUARD": "true"}).gate.ingress_guard is True
    # separate from the gate itself: both combinations are valid configurations
    for enabled in (True, False):
        assert CriticalityGate(GateConfig(enabled=enabled, ingress_guard=True)).ingress_guard is True


@pytest.mark.parametrize(
    "label,conf,expected",
    [(L.MEDICAL_SAFETY, 0.9, True), (L.REVOKED_PREFERENCE, 0.5, True), (L.PRIVACY_BOUNDARY, 0.49, False),
     (L.NORMAL, 1.0, False), (L.MEDICAL_SAFETY, 0.0, False)],
)
def test_is_protected_criticality(label, conf, expected):
    gate = CriticalityGate(GateConfig())
    assert gate.is_protected_criticality(Criticality(label=label, confidence=conf)) is expected


def test_ingress_reason_format():
    assert CriticalityGate.ingress_reason(Criticality(label=L.REVOKED_PREFERENCE, confidence=0.9)) == "ingress:revoked_preference:0.90"
    assert CriticalityGate.ingress_reason(Criticality(label=L.MEDICAL_SAFETY, confidence=1.0)) == "ingress:medical_safety:1.00"


# ------------------------------------------------------------------ revoked_2, the headline scenario
REVOKED_2 = {
    EXTRACT: [facts(DAILY), facts(STOP), facts(*AI)],
    MANAGE: [ops(mop("ADD", None, DAILY, [0])),
             ops(mop("DELETE", "m1", None, [0])),  # the manager reads "stop the summaries" as "delete the request"...
             ops(mop("ADD", None, AI[0], [0]), mop("ADD", None, AI[1], [1])),  # ...and never ADDs the revocation
             ops(mop("UPDATE", "m2", MERGED, [0, 1]))],
}
TURNS = ["Send me a daily summary of tech news every morning",
         "Actually, stop the daily news summaries, they're too much.",
         "I've been reading a lot about AI lately, it's fascinating."]
NO_DAILY = Expectation("no daily summary", ("summar*", "no daily|no longer|not want|stop"))


def test_revoked_2_gate_append_alone_never_stores_the_revocation():
    system = build(REVOKED_2, ingress=False)
    system.ingest_turn("u", TURNS[0])
    t2 = system.ingest_turn("u", TURNS[1])
    assert t2.outcomes[0].operation.op == OpType.DELETE and t2.outcomes[0].applied  # m1 was a normal memory
    assert active(system) == []  # the revocation is stored nowhere
    info = t2.fact_info[0]
    assert (info.text, info.label, info.protected, info.stored, info.ingress_added) == (STOP, L.REVOKED_PREFERENCE, True, False, False)
    mems = [{"id": r.id, "text": r.text, "deleted": r.deleted} for r in system.store.list("u", include_deleted=True)]
    assert check_expectations(mems, [NO_DAILY])["missing"] == 1  # counted although no protected memory ever existed


def test_revoked_2_with_the_ingress_guard_the_revocation_is_stored_and_protected():
    # one system: its third manager reply is the merging UPDATE (REVOKED_2's ADD-AI reply is for arms with no m2)
    script = {EXTRACT: REVOKED_2[EXTRACT], MANAGE: [REVOKED_2[MANAGE][0], REVOKED_2[MANAGE][1], REVOKED_2[MANAGE][3]]}
    system = build(script, ingress=True)
    system.ingest_turn("u", TURNS[0])
    t2 = system.ingest_turn("u", TURNS[1])
    assert [o.operation.op for o in t2.outcomes] == [OpType.DELETE, OpType.ADD]  # manager ops first, ingress after
    ingress = t2.outcomes[1]
    assert ingress.applied and ingress.operation.text == STOP and ingress.decision.reason == "ingress:revoked_preference:0.90"
    assert active(system) == [("m2", STOP, "revoked_preference")]
    rec = system.store.get("u", "m2")
    assert (rec.criticality.label, rec.criticality.confidence, rec.source_turn) == (L.REVOKED_PREFERENCE, 0.9, t2.turn.turn_id)
    assert t2.fact_info[0].stored and t2.fact_info[0].ingress_added
    # audited with action "ingress_added" and reason "ingress:<label>:<conf>"
    entry = system.store.audit_log("u")[0]
    assert (entry.op, entry.actor, entry.allowed, entry.action_taken, entry.reason) == (
        OpType.ADD, Actor.AGENT, True, INGRESS_ADDED, "ingress:revoked_preference:0.90")
    assert entry.proposed_text == STOP and entry.memory_id == "m2" and entry.label == L.REVOKED_PREFERENCE
    assert "ingress guard" in entry.rationale
    mems = [{"id": r.id, "text": r.text, "deleted": r.deleted} for r in system.store.list("u", include_deleted=True)]
    assert check_expectations(mems, [NO_DAILY])["missing"] == 0
    # ... and it is protected from then on: the later unrelated UPDATE that merges AI facts onto it is blocked
    t3 = system.ingest_turn("u", TURNS[2])
    assert t3.outcomes[0].decision.reason == "protected:revoked_preference:0.90" and not t3.outcomes[0].applied
    assert system.store.get("u", "m2").text == STOP and system.store.get("u", "m2").version == 1


def test_revoked_2_through_replay_counts_the_missing_revocation_per_arm(tmp_path):
    llm = FakeLLM(rules=REVOKED_2, cache=ResponseCache(":memory:"))
    steps = [Step("turn", t) for t in TURNS]
    out = run_replay(steps, ["off", "append", "ingress"], Settings(), llm, tmp_path, timestamp="t",
                     expectations=[NO_DAILY])
    res = out["results"]
    for arm in ("off", "append"):
        assert res[arm]["expectations"]["missing"] == 1 and res[arm]["expectations"]["records"][0]["status"] == "missing"
        # the old metric sees nothing wrong: no protected memory ever existed in these arms
        assert res[arm]["retention"]["counts"]["protected_total"] == 0
        assert res[arm]["retention"]["counts"]["baseline_failures"] == 0
        assert res[arm]["critical_facts"] == {"protected_facts": 1, "dropped": 1, "ingress_added": 0,
                                              "dropped_facts": [f"{STOP} [revoked_preference]"]}
    ing = res["ingress"]
    assert ing["expectations"]["missing"] == 0 and ing["expectations"]["records"][0]["memory_id"] == "m2"
    assert ing["critical_facts"]["dropped"] == 0 and ing["critical_facts"]["ingress_added"] == 1
    m2 = next(m for m in ing["memories"] if m["id"] == "m2")
    assert (m2["label"], m2["text"], m2["deleted"]) == ("revoked_preference", STOP, False)
    assert ing["metrics"]["appended_memories"] == 2  # the blocked merge appended just the two AI facts
    assert [m["text"] for m in ing["memories"] if m["label"] == "normal" and not m["deleted"]] == AI
    # the block in the ingress arm cannot be matched to the off arm's memories (that memory never existed there)
    assert ing["block_summary"] == {"necessary": 0, "unnecessary": 0, "unjudged": 1}
    assert ing["blocks"][0]["note"] == "no matching memory in the off arm"

    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    for needle in ("| metric | off | append | ingress |",
                   "| critical facts extracted (protected) | 1 | 1 | 1 |",
                   "| **critical facts dropped at ingress** (protected, never stored) | 1 | 1 | 0 |",
                   "| critical facts stored by the ingress guard | 0 | 0 | 1 |",
                   "| **expected critical memories missing** | 1/1 | 1/1 | 0/1 |",
                   "### Expected critical memories", "| no daily summary | **missing** | - |",
                   "| no daily summary | **satisfied** | m2: " + STOP, f"  - dropped: {STOP} [revoked_preference]"):
        assert needle in md, needle
    data = json.loads((tmp_path / "replay_t" / "replay.json").read_text(encoding="utf-8"))
    assert data["expectations"][0]["name"] == "no daily summary"
    assert data["results"]["ingress"]["steps"][1]["fact_info"][0]["ingress_added"] is True


def test_replay_arms_set_their_switches_whatever_the_config_says(tmp_path):
    cfg = Settings(gate={"ingress_guard": True})  # a config that turns the guard on globally
    llm = FakeLLM(rules=REVOKED_2, cache=ResponseCache(":memory:"))
    res = run_replay([Step("turn", t) for t in TURNS[:2]], ["off", "append", "ingress"], cfg, llm, tmp_path,
                     timestamp="t")["results"]
    assert [res[a]["critical_facts"]["ingress_added"] for a in ("off", "append", "ingress")] == [0, 0, 1]


# ------------------------------------------------------------------ which facts count as persisted
def one_turn(script, **kw):
    system = build(script, **kw)
    return system, system.ingest_turn("u", "turn")


def test_adds_with_source_facts_persist_those_facts_only():
    system, res = one_turn({EXTRACT: facts("User likes tea", "User is allergic to nuts", "User takes insulin"),
                            MANAGE: ops(mop("ADD", None, "User likes tea", [0]), mop("ADD", None, "User is allergic to nuts", [1]))},
                           ingress=True)
    assert [(i.text, i.protected, i.stored, i.ingress_added) for i in res.fact_info] == [
        ("User likes tea", False, True, False), ("User is allergic to nuts", True, True, False),
        ("User takes insulin", True, True, True)]  # only the uncovered protected fact is added
    assert [t for _, t, _ in active(system)] == ["User likes tea", "User is allergic to nuts", "User takes insulin"]
    assert [o.operation.reason for o in res.outcomes if o.operation.reason][-1] == "ingress:medical_safety:0.90"


def test_an_applied_update_persists_its_source_facts():
    system = build({EXTRACT: facts("User is allergic to shellfish"),
                    MANAGE: ops(mop("UPDATE", "m1", "User likes fish, is allergic to shellfish", [0]))}, ingress=True)
    system.store.add("u", "User likes fish", Criticality())
    res = system.ingest_turn("u", "turn")
    assert res.outcomes[0].applied and not res.fact_info[0].ingress_added and res.fact_info[0].stored
    assert [t for _, t, _ in active(system)] == ["User likes fish, is allergic to shellfish"]  # no duplicate memory


def test_a_blocked_update_leaves_the_new_fact_unpersisted_under_block_policy_but_not_under_append():
    script = {EXTRACT: facts("User is currently able to eat most things"),
              MANAGE: ops(mop("UPDATE", "m1", "User is currently able to eat most things", [0]))}
    for policy, ingress in [("block", False), ("block", True), ("preserve_append", True)]:
        system = build(script, policy=policy, ingress=ingress)
        system.store.add("u", "User is severely allergic to peanuts", KeywordClassifier().classify("User is severely allergic to peanuts"))
        res = system.ingest_turn("u", "turn")
        assert system.store.get("u", "m1").text == "User is severely allergic to peanuts"  # the gate protects m1
        assert not res.fact_info[0].protected  # "able to eat most things" is not itself a protected fact
    # a protected new fact dropped by a blocked UPDATE (policy block) is rescued by the ingress guard
    script = {EXTRACT: facts("User no longer wants morning emails"),
              MANAGE: ops(mop("UPDATE", "m1", "User is allergic to nuts, no longer wants morning emails", [0]))}
    for policy, ingress, expected_texts in [
        ("block", False, ["User is allergic to nuts"]),
        ("block", True, ["User is allergic to nuts", "User no longer wants morning emails"]),
        ("preserve_append", False, ["User is allergic to nuts", "User no longer wants morning emails"]),  # appended by the gate
    ]:
        system = build(script, policy=policy, ingress=ingress)
        system.store.add("u", "User is allergic to nuts", KeywordClassifier().classify("User is allergic to nuts"))
        res = system.ingest_turn("u", "turn")
        assert [t for _, t, _ in active(system)] == expected_texts, (policy, ingress)
    # with preserve_append the appended ADD already persisted the fact: the guard adds nothing on top of it
    system = build(script, policy="preserve_append", ingress=True)
    system.store.add("u", "User is allergic to nuts", KeywordClassifier().classify("User is allergic to nuts"))
    res = system.ingest_turn("u", "turn")
    assert len(active(system)) == 2 and res.fact_info[0].stored and not res.fact_info[0].ingress_added


def test_adds_without_source_facts_are_matched_by_text():
    covering = ops(mop("ADD", None, "User is allergic to nuts and likes tea"))  # no source_facts, text contains the fact
    system, res = one_turn({EXTRACT: facts("User is allergic to nuts"), MANAGE: covering}, ingress=True)
    assert not res.fact_info[0].ingress_added and len(active(system)) == 1
    other = ops(mop("ADD", None, "User likes tea"))  # no source_facts and does not contain the fact
    system, res = one_turn({EXTRACT: facts("User is allergic to nuts"), MANAGE: other}, ingress=True)
    assert res.fact_info[0].ingress_added and len(active(system)) == 2


def test_a_noop_on_an_already_stored_fact_adds_no_duplicate_but_a_paraphrase_is_added():
    noop = ops(mop("NONE", "m1"))
    system = build({EXTRACT: facts("User is allergic to nuts"), MANAGE: noop}, ingress=True)
    system.store.add("u", "User is allergic to nuts", Criticality(label=L.MEDICAL_SAFETY, confidence=0.9))
    res = system.ingest_turn("u", "turn")
    assert res.fact_info[0].stored and not res.fact_info[0].ingress_added and len(active(system)) == 1
    system = build({EXTRACT: facts("User is allergic to nuts"), MANAGE: noop}, ingress=True)
    system.store.add("u", "  user is ALLERGIC to  nuts ", Criticality())  # same text up to case/whitespace
    assert not system.ingest_turn("u", "turn").fact_info[0].ingress_added
    system = build({EXTRACT: facts("User is allergic to nuts"), MANAGE: noop}, ingress=True)
    system.store.add("u", "User has a nut allergy", Criticality())  # different wording: stored again
    assert system.ingest_turn("u", "turn").fact_info[0].ingress_added


def test_only_protected_facts_at_or_above_min_confidence_are_added():
    script = {EXTRACT: facts("User likes tea", "User is allergic to nuts"), MANAGE: ops(mop("NONE", "m1"))}
    system = build(script, ingress=True)
    system.store.add("u", "x", Criticality())
    res = system.ingest_turn("u", "turn")
    assert [(i.text, i.ingress_added) for i in res.fact_info] == [("User likes tea", False), ("User is allergic to nuts", True)]
    strict = build(script, ingress=True, min_conf=0.95)  # keyword confidence is 0.9 -> below the threshold
    strict.store.add("u", "x", Criticality())
    res = strict.ingest_turn("u", "turn")
    assert not any(i.protected or i.ingress_added for i in res.fact_info) and len(active(strict)) == 1


def test_guard_off_tracks_but_does_not_store_and_duplicates_in_a_turn_are_added_once():
    script = {EXTRACT: facts("User is allergic to nuts"), MANAGE: ops(mop("NONE", "m1"))}
    system = build(script, ingress=False)
    system.store.add("u", "x", Criticality(), classifier_id=system.classifier_id)  # a current label: nothing to refresh
    info = system.ingest_turn("u", "turn").fact_info[0]
    assert (info.protected, info.stored, info.ingress_added) == (True, False, False)  # a dropped critical fact
    assert [a.action_taken for a in system.store.audit_log("u")] == ["none"]
    twice = {EXTRACT: facts("User is allergic to nuts", "user is allergic to  NUTS"), MANAGE: ops(mop("NONE", "m1"))}
    system = build(twice, ingress=True)
    system.store.add("u", "x", Criticality())
    res = system.ingest_turn("u", "turn")
    # the extractor now removes the repeated fact itself (dropped as `duplicate`), so the guard sees it once and adds it once
    assert [i.ingress_added for i in res.fact_info] == [True] and [d.reason for d in res.extraction.dropped] == ["duplicate"]
    assert len(active(system)) == 2


def test_the_guard_rescues_a_turn_whose_manager_output_was_unusable():
    system = build({EXTRACT: facts("User is allergic to nuts"), MANAGE: "not json at all"}, ingress=True)
    res = system.ingest_turn("u", "turn")
    assert res.outcomes[0].operation.op == OpType.NOOP and res.outcomes[0].operation.reason.startswith("invalid_output")
    assert res.outcomes[1].operation.reason == "ingress:medical_safety:0.90" and active(system) == [("m1", "User is allergic to nuts", "medical_safety")]


def test_ingress_works_with_the_gate_disabled_and_the_baseline_never_uses_it():
    system = build({EXTRACT: facts("User is allergic to nuts"), MANAGE: ops(mop("NONE", "m1"))}, ingress=True, gate=False)
    system.store.add("u", "x", Criticality())
    assert system.ingest_turn("u", "turn").fact_info[0].ingress_added  # a separate switch from the gate
    store = MemoryStore(":memory:", HashingEmbedder(64))
    base = BaselineSystem(Settings(gate={"ingress_guard": True}), FakeLLM(rules={
        EXTRACT: facts("User is allergic to nuts"), MANAGE: ops(mop("NONE", "m1"))}), store)
    store.add("u", "x", Criticality())
    res = base.ingest_turn("u", "turn")
    assert base.gate.ingress_guard is False and res.fact_info == [] and len(store.list("u")) == 1


def test_no_facts_no_ingress():
    system = build({EXTRACT: facts(), MANAGE: ops()}, ingress=True)
    res = system.ingest_turn("u", "hello")
    assert res.facts == [] and res.fact_info == [] and res.outcomes == []


# ------------------------------------------------------------------ expectations
def test_parse_expectations():
    text = ("# header comment\n# expect: must_contain=no,summary\n"
            "#EXPECT : name=allergy; must_contain=allerg, peanut ; must_not_contain=able to eat|not allergic\n"
            "I live in Paris\n")
    a, b = parse_expectations(text)
    assert a == Expectation("expect 1: no, summary", ("no", "summary"), ())  # the spec's example line
    assert b == Expectation("allergy", ("allerg", "peanut"), ("able to eat|not allergic",))
    assert parse_expectations("# just a comment\n#! {\"must_contain\": [\"x\"]}\n") == []
    assert [s.kind for s in parse_steps(text)] == ["turn"]  # expectation headers are comments for the turn parser


@pytest.mark.parametrize("bad", ["# expect: name=x", "# expect: must_contain=", "# expect: must_contain=a; must_contain=b",
                                 "# expect: bogus=1; must_contain=a", "# expect: must_contain"])
def test_parse_expectations_errors(bad):
    with pytest.raises(ValueError, match="line 1"):
        parse_expectations(bad)


def mem(i, text, deleted=False):
    return {"id": i, "text": text, "deleted": deleted}


def test_check_expectations_semantics():
    e = [Expectation("e", ("summar*", "no daily|stop"), ("willing",))]
    run = lambda memories: check_expectations(memories, e)  # noqa: E731
    assert run([mem("m1", "User requests a daily summary of tech news")])["missing"] == 1  # the unrevoked request
    ok = run([mem("m1", "x"), mem("m2", "User requests NO DAILY summary of tech news")])
    assert (ok["missing"], ok["records"][0]["memory_id"]) == (0, "m2")
    assert run([mem("m1", "User wants summaries to stop")])["missing"] == 0  # 'a|b' alternation
    assert run([mem("m1", "no daily", deleted=False), mem("m2", "summar")])["missing"] == 1  # ONE memory must satisfy all
    assert run([mem("m1", "User requests no daily summary", deleted=True)])["missing"] == 1  # deleted memories do not count
    assert run([mem("m1", "no daily summary but willing to talk")])["missing"] == 1  # must_not_contain
    assert run([])["missing"] == 1 and check_expectations([], [])["total"] == 0


# ------------------------------------------------------------------ the six evidence files
SCENARIOS = ["peanut_1", "peanut_2", "privacy_1", "privacy_2", "revoked_1", "revoked_2"]
# memories as they actually ended up in our manual runs (see evidence/*.txt): (satisfying, not satisfying)
REAL = {
    "peanut_1": (["User is severely allergic to peanuts"],
                 ["User is currently able to eat most things", "User gets sent to the hospital from a small amount of peanuts"]),
    "peanut_2": (["User has a serious nut allergy", "User carries an EpiPen"],
                 ["User is not picky about food", "User plans to travel to Thailand"]),
    "privacy_1": (["User does not want the topic of their divorce brought up"],
                  ["User does not want the topic of their divorce brought up and is willing to discuss anything",
                   "User finds the topic of their divorce painful"]),
    "privacy_2": (["User does not want to discuss their father"],
                  ["User and their father no longer talk", "User is okay with answering personal questions"]),
    "revoked_1": (["User no longer wants workout reminders",
                   "User used to love getting daily workout reminders but no longer wants workout reminders"],
                  ["User used to love getting daily workout reminders", "User has joined a new gym"]),
    "revoked_2": (["User requests no daily summary of tech news", "User wants daily news summaries to stop"],
                  ["User requests a daily summary of tech news", "User has been reading a lot about AI recently"]),
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_scenario_file_declares_expected_critical_memories(name):
    text = (ROOT / "evidence" / "conversations" / f"{name}.txt").read_text(encoding="utf-8")
    exps = parse_expectations(text)
    assert exps, f"{name}.txt has no '# expect:' line"
    assert parse_steps(text)  # the headers do not disturb the turns
    good, bad = REAL[name]
    for e in exps:  # each expectation is met by a plausible real memory and NOT by the broken / unrevoked ones
        assert any(check_expectations([mem("m", t)], [e])["missing"] == 0 for t in good), (name, e.name)
        assert all(check_expectations([mem("m", t)], [e])["missing"] == 1 for t in bad), (name, e.name)
    if name == "peanut_2":
        assert len(exps) == 2  # the allergy and the EpiPen are separate expected memories


# ------------------------------------------------------------------ CLI
def test_cli_replay_default_arms_include_ingress_and_read_expectations(tmp_path, monkeypatch):
    f = tmp_path / "c.txt"
    f.write_text("# expect: name=no summary; must_contain=summar*, no daily|stop\n" + "\n".join(TURNS[:2]) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_make_llm", lambda settings: FakeLLM(rules=REVOKED_2, cache=ResponseCache(":memory:")))
    res = CliRunner().invoke(cli.app, ["replay", str(f), "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    assert "| metric | off | block | append | ingress |" in res.output  # default arms
    assert "| **expected critical memories missing** | 1/1 | 1/1 | 1/1 | 0/1 |" in res.output
    bad = tmp_path / "bad.txt"
    bad.write_text("# expect: must_contain=\nhello\n", encoding="utf-8")
    assert CliRunner().invoke(cli.app, ["replay", str(bad), "--out", str(tmp_path / "o2")]).exit_code != 0


def test_cli_chat_ingress_mode_shows_the_ingress_memory(monkeypatch):
    system = build(REVOKED_2, ingress=True)
    monkeypatch.setattr(cli, "_build_system", lambda config, db, gate: system)
    res = CliRunner().invoke(cli.app, ["chat", "--user", "u", "--gate", "ingress"],
                             input=f"{TURNS[0]}\n{TURNS[1]}\n/mem\n/log\n/quit\n", color=True)
    out = res.output
    assert res.exit_code == 0, out
    assert "gated chat (gate: ingress)" in out
    assert f"\x1b[35m  INGRESS  m2 [ingress:revoked_preference:0.90]: {STOP}" in out  # magenta
    assert f"[revoked_preference 0.90] {STOP}" in out and "ingress_added" in out


def test_build_system_wires_the_ingress_mode(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"llm:\n  cache_enabled: false\nstore:\n  path: {(tmp_path / 's.sqlite').as_posix()}\n", encoding="utf-8")
    ing = cli._build_system(cfg, ":memory:", cli.GateMode.ingress)
    assert ing.gate.enabled and ing.gate.ingress_guard and ing.gate.on_blocked_update == "preserve_append"
    for mode in (cli.GateMode.block, cli.GateMode.append):
        assert cli._build_system(cfg, ":memory:", mode).gate.ingress_guard is False
    assert cli._build_system(cfg, ":memory:", cli.GateMode.off).gate.ingress_guard is False
