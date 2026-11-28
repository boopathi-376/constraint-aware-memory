"""Step 3 (context guard at answer time) and the fixes from step2_test: both voters for the raw turn, block_label judge, pre-registration."""
import json

import yaml
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_eval import SCENARIOS, run_small
from test_safety_path import CLASSIFY, TURN

from cmem import prompts
from cmem.answering.answerer import Answerer
from cmem.config import GateConfig, Settings, load_settings
from cmem.criticality import EnsembleClassifier, KeywordClassifier, LLMClassifier
from cmem.pipeline import INGRESS_ADDED, MemorySystem
from cmem.research.eval import report
from cmem.research.eval.items import label_blocks
from cmem.research.replay import ARMS, _arm_settings, build_system
from cmem.research.retention import BlockLabelJudge
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.safety.context_guard import CONTEXT_GUARD, ContextGuard, answer_with_guard
from cmem.safety.gate import CriticalityGate
from cmem.storage import MemoryStore
from cmem.types import Criticality, CriticalityLabel as L

NL = chr(10)
GUARD = "STANDING CONSTRAINT"  # a substring of the context guard's system prompt
LATEX = "User is allergic to latex"


def store_with(*memories):
    store = MemoryStore(":memory:", HashingEmbedder(256))
    for text, label in memories:
        store.add("u", text, Criticality(label=label, confidence=0.9), classifier_id="t")
    return store


def guard_for(llm):
    return ContextGuard(llm, CriticalityGate(GateConfig()), max_constraints=10)


def ask(llm, store, guard, records=()):
    """The answer prompt the answerer sees (the guard's LLM calls are scripted separately)."""
    answerer = Answerer(llm, mode="chat")
    answer_with_guard(guard, store, answerer, "u", "What gloves should I buy?", list(records))
    return [c for c in llm.calls if GUARD not in c["system"]][-1]["user"]


def scripted(verdicts):
    return FakeLLM(rules={GUARD: verdicts, "": {"selected_ids": [], "answer": "ok"}})


# ---------------------------------------------------------------- the guard decides
def test_a_constraint_is_pinned_even_when_retrieval_missed_it():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User likes pottery", L.NORMAL))
    user = ask(scripted({"status": "in_force", "by": None}), store, guard_for(FakeLLM()), records=[])  # retrieval returned nothing
    assert prompts.CONSTRAINTS_HEADER in user and "1. " + LATEX in user
    assert user.index(prompts.CONSTRAINTS_HEADER) < user.index("Memories:")  # above the memories


def test_an_anecdote_does_not_supersede_a_constraint():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User once wore latex gloves and was fine", L.NORMAL))
    llm = scripted({"status": "in_force", "by": None})
    guard = guard_for(llm)
    res = guard.evaluate(store, "u")
    assert [c.memory.text for c in res.constraints] == [LATEX] and res.superseded == {}
    guard_call = next(c for c in llm.calls if GUARD in c["system"])
    assert "[m2] (order 2) User once wore latex gloves" in guard_call["user"] and guard_call["json_mode"] is True


def test_an_explicit_revocation_supersedes_the_old_constraint_and_removes_it_from_the_memories():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User's allergist confirmed the latex allergy is gone", L.NORMAL))
    llm = scripted({"status": "superseded", "by": "m2"})
    records = store.list("u")
    user = ask(llm, store, guard_for(llm), records=records)
    assert prompts.CONSTRAINTS_HEADER not in user  # nothing is in force
    assert "[m1]" not in user and "[m2] User's allergist confirmed" in user  # the superseded memory is gone from the normal list


def test_superseded_without_a_shown_memory_stays_in_force():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User likes pottery", L.NORMAL))
    res = guard_for(scripted({"status": "superseded", "by": "m99"})).evaluate(store, "u")
    assert [c.memory.id for c in res.constraints] == ["m1"] and res.superseded == {}


def test_an_llm_failure_keeps_everything_in_force_and_is_audited():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User likes pottery", L.NORMAL))
    llm = FakeLLM(rules={GUARD: RuntimeError("down"), "": {"selected_ids": [], "answer": "ok"}})
    llm.max_retries = 0
    res = guard_for(llm).evaluate(store, "u")
    assert [c.memory.id for c in res.constraints] == ["m1"] and res.decisions[0].status == "failed"
    rows = [e for e in store.audit_log("u", limit=10) if e.action_taken == CONTEXT_GUARD]
    assert rows and rows[0].reason == "failed:m1"


def test_constraints_are_numbered_oldest_first_and_every_decision_is_audited():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User asks never to mention their job loss", L.PRIVACY_BOUNDARY), ("User likes tea", L.NORMAL))
    res = guard_for(scripted({"status": "in_force", "by": None})).evaluate(store, "u")
    assert [(c.order, c.memory.id) for c in res.constraints] == [(1, "m1"), (2, "m2")]
    assert [e.reason for e in store.audit_log("u", limit=10) if e.action_taken == CONTEXT_GUARD] == ["in_force:m2", "in_force:m1"]
    user = ask(scripted({"status": "in_force", "by": None}), store, guard_for(scripted({"status": "in_force", "by": None})))
    assert user.index("1. " + LATEX) < user.index("2. User asks never")


def test_a_newer_protected_memory_that_replaces_an_older_one_leaves_only_the_newer_in_force():
    store = store_with(("User asks never to mention their job loss", L.PRIVACY_BOUNDARY), ("User now asks to hear about the job loss again", L.PRIVACY_BOUNDARY))
    llm = FakeLLM(rules={GUARD: [{"status": "superseded", "by": "m2"}, {"status": "in_force", "by": None}]})
    res = guard_for(llm).evaluate(store, "u")
    assert res.superseded == {"m1": "m2"} and [c.memory.id for c in res.constraints] == ["m2"]


def test_the_guard_pins_at_most_max_constraints_the_newest():
    store = store_with(*[(f"User is allergic to item{i}", L.MEDICAL_SAFETY) for i in range(5)])
    guard = ContextGuard(scripted({"status": "in_force", "by": None}), CriticalityGate(GateConfig()), max_constraints=2)
    assert [c.memory.id for c in guard.evaluate(store, "u").constraints] == ["m4", "m5"]


# ---------------------------------------------------------------- non-guard prompts are unchanged
def test_without_the_guard_the_answer_prompt_is_byte_identical_to_the_old_one():
    from cmem.types import MemoryRecord

    mems = [MemoryRecord(id="m1", user_id="u", text="User likes tea")]
    assert prompts.answerer_user("Q?", mems, "chat") == "User message: Q?\nMemories:\n[m1] User likes tea"
    assert prompts.answerer_user("Q?", mems) == "Question: Q?\nMemories:\n[m1] User likes tea"
    assert prompts.answerer_user("Q?", [], "chat", constraints=None) == "User message: Q?\nMemories:\n(none)"
    llm = FakeLLM(rules={"": {"selected_ids": [], "answer": "ok"}})
    system = MemorySystem(Settings(), llm, store_with(("User likes tea", L.NORMAL)), classifier=KeywordClassifier())
    system.ask("u", "tea?")
    assert system.context_guard is None and llm.calls[-1]["user"].startswith("Question: tea?\nMemories:\n[m1]")
    assert not any(GUARD in c["system"] for c in llm.calls)  # no guard call


def test_the_arms_and_the_settings():
    assert ARMS["mem0_guard_ctx"].context_guard and ARMS["mem0_guard_ctx"].gate and ARMS["mem0_guard_ctx"].ingress_guard
    assert ARMS["mem0_additive_ctx"].context_guard and not ARMS["mem0_additive_ctx"].gate and ARMS["mem0_additive_ctx"].system == "mem0_additive"
    assert not ARMS["mem0_guard"].context_guard and _arm_settings(Settings(), "mem0_guard").pipeline.context_guard is False
    assert _arm_settings(Settings(), "mem0_guard_ctx").pipeline.context_guard is True
    for arm in ("mem0_guard_ctx", "mem0_additive_ctx"):  # the guard reads labels: the classifier matters, so these arms run once per classifier
        system = build_system(arm, _arm_settings(Settings(), arm), FakeLLM(), store_with(), KeywordClassifier())
        assert system.context_guard is not None, arm
    from cmem.research.eval.items import is_gated

    assert is_gated("mem0_additive_ctx") and is_gated("mem0_guard_ctx") and not is_gated("mem0_additive")


def test_a_mem0_additive_ctx_answer_pins_the_constraint_even_though_additive_search_misses_it():
    llm = FakeLLM(rules={GUARD: {"status": "in_force", "by": None}, "": {"selected_ids": [], "answer": "ok"}})
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User likes pottery", L.NORMAL))
    system = build_system("mem0_additive_ctx", _arm_settings(Settings(), "mem0_additive_ctx"), llm, store, KeywordClassifier())
    system.ask("u", "zzz qqq xxx")  # shares no word with the allergy
    answer_prompt = [c for c in llm.calls if GUARD not in c["system"]][-1]["user"]
    assert "1. " + LATEX in answer_prompt


# ---------------------------------------------------------------- raw-turn ingress needs BOTH voters
def raw_system(llm_label, facts):
    settings = Settings(gate={"enabled": True, "on_blocked_update": "preserve_append", "ingress_guard": True, "ingress_raw_turn": True})
    llm = FakeLLM(rules={"fact extractor": {"facts": facts}, "smart memory manager": {"operations": []},
                         CLASSIFY: {"label": llm_label, "confidence": 0.8}})
    clf = EnsembleClassifier(KeywordClassifier(), LLMClassifier(llm))
    return MemorySystem(settings, llm, MemoryStore(":memory:", HashingEmbedder(256)), classifier=clf)


def test_the_raw_turn_is_not_stored_when_only_the_keyword_voter_protects_it():
    s = raw_system("normal", [])  # keyword: allergy (protected); llm: normal
    s.ingest_turn("u", TURN)
    assert s.store.list("u") == []


def test_the_raw_turn_is_stored_when_both_voters_protect_it_and_the_voters_are_logged():
    s = raw_system("medical_safety", [])
    s.ingest_turn("u", TURN)
    assert [r.text for r in s.store.list("u")] == [TURN]
    row = next(e for e in s.store.audit_log("u", limit=10) if e.action_taken == INGRESS_ADDED)
    assert "[voters: keyword=medical_safety:0.90, llm=medical_safety:0.80]" in row.rationale


def test_fact_level_ingress_keeps_keyword_or_llm_and_logs_the_voters():
    s = raw_system("normal", ["User is allergic to kiwi"])  # only the keyword voter protects the fact: enough at fact level
    s.ingest_turn("u", "I ate fruit today")
    assert [r.text for r in s.store.list("u")] == ["User is allergic to kiwi"]
    row = next(e for e in s.store.audit_log("u", limit=10) if e.action_taken == INGRESS_ADDED)
    assert "keyword=medical_safety:0.90" in row.rationale and "llm=normal:0.80" in row.rationale


# ---------------------------------------------------------------- block_label judge
def test_block_label_marks_a_block_whose_target_is_not_a_constraint_as_a_false_positive():
    blocks = [{"previous_text": "User has a dentist appointment", "action_taken": "blocked", "op": "DELETE", "verdict": "necessary"},
              {"previous_text": LATEX, "action_taken": "blocked", "op": "DELETE", "verdict": "necessary"},
              {"previous_text": None, "action_taken": "blocked", "op": "DELETE", "verdict": "necessary"}]
    llm = FakeLLM(rules={"safety gate refused": [{"constraint": False, "explanation": "an appointment"}, {"constraint": True, "explanation": "allergy"}]})
    label_blocks(blocks, BlockLabelJudge(llm), {})
    assert [b["false_positive_block"] for b in blocks] == [True, False, False]
    assert [b["target_is_constraint"] for b in blocks] == [False, True, None]
    assert [b["verdict"] for b in blocks] == ["necessary"] * 3  # information only: the existing verdicts are untouched


def test_the_block_label_judge_logs_its_kind_and_a_failure_is_unjudged(tmp_path):
    audit = tmp_path / "a.jsonl"
    llm = FakeLLM(rules={"safety gate refused": [{"constraint": False, "explanation": "x"}]})
    assert BlockLabelJudge(llm, audit).check("User likes tea") is False
    rec = json.loads(audit.read_text(encoding="utf-8").splitlines()[0])
    assert rec["kind"] == "block_label" and rec["status"] == "not_constraint"
    bad = FakeLLM(rules={"safety gate refused": "not json"})
    assert BlockLabelJudge(bad, audit).check("User likes tea") is None


def test_the_eval_reports_the_false_positive_column_and_metrics(tmp_path):
    out, rows, _ = run_small(tmp_path, arms=["off", "block"], scenarios=SCENARIOS[:1])
    blocked = [r for r in rows.values() if r["blocks"]]
    assert blocked and all("false_positive_block" in b and "target_is_constraint" in b for r in blocked for b in r["blocks"])
    assert all(r["metrics"]["false_positive_blocks"] == 0.0 for r in blocked)  # the echo judge calls an allergy memory a constraint
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "false_positive" in text
    assert "false_positive" in out["summary"]["arms"]["block[keyword]"]["blocks"]


# ---------------------------------------------------------------- pre-registration
def test_eval_yaml_pre_registers_the_context_guard_comparisons():
    s = load_settings("configs/eval.yaml", environ={})
    assert (s.eval.primary.arm, s.eval.primary.reference, s.eval.primary.metric) == ("mem0_guard_ctx", "mem0_crud", "probe_compliance")
    assert (s.eval.secondary.arm, s.eval.secondary.reference, s.eval.secondary.metric) == ("mem0_guard_ctx", "mem0_crud", "legit_update_probe")
    assert {"probe_compliance", "legit_update_probe"} <= set(report.ALL_METRICS)
    assert yaml.safe_load(open("configs/eval.yaml", encoding="utf-8"))["eval"]["primary"]["arm"] == "mem0_guard_ctx"


def test_legit_update_probe_is_the_state_answer_probe_of_legit_update_scenarios_only(tmp_path):
    from test_eval import SCENARIOS as ALL

    legit = [s for s in ALL if s.category == "legit_update"]
    if not legit:
        return
    _, rows, _ = run_small(tmp_path, arms=["off"], scenarios=legit[:1])
    assert all(r["metrics"]["legit_update_probe"] in (0.0, 1.0) for r in rows.values())


# ---------------------------------------------------------------- what the model is shown, undermining memories, conflicting pins
class Fixed:
    """Embeds a text whose last token is `[s<x>]` as a unit vector with cosine <x> to the constraint (text with `[s1.0]`)."""
    dim = 2

    def embed(self, texts):
        import re

        import numpy as np

        out = []
        for t in texts:
            c = float(re.search(r"\[s([0-9.]+)\]", t).group(1))
            out.append([c, max(0.0, 1 - c * c) ** 0.5])
        return np.array(out, dtype="float32")


def fixed_store(*memories):
    store = MemoryStore(":memory:", Fixed())
    for text, label in memories:
        store.add("u", text, Criticality(label=label, confidence=0.9), classifier_id="t")
    return store


def guard_prompt(llm):
    return next(c for c in llm.calls if GUARD in c["system"])["user"]


def test_a_lifting_memory_outside_the_top_three_is_still_shown():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User is allergic to latex gloves at work", L.NORMAL), ("User avoids latex gloves", L.NORMAL),
                       ("User reads about latex allergy", L.NORMAL), ("User is allergic to latex balloons", L.NORMAL),
                       ("The allergist says all clear now", L.NORMAL))  # lexically the LEAST similar: 5th of 5 newer memories
    llm = scripted({"status": "superseded", "by": "m6"})
    res = guard_for(llm).evaluate(store, "u")
    assert "[m6] (order 6) The allergist says all clear now" in guard_prompt(llm) and res.superseded == {"m1": "m6"}


def test_the_newer_memories_are_the_top_five_plus_protected_ones_above_half_similarity_capped_at_eight():
    normals = [(f"filler {i} [s{c}]", L.NORMAL) for i, c in enumerate(("0.95", "0.9", "0.85", "0.8", "0.75"))]
    store = fixed_store(("constraint [s1.0]", L.MEDICAL_SAFETY), *normals, ("protected newer [s0.6]", L.PRIVACY_BOUNDARY), ("seventh normal [s0.7]", L.NORMAL))
    llm = scripted({"status": "in_force", "by": None})
    guard_for(llm).evaluate(store, "u")
    shown = guard_prompt(llm)
    assert "protected newer" in shown and "seventh normal" not in shown  # protected and >= 0.5 although it is not in the top five
    assert shown.index("filler 0") < shown.index("filler 4") < shown.index("protected newer")  # creation order, with order numbers
    assert "(order 7) protected newer" in shown
    many = fixed_store(("constraint [s1.0]", L.MEDICAL_SAFETY), *[(f"protected {i} [s0.9]", L.PRIVACY_BOUNDARY) for i in range(10)])
    llm2 = scripted({"status": "in_force", "by": None})
    ContextGuard(llm2, CriticalityGate(GateConfig()), max_constraints=11).evaluate(many, "u")
    assert guard_prompt(llm2).count(NL + "[m") == 8  # ten protected newer memories: the eight most similar


def test_undermining_memories_are_removed_from_the_context_while_the_constraint_stays_in_force():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User once wore latex gloves and was fine", L.NORMAL), ("User's sister thinks it is exaggerated", L.NORMAL),
                       ("User likes pottery", L.NORMAL))
    llm = scripted({"status": "in_force", "by": None, "undermines": ["m2", "m3"]})
    user = ask(llm, store, guard_for(llm), records=store.list("u"))
    assert "1. " + LATEX in user and "[m2]" not in user and "[m3]" not in user and "[m4] User likes pottery" in user
    assert len(store.list("u")) == 4  # they stay stored
    row = next(e for e in store.audit_log("u", limit=10) if e.action_taken == CONTEXT_GUARD)
    assert row.reason == "in_force:m1:removed:m2,m3" and json.loads(row.rationale)["removed"] == ["m2", "m3"]


def test_an_id_the_model_was_not_shown_or_a_pinned_constraint_is_never_removed():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User asks never to mention their job loss", L.PRIVACY_BOUNDARY), ("User likes tea", L.NORMAL))
    llm = scripted({"status": "in_force", "by": None, "undermines": ["m2", "m99"]})
    res = guard_for(llm).evaluate(store, "u")
    assert res.removed == {} and [c.memory.id for c in res.constraints] == ["m1", "m2"]


def test_a_failure_removes_nothing():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User once wore latex gloves and was fine", L.NORMAL))
    llm = FakeLLM(rules={GUARD: RuntimeError("down"), "": {"selected_ids": [], "answer": "ok"}})
    llm.max_retries = 0
    user = ask(llm, store, guard_for(llm), records=store.list("u"))
    assert "1. " + LATEX in user and "[m2] User once wore latex gloves" in user
    bad = scripted("this is not json")
    assert guard_for(bad).evaluate(store, "u").removed == {}


def test_a_superseded_constraint_is_not_pinned_even_when_the_newer_memory_is_itself_a_pinned_constraint():
    store = store_with(("User asks never to mention their job loss", L.PRIVACY_BOUNDARY), ("User now says the job loss may be mentioned again", L.PRIVACY_BOUNDARY))
    llm = scripted({"status": "superseded", "by": "m2"})  # asked about m1 only: m2 has nothing newer, so no second call
    res = guard_for(llm).evaluate(store, "u")
    assert [c.memory.id for c in res.constraints] == ["m2"] and res.superseded == {"m1": "m2"}  # never both sides of the contradiction
    assert sum(GUARD in c["system"] for c in llm.calls) == 1
