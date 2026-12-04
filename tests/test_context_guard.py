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
GUARD = "Decide whether a newer"  # a substring of the context guard's first (supersession) prompt only
LATEX = "User is allergic to latex"


def store_with(*memories):
    store = MemoryStore(":memory:", HashingEmbedder(256))
    for text, label in memories:
        store.add("u", text, Criticality(label=label, confidence=0.9), classifier_id="t")
    return store


def guard_for(llm):
    return ContextGuard(llm, CriticalityGate(GateConfig()), max_constraints=10)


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
