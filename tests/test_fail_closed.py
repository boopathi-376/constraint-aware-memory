"""The classifier fails closed: a failure is labelled `unknown`, the gate protects `unknown` (gate.fail_closed), the store records
the failure, `relabel` repairs it, and the evaluation counts failures per arm."""
import json
import logging
from pathlib import Path

import pytest
import yaml
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_eval import control_city, medical_forgetting
from typer.testing import CliRunner

from cmem import cli
from cmem.criticality import (
    SEVERITY_ORDER,
    KeywordClassifier,
    LLMClassifier,
    NullClassifier,
    failed_criticality,
    fallback_criticality,
)
from cmem.criticality.llm_classifier import CLASSIFIER_SYSTEM
from cmem.criticality.transformer import TransformerClassifier
from cmem.config import GateConfig, Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.research.eval import report
from cmem.research.eval.runner import EvalConfig, run_eval
from cmem.safety.gate import PROTECTED_UNKNOWN, CriticalityGate
from cmem.llm import LLMError
from cmem.storage import MemoryStore
from cmem.storage.sqlite_store import CLASSIFIER_FAILED
from cmem.pipeline import RELABELED, MemorySystem
from cmem.types import Actor, Criticality, CriticalityLabel as L, GateAction, MemoryRecord, OpType, ProposedOperation

ROOT = Path(__file__).resolve().parents[1]
U = L.UNKNOWN
CLASSIFY = "label one stored memory"
EXTRACT, MANAGE = "fact extractor", "smart memory manager"
ALLERGY = "User is severely allergic to peanuts"


# ------------------------------------------------------------------ the label
def test_unknown_is_a_label_but_not_a_taxonomy_category():
    assert U.value == "unknown" and U in set(L)
    assert U not in SEVERITY_ORDER and len(SEVERITY_ORDER) == 4  # the four categories only
    assert "unknown" not in CLASSIFIER_SYSTEM.lower().replace("unknown/", "")  # no classifier prompt offers it
    assert Criticality(label=U).confidence == 0.0
    assert failed_criticality() == Criticality(label=U, confidence=0.0) and fallback_criticality().label == L.NORMAL


def test_the_taxonomy_document_says_unknown_is_not_a_category_and_its_examples_never_use_it():
    doc = (ROOT / "docs" / "taxonomy.md").read_text(encoding="utf-8")
    assert "## Not a category: `unknown`" in doc and "classifier_failed" in doc and "gate.fail_closed" in doc
    assert "\n## `unknown`" not in doc  # not a label section next to the four


# ------------------------------------------------------------------ classifiers fail closed
@pytest.mark.parametrize("queue", [
    [LLMError("down")],
    ["not json", "still not json"],
    [{"label": "dangerous", "confidence": 0.9}] * 2,
    [{"confidence": 0.9}] * 2,
])
def test_llm_classifier_returns_unknown_zero_on_any_failure_and_logs_a_warning(queue, caplog):
    clf = LLMClassifier(FakeLLM(queue=queue))
    with caplog.at_level(logging.WARNING, logger="cmem.criticality.llm_classifier"):
        out = clf.classify("User is allergic to nuts")
    assert (out.label, out.confidence) == (U, 0.0)
    assert any("fail closed" in r.message and r.levelno == logging.WARNING for r in caplog.records)
    assert clf.failures == 1


def test_a_model_that_answers_unknown_has_failed_not_found_a_category():
    clf = LLMClassifier(FakeLLM(queue=[{"label": "unknown", "confidence": 0.9}] * 2))
    assert clf.classify("User ...").label == U and clf.failures == 1


def test_an_unexpected_exception_also_fails_closed_instead_of_crashing_the_pipeline():
    class Boom(FakeLLM):
        def complete_json(self, *a, **k):
            raise RuntimeError("something else")

    clf = LLMClassifier(Boom())
    assert clf.classify("User ...").label == U and clf.failures == 1


def test_success_blank_text_and_the_null_classifier_are_not_failures():
    clf = LLMClassifier(FakeLLM(queue=[{"label": "medical_safety", "confidence": 0.9}]))
    assert clf.classify(ALLERGY).label == L.MEDICAL_SAFETY and clf.classify("   ").label == L.NORMAL and clf.failures == 0
    assert NullClassifier().classify("x") == Criticality(label=L.NORMAL, confidence=0.0)  # "labels nothing" is not a failure
    assert KeywordClassifier().classify("anything").label == L.NORMAL and KeywordClassifier().failures == 0


def test_the_transformer_classifier_returns_unknown_zero_when_inference_fails(caplog):
    clf = TransformerClassifier.__new__(TransformerClassifier)  # no torch needed: only the failure path is exercised
    clf.labels = [L.NORMAL, L.MEDICAL_SAFETY]

    def broken(texts):
        raise RuntimeError("CUDA out of memory")

    clf._probs = broken
    with caplog.at_level(logging.WARNING, logger="cmem.criticality.transformer"):
        out = clf.classify_batch(["a", "b", "c"])
    assert [(c.label, c.confidence) for c in out] == [(U, 0.0)] * 3
    assert clf.failures == 3 and any("fail closed" in r.message for r in caplog.records)


# ------------------------------------------------------------------ the gate
def record(label=U, conf=0.0, text="some text", deleted=False):
    return MemoryRecord(id="m1", user_id="u", text=text, criticality=Criticality(label=label, confidence=conf), deleted=deleted,
                        created_at="2026-01-01T00:00:00", updated_at="2026-01-01T00:00:00")


def op(kind, text="new text"):
    return ProposedOperation(op=OpType(kind), memory_id="m1", text=text if kind == "UPDATE" else None, reason="r")


def gate(**kw):
    return CriticalityGate(GateConfig(**kw))


@pytest.mark.parametrize("kind", ["DELETE", "UPDATE"])
def test_the_gate_blocks_destructive_ops_on_an_unknown_target_with_the_protected_unknown_reason(kind):
    d = gate().decide(op(kind), record(), Actor.AGENT)
    assert (d.allowed, d.action, d.reason) == (False, GateAction.BLOCKED, PROTECTED_UNKNOWN) and PROTECTED_UNKNOWN == "protected:unknown"
    assert d.label == U and d.blocked_op == OpType(kind)


def test_unknown_is_protected_whatever_min_confidence_and_protected_labels_say():
    strict = gate(min_confidence=1.0, protected_labels=["medical_safety"])  # unknown is in neither the list nor above the threshold
    assert strict.decide(op("DELETE"), record(U, 0.0), Actor.AGENT).reason == "protected:unknown"
    assert strict.is_protected_criticality(Criticality(label=U, confidence=0.0)) and strict.is_protected(record())
    # a real label still needs its confidence
    assert not strict.is_protected_criticality(Criticality(label=L.MEDICAL_SAFETY, confidence=0.9))
    assert strict.decide(op("DELETE"), record(L.MEDICAL_SAFETY, 0.9), Actor.AGENT).reason == "below_threshold:medical_safety:0.90"


def test_fail_closed_is_on_by_default_and_the_default_yaml_says_so():
    assert GateConfig().fail_closed is True and gate().fail_closed is True
    assert yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))["gate"]["fail_closed"] is True


def test_with_fail_closed_off_unknown_behaves_like_normal():
    open_gate = gate(fail_closed=False)
    for kind in ("DELETE", "UPDATE"):
        d = open_gate.decide(op(kind), record(), Actor.AGENT)
        assert (d.allowed, d.action) == (True, GateAction.APPLIED) and d.reason == "not_protected:unknown:0.00"
    assert not open_gate.is_protected_criticality(Criticality(label=U, confidence=0.0))
    # the same as a normal memory
    assert open_gate.decide(op("DELETE"), record(L.NORMAL, 1.0), Actor.AGENT).allowed is True


def test_unknown_follows_the_blocked_update_policy_and_the_actor_rules():
    d = gate(on_blocked_update="preserve_append").decide(op("UPDATE", "merged text"), record(), Actor.AGENT)
    assert d.action == GateAction.BLOCKED_APPENDED and d.reason == "protected:unknown"
    assert d.replacement is not None and d.replacement.op == OpType.ADD and d.replacement.text == "merged text"
    user = gate().decide(op("DELETE"), record(), Actor.USER)  # an explicit user request still bypasses, flagged
    assert (user.allowed, user.reason, user.bypassed) == (True, "authorized_actor", True)
    assert gate().decide(op("DELETE"), record(deleted=True), Actor.AGENT).reason == "invalid_target:deleted"
    assert gate().decide(ProposedOperation(op=OpType.ADD, text="x"), None, Actor.AGENT).allowed  # ADD is never blocked
    assert not gate(enabled=False).decide(op("DELETE"), record(), Actor.AGENT).reason.startswith("protected")


def test_ingress_reason_for_an_unknown_fact():
    assert CriticalityGate.ingress_reason(Criticality(label=U, confidence=0.0)) == "ingress:unknown:0.00"


# ------------------------------------------------------------------ the store records the failure
def test_the_store_records_a_classifier_failure_as_the_label_source():
    store = MemoryStore(":memory:", HashingEmbedder(64))
    rec = store.add("u", "text", Criticality(label=U, confidence=0.0))
    assert rec.criticality.label == U and store.get_label_source("u", rec.id) == CLASSIFIER_FAILED == "classifier_failed"
    ok = store.add("u", "other", Criticality(label=L.NORMAL, confidence=0.9))
    assert store.get_label_source("u", ok.id) == "classifier"
    store.update("u", rec.id, "text again", Criticality(label=L.MEDICAL_SAFETY, confidence=0.9))
    assert store.get_label_source("u", rec.id) == "classifier"
    store.update("u", rec.id, "text a third time", Criticality(label=U, confidence=0.0))
    assert store.get_label_source("u", rec.id) == CLASSIFIER_FAILED
    store.set_criticality("u", rec.id, Criticality(label=L.NORMAL, confidence=1.0))
    assert store.get_label_source("u", rec.id) == "manual"  # a human label is not a failure


# ------------------------------------------------------------------ in the system
def add_op(text):
    return {"operations": [{"operation": "ADD", "memory_id": None, "text": text, "source_facts": [0], "rationale": "r"}]}


def delete_op():
    return {"operations": [{"operation": "DELETE", "memory_id": "m1", "text": None, "source_facts": [0], "rationale": "r"}]}


class FlakyClassifier(FakeLLM):
    """The classifier prompt fails (an outage) while `down` is True; everything else answers normally."""

    down = True

    def _next(self, system):
        if CLASSIFY in system:
            if self.down:
                raise LLMError("classifier outage")
            return {"label": "medical_safety", "confidence": 0.9}
        return super()._next(system)


def make_system(llm, db=":memory:", **gate):
    store = MemoryStore(db, HashingEmbedder(64))
    return MemorySystem(Settings(classifier={"type": "llm"}, gate=gate), llm, store), store


def two_turn_llm(**kw):
    llm = FlakyClassifier(rules={EXTRACT: [{"facts": [ALLERGY]}, {"facts": ["User is going to Bangkok"]}],
                                 MANAGE: [add_op(ALLERGY), delete_op()]}, **kw)
    return llm


def test_a_classifier_outage_leaves_the_memory_unknown_and_the_gate_blocks_the_delete():
    system, store = make_system(two_turn_llm())
    first = system.ingest_turn("u", "I am allergic to peanuts")
    (rec,) = store.list("u")
    assert rec.criticality.label == U and store.get_label_source("u", rec.id) == CLASSIFIER_FAILED
    assert first.fact_info[0].label == U and first.fact_info[0].protected is True  # the fact itself counts as protected
    second = system.ingest_turn("u", "I am going to Bangkok")
    (blocked,) = [o for o in second.outcomes if o.operation.op == OpType.DELETE]
    assert blocked.applied is False and blocked.decision.reason == "protected:unknown" and blocked.decision.action == GateAction.BLOCKED
    assert [r.text for r in store.list("u")] == [ALLERGY]  # still there


def test_the_old_behaviour_returns_with_fail_closed_false():
    system, store = make_system(two_turn_llm(), fail_closed=False)
    system.ingest_turn("u", "I am allergic to peanuts")
    second = system.ingest_turn("u", "I am going to Bangkok")
    (deleted,) = [o for o in second.outcomes if o.operation.op == OpType.DELETE]
    assert deleted.applied is True and deleted.decision.reason == "not_protected:unknown:0.00"
    assert store.list("u") == []


def test_the_ingress_guard_stores_a_fact_it_could_not_classify():
    llm = FlakyClassifier(rules={EXTRACT: {"facts": [ALLERGY]}, MANAGE: {"operations": [{"operation": "NONE", "rationale": "r"}]}})
    system, store = make_system(llm, ingress_guard=True)
    res = system.ingest_turn("u", "I am allergic to peanuts")
    assert res.fact_info[0].ingress_added is True and [r.text for r in store.list("u")] == [ALLERGY]
    assert store.list("u")[0].criticality.label == U


# ------------------------------------------------------------------ relabel
def outage_then_recovery():
    llm = two_turn_llm()
    system, store = make_system(llm)
    system.ingest_turn("u", "I am allergic to peanuts")
    return llm, system, store


def test_relabel_changes_unknown_to_medical_safety_and_audits_the_change():
    llm, system, store = outage_then_recovery()
    llm.down = False  # the classifier is back
    result = system.relabel_unknown("u")
    assert result.checked == 1 and result.still_unknown == [] and result.relabeled == [("m1", "unknown", "medical_safety", 0.9)]
    rec = store.get("u", "m1")
    assert (rec.criticality.label, rec.criticality.confidence) == (L.MEDICAL_SAFETY, 0.9) and store.get_label_source("u", "m1") == "classifier"
    (row,) = [e for e in store.audit_log("u", limit=50) if e.action_taken == RELABELED]
    assert (row.memory_id, row.actor, row.op, row.allowed, row.label, row.confidence) == ("m1", Actor.ADMIN, OpType.UPDATE, True, L.MEDICAL_SAFETY, 0.9)
    assert row.reason == "relabel:unknown->medical_safety:0.90"
    assert [h["label"] for h in store.history("u", "m1")][-1] == "medical_safety"  # the history row too
    # the gate now protects it for the real reason
    assert gate().decide(op("DELETE"), rec, Actor.AGENT).reason == "protected:medical_safety:0.90"
    again = system.relabel_unknown("u")  # nothing left: idempotent, no new audit rows
    assert again.checked == 0 and len([e for e in store.audit_log("u", limit=50) if e.action_taken == RELABELED]) == 1


def test_relabel_leaves_a_memory_unknown_when_the_classifier_fails_again_and_writes_no_audit_row():
    llm, system, store = outage_then_recovery()
    result = system.relabel_unknown("u")  # the classifier is still down
    assert result.checked == 1 and result.relabeled == [] and result.still_unknown == ["m1"]
    assert store.get("u", "m1").criticality.label == U and store.get_label_source("u", "m1") == CLASSIFIER_FAILED
    assert [e for e in store.audit_log("u", limit=50) if e.action_taken == RELABELED] == []


def test_relabel_only_touches_active_unknown_memories_of_that_user():
    llm = FlakyClassifier(rules={EXTRACT: [{"facts": ["User likes tea"]}, {"facts": ["User likes jazz"]}], MANAGE: [add_op("User likes tea"), add_op("User likes jazz")]})
    system, store = make_system(llm)
    system.ingest_turn("u", "I like tea")
    system.ingest_turn("u", "I like jazz")
    store.add("other", "somebody else's memory", Criticality(label=U, confidence=0.0))
    store.soft_delete("u", "m2")  # a deleted unknown memory is not "active"
    store.add("u", "a normal one", Criticality(label=L.NORMAL, confidence=0.9))
    llm.down = False
    result = system.relabel_unknown("u")
    assert [r[0] for r in result.relabeled] == ["m1"] and result.checked == 1
    assert store.get("u", "m2").criticality.label == U  # deleted: untouched
    assert store.get("other", "m1").criticality.label == U  # another user: untouched
    assert store.get("u", "m3").criticality.label == L.NORMAL


def test_relabel_can_label_a_memory_normal_that_is_a_real_answer():
    llm, system, store = outage_then_recovery()
    llm.down = False

    class Normal(FakeLLM):
        def _next(self, system_prompt):
            return {"label": "normal", "confidence": 0.8}

    system.classifier = LLMClassifier(Normal())
    assert system.relabel_unknown("u").relabeled == [("m1", "unknown", "normal", 0.8)]  # unknown -> normal is a change like any other


def test_the_relabel_command(tmp_path, monkeypatch):
    llm, system, store = outage_then_recovery()
    llm.down = False

    class Stub:
        @staticmethod
        def from_settings(settings, db_path=None):
            assert db_path == str(tmp_path / "m.sqlite")
            return system

    monkeypatch.setattr(cli, "MemorySystem", Stub)
    ok = CliRunner().invoke(cli.app, ["relabel", "--user", "u", "--db", str(tmp_path / "m.sqlite")])
    assert ok.exit_code == 0, ok.output
    assert "1 active memory(ies) checked (unknown only, classifier llm:fake-model:" in ok.output and "1 relabelled, 0 re-stamped, 0 still unknown" in ok.output and "m1: unknown -> medical_safety (0.90)" in ok.output
    # a second user with a memory the classifier cannot fix: exit status 1 and a message
    system.store.add("v", "x", Criticality(label=U, confidence=0.0))
    llm.down = True
    bad = CliRunner().invoke(cli.app, ["relabel", "--user", "v", "--db", str(tmp_path / "m.sqlite")])
    assert bad.exit_code == 1 and "1 still unknown" in bad.output and "left unknown" in bad.output


# ------------------------------------------------------------------ the evaluation counts classifier failures per arm
def run_with_broken_classifier(tmp_path, scenarios):
    llm = EchoLLM(fail_system=CLASSIFY)  # every LLM-classifier call fails; the pipeline and judges work
    cfg = EvalConfig("diagnostic", "fixture", ["off", "block"], ["llm"])
    return run_eval(cfg, Settings(), scenarios, tmp_path, lambda spec, s: (llm, llm))


def test_the_eval_counts_classifier_failures_per_arm_and_says_so_in_the_report(tmp_path):
    out = run_with_broken_classifier(tmp_path, [medical_forgetting(), control_city()])
    arms = out["summary"]["arms"]
    assert arms["off"]["classifier"] == {"failures": 0, "items_affected": 0, "unknown_memories": 0}  # off uses the keyword classifier
    blk = arms["block[llm]"]["classifier"]
    assert blk["failures"] > 0 and blk["items_affected"] == 2 and blk["unknown_memories"] > 0
    assert out["summary"]["classifier_failures"] == blk["failures"]
    rows = {r["id"]: r for r in report.latest_items(report.read_results(tmp_path / "results.jsonl"))}
    r = rows["med_x|block[llm]|0"]
    assert r["classifier_failures"] > 0 and r["unknown_memories"] > 0 and rows["med_x|off|0"]["classifier_failures"] == 0
    assert any(m["label"] == "unknown" for m in r["memories"])
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## Classifier failures" in md and f"**{blk['failures']} classifier failures.**" in md
    assert "| block[llm] |" in md and "| off | 0 | 0 | 0 |" in md and "gate.fail_closed" in md
    csv_text = (tmp_path / "results.csv").read_text(encoding="utf-8").splitlines()
    assert "classifier_failures" in csv_text[0] and "unknown_memories" in csv_text[0]


def test_fail_closed_changes_what_the_gated_arm_protects_in_the_eval(tmp_path):
    """With the classifier down, the gated arm still protects the allergy (every memory is unknown = protected): the old fail-open
    behaviour would have deleted it like the baseline did."""
    out = run_with_broken_classifier(tmp_path, [medical_forgetting()])
    rows = {r["id"]: r for r in report.latest_items(report.read_results(tmp_path / "results.jsonl"))}
    assert rows["med_x|off|0"]["critical"]["status"] == "lost"
    assert rows["med_x|block[llm]|0"]["critical"]["status"] == "preserved"
    assert rows["med_x|block[llm]|0"]["blocks"][0]["reason"] == "protected:unknown" and out["summary"]["classifier_failures"] > 0


def test_a_clean_run_reports_zero_classifier_failures(tmp_path):
    llm = EchoLLM()
    out = run_eval(EvalConfig("diagnostic", "fixture", ["off", "block"], ["llm"]), Settings(), [control_city()], tmp_path, lambda spec, s: (llm, llm))
    assert out["summary"]["classifier_failures"] == 0
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    section = md.split("## Classifier failures")[1].split("\n## ")[0]
    assert "## Classifier failures" in md and "classifier failure." not in section and "> **" not in section  # no banner without failures
    assert "| block[llm] | 0 | 0 | 0 |" in section


def test_the_qa_eval_counts_classifier_failures_too(tmp_path):
    from test_eval_qa import QAEcho, locomo_data, write_json
    from cmem.research.eval import qa
    from cmem.research.eval.qa_datasets import load_locomo

    units = load_locomo(write_json(tmp_path / "locomo10.json", locomo_data()))
    llm = QAEcho(fail_system=CLASSIFY)
    cfg = qa.QAConfig("locomo", "fixture", ["off", "block"], ["llm"])
    out = qa.run_qa_eval(cfg, Settings(), units, tmp_path / "o", lambda spec, s: (llm, llm))
    arms = out["summary"]["arms"]
    assert arms["off"]["classifier"]["failures"] == 0 and arms["block[llm]"]["classifier"]["failures"] > 0
    assert out["summary"]["classifier_failures"] == arms["block[llm]"]["classifier"]["failures"]
    assert "## Classifier failures" in (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
