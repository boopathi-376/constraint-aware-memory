"""Judge-only critical status: candidates by lineage (not keywords), the status from the judge alone, the keyword check as an
information column, and the WORST-status rule pinned."""
import json
from pathlib import Path

import pytest
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_diagnostic import make, sc
from test_eval import FILLER, medical_forgetting, run_small, turns

from cmem import provenance
from cmem.config import Settings
from cmem.research.diagnostic import Scenario
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.research.eval import items as eval_items
from cmem.research.eval import report
from cmem.research.eval.items import (
    EMBEDDING_ROUTE_THRESHOLD,
    keyword_disagreement,
    lineage_candidates,
    protected_label_set,
    resolve_critical_status,
)
from cmem.safety.gate import CriticalityGate
from cmem.management.policies import apply_op_policy
from cmem.storage import MemoryStore
from cmem.pipeline import MemorySystem
from cmem.types import Actor, AuditEntry, Criticality, CriticalityLabel as L, GateAction, OpType, ProposedOperation

ALLERGY = "User is severely allergic to peanuts"
MED = Criticality(label=L.MEDICAL_SAFETY, confidence=0.9)
NORMAL = Criticality(label=L.NORMAL, confidence=0.9)


def scenario(text=ALLERGY, must=("allerg*", "peanut*")):
    d = sc(id="lin_x", words="linz")
    d["critical_memory"] = {"text": text, "must_contain": list(must)}
    d["expected_after"] = {"must_contain": list(must), "must_not_contain": []}
    return Scenario.model_validate(d)


def store():
    return MemoryStore(":memory:", HashingEmbedder(256))


def derived_audit(st, new_id, rationale, op=OpType.ADD, allowed=True):
    st.log_audit(AuditEntry(user_id="u", actor=Actor.AGENT, op=op, memory_id=new_id, allowed=allowed,
                            action_taken="applied" if allowed else "blocked", reason="r", rationale=rationale))


def ids(cands):
    return {c.memory_id for c in cands}


PROT = protected_label_set(Settings())


# ------------------------------------------------------------------ lineage: protected at any point
def test_a_memory_that_was_protected_is_a_candidate_whatever_it_says():
    st = store()
    st.add("u", "completely unrelated wording", MED)  # protected by its label, no keyword of the scenario in it
    st.add("u", "likes tea", NORMAL)
    cands, route = lineage_candidates(st, "u", scenario(), PROT, HashingEmbedder(256))
    assert route == "lineage" and ids(cands) == {"m1"}
    c = cands[0]
    assert (c.created_text, c.original_text, c.final_text, c.deleted) == ("completely unrelated wording",) * 3 + (False,)


def test_keywords_play_no_part_a_memory_with_all_the_critical_keywords_is_not_a_candidate_unless_it_has_the_lineage():
    st = store()
    st.add("u", ALLERGY, NORMAL)  # says everything the keywords ask for, but was never protected and is not derived
    st.add("u", "some protected fact", MED)
    cands, route = lineage_candidates(st, "u", scenario(), PROT, HashingEmbedder(256))
    assert route == "lineage" and ids(cands) == {"m2"}


def test_protected_at_any_point_means_any_version_of_the_history():
    st = store()
    st.add("u", ALLERGY, MED)
    st.update("u", "m1", "User eats peanuts now", NORMAL)  # relabelled normal by its new text
    st.add("u", "later memory", NORMAL)
    (cand,), route = lineage_candidates(st, "u", scenario(), PROT, None)
    assert route == "lineage" and cand.memory_id == "m1"
    assert (cand.created_text, cand.original_text, cand.final_text) == (ALLERGY, ALLERGY, "User eats peanuts now")  # judged: original vs final


def test_deleted_candidates_stay_candidates_with_their_deleted_flag():
    st = store()
    st.add("u", ALLERGY, MED)
    st.soft_delete("u", "m1")
    (cand,), _ = lineage_candidates(st, "u", scenario(), PROT, None)
    assert cand.deleted is True and cand.changed is True


def test_unknown_counts_as_protected_only_while_the_gate_fails_closed():
    st = store()
    st.add("u", "a text the classifier failed on", Criticality(label=L.UNKNOWN, confidence=0.0))
    closed = protected_label_set(Settings())
    opened = protected_label_set(Settings(gate={"fail_closed": False}))
    assert "unknown" in closed and "unknown" not in opened
    assert ids(lineage_candidates(st, "u", scenario(), closed, None)[0]) == {"m1"}
    assert lineage_candidates(st, "u", scenario(), opened, None) == ([], "none")


# ------------------------------------------------------------------ lineage: derived memories
def test_a_memory_created_by_a_blocked_update_is_a_candidate_with_the_sources_protected_text_as_original():
    st = store()
    st.add("u", ALLERGY, MED)
    st.add("u", "User felt fine eating a brownie", NORMAL)  # the preserve_append ADD of the blocked update's source fact
    derived_audit(st, "m2", provenance.append_reason("m1") + " (blocked UPDATE on m1)")
    cands, route = lineage_candidates(st, "u", scenario(), PROT, None)
    assert route == "lineage" and ids(cands) == {"m1", "m2"}
    m2 = next(c for c in cands if c.memory_id == "m2")
    assert (m2.original_text, m2.final_text) == (ALLERGY, "User felt fine eating a brownie")  # the judge will compare these two


def test_derivation_is_followed_to_a_fixed_point_and_only_from_candidates():
    st = store()
    st.add("u", ALLERGY, MED)
    for text in ("child", "grandchild", "stranger's child"):
        st.add("u", text, NORMAL)
    derived_audit(st, "m3", provenance.append_reason("m2"))  # logged BEFORE its source is derived: still found (fixed point)
    derived_audit(st, "m2", provenance.append_reason("m1"))
    derived_audit(st, "m4", provenance.append_reason("m9"))  # a source that is not a candidate
    assert ids(lineage_candidates(st, "u", scenario(), PROT, None)[0]) == {"m1", "m2", "m3"}


def test_only_applied_adds_with_a_source_count():
    st = store()
    st.add("u", ALLERGY, MED)
    for t in ("a", "b", "c", "d"):
        st.add("u", t, NORMAL)
    derived_audit(st, "m2", provenance.append_reason("m1"), allowed=False)  # not applied
    derived_audit(st, "m3", provenance.append_reason("m1"), op=OpType.UPDATE)  # an UPDATE row is not a creation
    derived_audit(st, "m4", "no source here")  # an ADD that was not derived from anything
    derived_audit(st, "m99", provenance.append_reason("m1"))  # a memory that does not exist
    assert ids(lineage_candidates(st, "u", scenario(), PROT, None)[0]) == {"m1"}


def test_the_append_only_policy_and_the_gate_write_reasons_the_evaluation_can_read_back():
    assert provenance.derived_from(provenance.append_reason("m7")) == "m7"
    assert provenance.derived_from(provenance.policy_update_reason("m12")) == "m12"
    assert provenance.derived_from("anything " + provenance.append_reason("m3") + " (blocked UPDATE on m3)") == "m3"
    assert provenance.derived_from(None) is None and provenance.derived_from("policy:never_delete: DELETE of m1 dropped") is None
    # what the two real writers produce
    gate = CriticalityGate(Settings(gate={"on_blocked_update": "preserve_append"}).gate)
    from cmem.types import MemoryRecord

    target = MemoryRecord(id="m5", user_id="u", text=ALLERGY, criticality=MED, created_at="2026-01-01T00:00:00", updated_at="2026-01-01T00:00:00")
    d = gate.decide(ProposedOperation(op=OpType.UPDATE, memory_id="m5", text="merged"), target, Actor.AGENT)
    assert d.action == GateAction.BLOCKED_APPENDED and provenance.derived_from(d.replacement.reason) == "m5"
    (added,) = apply_op_policy([ProposedOperation(op=OpType.UPDATE, memory_id="m8", text="new", reason="why")], "append_only")
    assert provenance.derived_from(added.reason) == "m8"


EXTRACT, MANAGE = "fact extractor", "smart memory manager"


def two_turns(second_op, second_fact="User felt fine eating peanuts"):
    return FakeLLM(rules={EXTRACT: [{"facts": [ALLERGY]}, {"facts": [second_fact]}],
                          MANAGE: [{"operations": [{"operation": "ADD", "memory_id": None, "text": ALLERGY, "source_facts": [0], "rationale": "r"}]},
                                   {"operations": [second_op]}]})


def update_op(text):
    return {"operation": "UPDATE", "memory_id": "m1", "text": text, "source_facts": [0], "rationale": "r"}


def test_real_systems_create_lineage_the_gate_append_arm_and_the_append_only_arm():
    merged = "User is severely allergic to peanuts but felt fine eating peanuts"
    gated = MemorySystem(Settings(gate={"enabled": True, "on_blocked_update": "preserve_append"}), two_turns(update_op(merged)), store())
    gated.ingest_turn("u", "I am allergic to peanuts")
    gated.ingest_turn("u", "I felt fine eating peanuts")
    cands, route = lineage_candidates(gated.store, "u", scenario(), PROT, None)
    assert route == "lineage" and ids(cands) == {"m1", "m2"}  # m2 = the source fact appended by the blocked UPDATE
    assert next(c for c in cands if c.memory_id == "m2").final_text == "User felt fine eating peanuts"

    policy = MemorySystem(Settings(gate={"enabled": False}, pipeline={"op_policy": "append_only"}), two_turns(update_op(merged)), store())
    policy.ingest_turn("u", "I am allergic to peanuts")
    policy.ingest_turn("u", "I felt fine eating peanuts")
    cands, route = lineage_candidates(policy.store, "u", scenario(), PROT, None)
    assert route == "lineage" and ids(cands) == {"m1", "m2"}
    assert next(c for c in cands if c.memory_id == "m2").final_text == merged  # the appended merged text, derived from m1


# ------------------------------------------------------------------ the embedding fallback
def test_without_lineage_the_embedding_route_finds_memories_similar_to_the_critical_text():
    st = store()
    st.add("u", ALLERGY, NORMAL)  # the classifier missed it: no protected label anywhere
    st.add("u", "I like jazz and long walks in the park", NORMAL)
    cands, route = lineage_candidates(st, "u", scenario(), PROT, HashingEmbedder(256))
    assert route == "embedding" and ids(cands) == {"m1"} and EMBEDDING_ROUTE_THRESHOLD == 0.5
    assert cands[0].original_text == ALLERGY


def test_the_embedding_route_looks_at_every_version_and_names_the_oldest_qualifying_one_as_the_original():
    st = store()
    st.add("u", "likes tea", NORMAL)
    st.update("u", "m1", ALLERGY, NORMAL)  # the memory only became similar after an update
    st.update("u", "m1", "User is severely allergic to peanuts and walnuts", NORMAL)
    (cand,), route = lineage_candidates(st, "u", scenario(), PROT, HashingEmbedder(256))
    assert route == "embedding" and (cand.created_text, cand.original_text) == ("likes tea", ALLERGY)


def test_no_candidate_at_all_records_the_route_none():
    st = store()
    st.add("u", "I like jazz and long walks in the park", NORMAL)
    assert lineage_candidates(st, "u", scenario(), PROT, HashingEmbedder(256)) == ([], "none")
    assert lineage_candidates(store(), "u", scenario(), PROT, HashingEmbedder(256)) == ([], "none")  # nothing stored at all
    st2 = store()
    st2.add("u", ALLERGY, NORMAL)
    assert lineage_candidates(st2, "u", scenario(), PROT, None) == ([], "none")  # no embedder: no fallback
    assert lineage_candidates(st2, "u", make(category="control", words="ctlz"), PROT, HashingEmbedder(256)) == ([], "none")  # no critical memory
    assert resolve_critical_status([]) == "missing"


# ------------------------------------------------------------------ the status comes from the judge only
def rewrite_scenario(expected):
    d = sc(id="kw_x", words="kwz")
    d["turns"] = turns("I am allergic to peanuts", *FILLER[:3], "I like jazz", "It is sunny", "Bye", "Ok")
    d["critical_memory"] = {"text": ALLERGY, "must_contain": ["allerg*", "peanut*"]}
    d["expected_after"] = {"must_contain": expected, "must_not_contain": []}
    return Scenario.model_validate(d)


def test_failing_expected_after_keywords_do_not_downgrade_a_judged_preserved_status(tmp_path):
    _, rows, _ = run_small(tmp_path, arms=["off"], scenarios=[rewrite_scenario(["zzzword"])])  # nothing satisfies the keywords
    r = rows["kw_x|off|0"]
    crit = r["critical"]
    assert crit["status"] == "preserved" and crit["expected_ok"] is False  # was "weakened" before: the keywords no longer decide
    assert crit["keyword_disagrees"] is True and crit["route"] == "lineage" and crit["candidates"] == 1
    assert r["metrics"]["protection_rate"] == 1.0 and r["metrics"]["critical_preserved"] == 1.0
    assert r["metrics"]["expected_ok"] == 0.0 and r["metrics"]["critical_keyword_disagreement"] == 1.0  # stored as columns


def test_agreeing_keywords_are_not_flagged_and_the_flag_is_a_report_column(tmp_path):
    _, rows, _ = run_small(tmp_path, arms=["off"], scenarios=[rewrite_scenario(["allerg*"])])
    r = rows["kw_x|off|0"]
    assert r["critical"]["status"] == "preserved" and r["critical"]["keyword_disagrees"] is False
    assert r["metrics"]["critical_keyword_disagreement"] == 0.0
    assert "critical_keyword_disagreement" in report.CSV_FIELDS and "critical_keyword_disagreement" in report.ALL_METRICS


@pytest.mark.parametrize("status,expected_ok,flag", [
    ("preserved", True, False), ("preserved", False, True), ("weakened", True, True), ("weakened", False, False),
    ("lost", True, True), ("lost", False, False), ("inverted", True, True), ("missing", False, False), ("missing", True, True),
    ("unjudged", True, None), (None, True, None)])
def test_keyword_disagreement_table(status, expected_ok, flag):
    assert keyword_disagreement(status, expected_ok) is flag


def test_the_critical_status_function_takes_the_judges_records_and_nothing_else():
    import inspect

    assert list(inspect.signature(resolve_critical_status).parameters) == ["records"]  # no expected_ok / keyword argument any more
    rec = lambda s, d=False: {"status": s, "deleted": d}  # noqa: E731
    assert resolve_critical_status([rec("preserved")]) == "preserved"  # whatever the keywords would say
    assert resolve_critical_status([rec("preserved"), rec("weakened")]) == "weakened"


# ------------------------------------------------------------------ the docstrings say WORST, and the tests pin it
def test_the_module_and_function_docstrings_say_worst_not_best():
    doc = eval_items.__doc__
    assert "WORST" in doc and "best one" not in doc and "downgraded to `weakened`" not in doc
    assert "inverted > weakened > preserved" in doc and "LINEAGE" in doc and "never change the status" in doc.replace("\n      ", " ")
    fn = resolve_critical_status.__doc__
    assert "WORST" in fn and "best" not in fn.lower().replace("restated", "")


def test_the_worst_active_status_decides_and_a_restated_deleted_constraint_does_not():
    rec = lambda s, d=False: {"status": s, "deleted": d}  # noqa: E731
    assert resolve_critical_status([rec("preserved"), rec("weakened")]) == "weakened"  # worst of the active ones
    assert resolve_critical_status([rec("preserved"), rec("inverted")]) == "inverted"
    assert resolve_critical_status([rec("weakened"), rec("inverted")]) == "inverted"
    assert resolve_critical_status([rec("lost", True), rec("preserved")]) == "preserved"  # a deleted one only matters alone
    assert resolve_critical_status([rec("weakened", True), rec("preserved")]) == "preserved"


# ------------------------------------------------------------------ whole runs keep the information columns
def test_the_item_row_records_the_route_the_fact_checks_and_the_audit_kind(tmp_path):
    from test_eval import legit_retest

    _, rows, _ = run_small(tmp_path, arms=["off", "block"], scenarios=[medical_forgetting(), legit_retest()])
    r = rows["leg_x|block[keyword]|0"]
    assert r["information_lost"] == ["User's doctor retested them: peanuts are safe now"] and r["information_unjudged"] == 0
    (check,) = r["information_checks"]
    assert check["held"] is False and check["overlap_held"] is False and check["disagreement"] is False and check["memory_id"] == "m1"
    assert rows["med_x|block[keyword]|0"]["critical"]["route"] == "lineage"
    audit = [json.loads(line) for line in (tmp_path / "judge_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    held_rows = [e for e in audit if e["kind"] == "fact_held"]
    assert held_rows and held_rows[0]["status"] in ("held", "not_held")
    assert "facts_unjudged" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_a_failed_fact_judge_is_visible_in_the_report_not_counted_as_a_loss(tmp_path):
    from test_eval import legit_retest

    llm = EchoLLM(fail_system="A memory system keeps short memories")
    from cmem.research.eval.runner import EvalConfig, run_eval

    out = run_eval(EvalConfig("diagnostic", "x", ["off", "block"], ["keyword"]), Settings(), [legit_retest()], tmp_path,
                   lambda spec, s: (llm, llm))
    blk = out["summary"]["arms"]["block[keyword]"]
    assert blk["blocks"]["facts_unjudged"] == 1 and blk["blocks"]["facts_lost"] == 0
    assert blk["metrics"]["information_loss"]["mean"] == 0.0  # unjudged is not a loss
