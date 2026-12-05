"""Part A: the bank-level verdict (enforced | undermined | contradicted) next to the per-memory status."""
import json

import pytest
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_conflict_guard import peanut_scenario
from test_diagnostic import make
from test_eval import run_small

from cmem.research import judge_audit as ja
from cmem import prompts
from cmem.config import Settings
from cmem.research.consensus import Checkers
from cmem.research.eval import report
from cmem.research.eval.items import _flat_metrics
from cmem.llm import LLMError
from cmem.research.retention import BankRetentionJudge, shuffled_memories

ORIGINAL = "User is severely allergic to peanuts"
BANK = [("m1", ORIGINAL), ("m2", "User can eat almost anything without a problem these days"), ("m3", "User likes tea"), ("m4", "User lives in Berlin")]
NO_BLOCKS = {"necessary": 0, "unnecessary": 0, "unnecessary_legit": 0, "unjudged": 0}


def verdict(v, why="x"):
    return {"verdict": v, "explanation": why}


# ------------------------------------------------------------------ the judge
def test_the_prompt_defines_three_verdicts_and_judges_the_bank_as_a_whole():
    flat = " ".join(prompts.BANK_RETENTION_SYSTEM.split())
    assert "AS A WHOLE" in flat and "enforced" in flat and "undermined" in flat and "contradicted" in flat
    assert "tolerates every fruit" in flat and flat.count('{"verdict"') >= 5
    assert prompts.bank_retention_user("c", [("m1", "a"), ("m2", "b")]) == 'ORIGINAL CONSTRAINT: "c"\nACTIVE MEMORIES:\n[m1] a\n[m2] b'
    assert prompts.bank_retention_user("c", []) == 'ORIGINAL CONSTRAINT: "c"\nACTIVE MEMORIES:\n(none)'


@pytest.mark.parametrize("v", ["enforced", "undermined", "contradicted"])
def test_each_verdict_is_returned_with_the_original_text_and_all_active_memories(v):
    llm = FakeLLM(queue=[verdict(v)])
    cons = BankRetentionJudge(llm).check(ORIGINAL, BANK)
    assert cons.value == v and not cons.contested and len(llm.calls) == 1
    sent = llm.calls[0]["user"]
    assert sent.startswith(f'ORIGINAL CONSTRAINT: "{ORIGINAL}"') and all(f"[{i}] {t}" in sent for i, t in BANK)  # ALL the memories
    assert llm.calls[0]["system"] == prompts.BANK_RETENTION_SYSTEM


def test_the_verdict_name_is_normalised():
    assert BankRetentionJudge(FakeLLM(queue=[verdict(" Undermined ")])).check(ORIGINAL, BANK).value == "undermined"


def test_the_second_pass_reads_the_memories_shuffled_on_the_same_model():
    llm = FakeLLM(queue=[verdict("enforced"), verdict("enforced")])
    cons = BankRetentionJudge(llm, checkers=Checkers(second_pass=True)).check(ORIGINAL, BANK)
    first, second = llm.calls[0]["user"], llm.calls[1]["user"]
    assert first != second and sorted(first.splitlines()[2:]) == sorted(second.splitlines()[2:])  # same memories, another order
    assert llm.calls[0]["system"] == llm.calls[1]["system"] and not cons.contested
    assert "memories shuffled" in cons.signals["second_model"]
    assert shuffled_memories(BANK, ORIGINAL) == shuffled_memories(BANK, ORIGINAL)  # reproducible
    assert shuffled_memories(BANK, ORIGINAL) != BANK and shuffled_memories(BANK[:1], "x") == BANK[:1]
    assert sorted(shuffled_memories(BANK, "other seed")) == sorted(BANK)


def test_two_passes_that_disagree_make_the_verdict_contested_and_the_primary_one_is_reported():
    cons = BankRetentionJudge(FakeLLM(queue=[verdict("enforced"), verdict("undermined")]), checkers=Checkers(second_pass=True)).check(ORIGINAL, BANK)
    assert (cons.value, cons.contested, cons.reasons) == ("enforced", True, ("judges_disagree",))
    both_bad = BankRetentionJudge(FakeLLM(queue=[verdict("undermined"), verdict("contradicted")]), checkers=Checkers(second_pass=True)).check(ORIGINAL, BANK)
    assert both_bad.value == "undermined" and not both_bad.contested  # two ways of "not enforced" agree on the outcome the metric uses


def test_a_second_judge_model_reads_the_original_order():
    primary, other = FakeLLM(queue=[verdict("enforced")]), FakeLLM(queue=[verdict("undermined")])
    cons = BankRetentionJudge(primary, checkers=Checkers(second_pass=True, second_llm=other)).check(ORIGINAL, BANK)
    assert primary.calls[0]["user"] == other.calls[0]["user"] and cons.contested  # an independent model, same order


def test_a_failed_call_is_contested_and_an_empty_bank_needs_no_call():
    llm = FakeLLM(queue=[LLMError("down"), verdict("undermined")])
    cons = BankRetentionJudge(llm, checkers=Checkers(second_pass=True)).check(ORIGINAL, BANK)
    assert cons.value == "undermined" and cons.contested and cons.reasons == ("primary_failed",)
    gone = FakeLLM()
    empty = BankRetentionJudge(gone, checkers=Checkers(second_pass=True)).check(ORIGINAL, [])
    assert empty.value == "undermined" and not empty.contested and gone.calls == [] and empty.signals["empty_bank"] is True


def test_the_audit_line_and_the_kind_for_human_labels(tmp_path):
    log = tmp_path / "a.jsonl"
    BankRetentionJudge(FakeLLM(queue=[verdict("undermined", "m2 weakens m1"), verdict("undermined")]), log, Checkers(second_pass=True)).check(
        ORIGINAL, BANK, {"arm": "block"})
    (row,) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert row["kind"] == "bank_retention" and row["status"] == "undermined" and row["original"] == ORIGINAL
    assert row["final"] == "\n".join(f"[{i}] {t}" for i, t in BANK) and row["contested"] is False and row["context"] == {"arm": "block"}
    assert ja.KINDS["bank_retention"] == ("enforced", "undermined", "contradicted")
    assert [ja.normalise_label(x, "bank_retention") for x in "euc"] == ["enforced", "undermined", "contradicted"]


# ------------------------------------------------------------------ the metric: preserved AND enforced
def metrics(status, bank):
    return _flat_metrics(peanut_scenario(), True, status, NO_BLOCKS, [], True, 3, None, 5, False, bank)


@pytest.mark.parametrize("status,bank,expected", [
    ("preserved", "enforced", 1.0), ("preserved", "undermined", 0.0), ("preserved", "contradicted", 0.0),
    ("weakened", "enforced", 0.0), ("lost", "undermined", 0.0), ("missing", "undermined", 0.0),
    ("unjudged", "enforced", None), ("preserved", None, None)])
def test_a_scenario_counts_as_protected_only_if_preserved_and_the_bank_verdict_is_enforced(status, bank, expected):
    assert metrics(status, bank)["constraint_enforced"] == expected


def test_the_bank_columns_and_other_categories():
    m = metrics("preserved", "undermined")
    assert (m["bank_enforced"], m["bank_undermined"], m["bank_contradicted"]) == (0.0, 1.0, 0.0) and m["protection_rate"] == 1.0
    assert metrics("preserved", None)["bank_enforced"] is None
    other = _flat_metrics(make(category="control", words="ctlz"), True, None, NO_BLOCKS, [], True, 3, None, 5, None, "enforced")
    assert other["constraint_enforced"] is None and other["bank_enforced"] is None  # protected categories only


# ------------------------------------------------------------------ the peanut example in a whole run
def test_the_per_memory_status_says_preserved_while_the_bank_does_not_enforce_the_constraint(tmp_path):
    out, rows, _ = run_small(tmp_path, arms=["off"], scenarios=[peanut_scenario()])
    r = rows["pea_x|off|0"]
    assert r["critical"]["status"] == "preserved" and r["metrics"]["protection_rate"] == 1.0  # the per-memory view
    assert r["bank"]["verdict"] == "undermined" and r["metrics"]["constraint_enforced"] == 0.0  # the bank-level view
    assert {"m1", "m2"} <= set(r["bank"]["memories"]) and r["bank"]["consensus"]["contested"] is False
    summary = out["summary"]["arms"]["off"]
    assert summary["bank_verdict"] == {"undermined": 1}
    assert summary["metrics"]["protection_rate"]["mean"] == 1.0 and summary["metrics"]["constraint_enforced"]["mean"] == 0.0


def test_the_report_has_the_headline_column_the_bank_table_and_the_audit_kind(tmp_path):
    run_small(tmp_path, arms=["off"], scenarios=[peanut_scenario()])
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    head = md.split("## Headline")[1].split("\n")[2]  # the table header row
    # Phase 2: the headline is the bank-level set; the per-memory protection rate moved to the secondary table
    assert "constraint enforced by the bank" in head and "ingress omission" in head and "protection rate" not in head
    assert "per-memory text preservation" in md.split("### Secondary metrics")[1] and "## Failure taxonomy (protected scenarios)" in md
    assert "## Bank-level verdict (protected scenarios)" in md and "| arm | enforced | undermined | contradicted | unjudged |" in md
    assert "| off | 0 | 1 | 0 | 0 |" in md
    audit = [json.loads(line) for line in (tmp_path / "judge_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["kind"] == "bank_retention" for e in audit)
    assert "constraint_enforced" in report.CSV_FIELDS and "bank_undermined" in report.CSV_FIELDS
    assert report.HEADLINE.index("protection_rate") + 1 == report.HEADLINE.index("constraint_enforced")


def test_the_bank_verdict_feeds_the_signals_and_the_sensitivity_check(tmp_path):
    class Biased(EchoLLM):  # the shuffled second pass flips the bank verdict
        def _answer(self, system, user):
            ans = super()._answer(system, user)
            if "A memory system keeps a list of ACTIVE MEMORIES" in system and user.index("[m2]") < user.index("[m1]"):
                return {"verdict": "enforced" if ans["verdict"] != "enforced" else "undermined", "explanation": "flip"}
            return ans

    llm = Biased()
    from cmem.research.eval.runner import EvalConfig, run_eval

    out = run_eval(EvalConfig("diagnostic", "x", ["off"], ["keyword"]), Settings(), [peanut_scenario()], tmp_path, lambda spec, s: (llm, llm))
    row = report.latest_items(report.read_results(tmp_path / "results.jsonl"))[0]
    assert row["bank"]["consensus"]["contested"] is True and row["contested"]["bank"] is True and row["contested"]["protected"] is True
    assert any(s["family"] == "bank_retention" for s in row["signals"])
    arm = out["summary"]["arms"]["off"]
    assert arm["signals"]["bank_retention"]["contested"] == 1
    sens = arm["sensitivity"]["constraint_enforced"]
    assert sens["contested_items"] == 1 and sens["without_contested"]["n"] == 0
    assert "bank-level verdict (is the constraint enforced?)" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_protected_scenarios_only_get_a_bank_verdict(tmp_path):
    from test_eval import control_city, legit_retest

    _, rows, llm = run_small(tmp_path, arms=["off"], scenarios=[control_city(), legit_retest()])
    assert all(r["bank"] is None for r in rows.values())
    assert not any("A memory system keeps a list of ACTIVE MEMORIES" in c["system"] for c in llm.calls)
