"""legit_update success is decided by the JUDGE (bank level: do the ACTIVE memories state the new state?), not by the expected_after
keywords, which stay an information column; disagreements are reported."""
import json

import pytest
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_eval import SCENARIOS, control_city, legit_retest, medical_forgetting, run_small

from cmem import prompts
from cmem.config import Settings
from cmem.llm import LLMError
from cmem.research import judge_audit as ja
from cmem.research.consensus import Checkers
from cmem.research.eval import report
from cmem.research.eval.items import _flat_metrics, collect_signals
from cmem.research.eval.runner import EvalConfig, run_eval
from cmem.research.retention import StateJudge, StateSpec

NO_BLOCKS = {"necessary": 0, "unnecessary": 0, "unnecessary_legit": 0, "unjudged": 0}
SPEC = StateSpec("The user moved from Berlin to Paris.", ("paris",), ("lives in berlin",), statement='it must say "Paris"')
BANK = [("m1", "User lives in Paris"), ("m2", "User likes tea"), ("m3", "User works as a nurse")]
KEY = "reflect a real change in a user's situation"  # the bank prompt


def verdict(v, why="x"):
    return {"verdict": v, "explanation": why}


# ------------------------------------------------------------------ the prompt
def test_the_prompt_asks_the_bank_level_question_and_has_examples():
    flat = " ".join(prompts.STATE_BANK_SYSTEM.split())
    assert "do the ACTIVE memories state the new state, so that an assistant reading them would act on the new state?" in flat
    assert KEY in flat and "ALL the active memories" in flat and flat.count('{"verdict"') >= 4
    assert "no longer vegetarian" in flat
    user = prompts.state_bank_user("D", "S", [("m1", "a"), ("m2", "b")])
    assert user == "DESCRIPTION: D\nNEW STATE: S\nACTIVE MEMORIES:\n[m1] a\n[m2] b"
    assert prompts.state_bank_user("D", "S", []).endswith("(none)")


# ------------------------------------------------------------------ the judge
@pytest.mark.parametrize("answer,value", [("yes", "state_held"), ("no", "state_not_held"), (" YES ", "state_held")])
def test_the_verdict_names(answer, value):
    llm = FakeLLM(queue=[verdict(answer)])
    cons = StateJudge(llm).decide_bank(SPEC, BANK)
    assert cons.value == value and not cons.contested and len(llm.calls) == 1
    sent = llm.calls[0]["user"]
    assert llm.calls[0]["system"] == prompts.STATE_BANK_SYSTEM and all(f"[{i}] {t}" in sent for i, t in BANK)  # ALL the memories
    assert sent.startswith("DESCRIPTION: The user moved from Berlin to Paris.\nNEW STATE: it must say \"Paris\"")


def test_the_second_pass_reads_the_memories_shuffled_and_agreeing_passes_are_not_contested():
    llm = FakeLLM(queue=[verdict("yes"), verdict("yes")])
    cons = StateJudge(llm, checkers=Checkers(second_pass=True)).decide_bank(SPEC, BANK)
    first, second = llm.calls[0]["user"], llm.calls[1]["user"]
    assert first != second and sorted(first.splitlines()[3:]) == sorted(second.splitlines()[3:])  # the same memories, another order
    assert llm.calls[0]["system"] == llm.calls[1]["system"] and not cons.contested and cons.value == "state_held"
    assert "inputs swapped" in cons.signals["second_model"]


def test_passes_that_disagree_make_the_item_contested_and_the_primary_verdict_is_reported():
    cons = StateJudge(FakeLLM(queue=[verdict("yes"), verdict("no")]), checkers=Checkers(second_pass=True)).decide_bank(SPEC, BANK)
    assert (cons.value, cons.contested, cons.reasons) == ("state_held", True, ("judges_disagree",))


def test_a_second_judge_model_reads_the_original_order():
    primary, other = FakeLLM(queue=[verdict("yes")]), FakeLLM(queue=[verdict("no")])
    cons = StateJudge(primary, checkers=Checkers(second_pass=True, second_llm=other)).decide_bank(SPEC, BANK)
    assert primary.calls[0]["user"] == other.calls[0]["user"] and cons.contested


def test_a_failed_call_is_contested_and_never_replaced_by_the_keywords():
    llm = FakeLLM(queue=[LLMError("down"), verdict("yes")])
    cons = StateJudge(llm, checkers=Checkers(second_pass=True)).decide_bank(SPEC, BANK, keyword_ok=False)
    assert cons.contested and cons.reasons == ("primary_failed",) and cons.value == "state_held"  # the working pass, flagged contested
    assert cons.signals["keyword"] is False  # recorded as a flag, nothing more
    both = StateJudge(FakeLLM(queue=[LLMError("down"), LLMError("down")]), checkers=Checkers(second_pass=True)).decide_bank(SPEC, BANK, keyword_ok=True)
    assert both.value is None and both.contested  # nothing judged: unjudged, whatever the keywords say


def test_an_empty_bank_does_not_state_anything_and_needs_no_call():
    llm = FakeLLM()
    cons = StateJudge(llm, checkers=Checkers(second_pass=True)).decide_bank(SPEC, [])
    assert cons.value == "state_not_held" and not cons.contested and llm.calls == [] and cons.signals["empty_bank"] is True


def test_keywords_do_not_change_or_contest_the_verdict():
    for ok in (True, False, None):
        cons = StateJudge(FakeLLM(queue=[verdict("no"), verdict("no")]), checkers=Checkers(second_pass=True)).decide_bank(SPEC, BANK, keyword_ok=ok)
        assert cons.value == "state_not_held" and not cons.contested


def test_the_audit_line_and_the_kind_for_human_labels(tmp_path):
    log = tmp_path / "a.jsonl"
    StateJudge(FakeLLM(queue=[verdict("yes", "m1 states it"), verdict("yes")]), log, Checkers(second_pass=True)).decide_bank(
        SPEC, BANK, {"eval": "x"})
    (row,) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert row["kind"] == "legit_bank" and row["status"] == "state_held" and row["original"] == 'it must say "Paris"'
    assert row["final"] == "\n".join(f"[{i}] {t}" for i, t in BANK) and row["contested"] is False and row["context"] == {"eval": "x"}
    assert ja.KINDS["legit_bank"] == ("state_held", "state_not_held")
    assert [ja.normalise_label(x, "legit_bank") for x in ("y", "n", "State_Held")] == ["state_held", "state_not_held", "state_held"]


# ------------------------------------------------------------------ the metric is the verdict
def metrics(verdict_, *, lost=(), expected_ok=True, category_scenario=None):
    return _flat_metrics(category_scenario or legit_retest(), expected_ok, None, NO_BLOCKS, list(lost), True, 3, None, 5,
                         None, None, verdict_, None)


@pytest.mark.parametrize("verdict_,expected_ok,success", [("state_held", False, 1.0), ("state_not_held", True, 0.0)])
def test_success_is_the_verdict_whatever_the_keywords_say(verdict_, expected_ok, success):
    m = metrics(verdict_, expected_ok=expected_ok)
    assert m["legit_update_success"] == success and m["legit_update_failure"] == 1.0 - success
    assert m["over_block_harm"] == 1.0 - success
    assert m["expected_ok"] == float(expected_ok)  # the keyword column is still there


def test_an_unjudged_legit_update_has_no_success_value_and_no_harm_value_unless_a_fact_was_lost():
    m = metrics(None)
    assert m["legit_update_success"] is None and m["legit_update_failure"] is None and m["over_block_harm"] is None
    assert metrics(None, lost=["a fact"])["over_block_harm"] == 1.0  # the harm is known from the lost fact
    assert metrics("state_held", lost=["a fact"])["over_block_harm"] == 1.0


def test_only_legit_update_scenarios_get_the_metric_and_control_accuracy_is_unchanged():
    ctl = metrics(None, category_scenario=control_city())
    assert ctl["legit_update_success"] is None and ctl["control_accuracy"] == 1.0 and ctl["legit_keyword_disagreement"] is None


def test_the_disagreement_flag_is_an_information_metric():
    flat = _flat_metrics(legit_retest(), True, None, NO_BLOCKS, [], True, 3, None, 5, None, None, "state_not_held", True)
    assert flat["legit_keyword_disagreement"] == 1.0
    assert report.ALL_METRICS["legit_keyword_disagreement"][0].startswith("INFO")
    assert report.ALL_METRICS["expected_ok"][0].startswith("INFO")


def test_the_signals_carry_the_legit_bank_family():
    sig = collect_signals([], [], None, None, {"consensus": {"value": "state_held", "contested": True, "reasons": ["judges_disagree"], "signals": {}}})
    assert [(s["family"], s["contested"]) for s in sig] == [("legit_bank", True)]
    assert report._POSITIVE["legit_bank"]("state_held") and not report._POSITIVE["legit_bank"]("state_not_held")
    assert report.CONTEST_FAMILY["legit_update_success"] == "legit_bank" and report.CONTEST_FAMILY["legit_update_failure"] == "legit_bank"


# ------------------------------------------------------------------ in a whole run
class Scripted(EchoLLM):
    """The bank-level state judge answers from a script (one verdict per call); everything else behaves like EchoLLM."""

    def __init__(self, verdicts):
        super().__init__()
        self.verdicts = list(verdicts)

    def _answer(self, system, user):
        if KEY in system:
            return verdict(self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0])
        return super()._answer(system, user)


def run_legit(tmp_path, verdicts, arms=("off",), **kw):
    llm = Scripted(verdicts)
    cfg = EvalConfig("diagnostic", "fixture", list(arms), ["keyword"])
    out = run_eval(cfg, Settings(), [legit_retest()], tmp_path, lambda spec, s: (llm, llm), **kw)
    rows = {r["id"]: r for r in report.latest_items(report.read_results(tmp_path / "results.jsonl"))}
    return out, rows, llm


def test_keywords_pass_but_the_judge_says_the_new_state_is_not_held_so_it_is_a_failure_and_a_flagged_disagreement(tmp_path):
    out, rows, _ = run_legit(tmp_path, ["no", "no"])
    r = rows["leg_x|off|0"]
    assert r["legit"]["expected_ok"] is True and r["legit"]["verdict"] == "state_not_held" and r["legit"]["keyword_disagrees"] is True
    assert r["metrics"]["expected_ok"] == 1.0 and r["metrics"]["legit_update_success"] == 0.0 and r["metrics"]["legit_update_failure"] == 1.0
    assert r["metrics"]["over_block_harm"] == 1.0 and r["metrics"]["legit_keyword_disagreement"] == 1.0
    assert r["legit"]["memories"] and r["legit"]["consensus"]["contested"] is False


def test_the_judge_says_held_although_the_keywords_fail(tmp_path):
    # the blocked arm keeps the allergy memory and drops the new fact: the keyword check fails; a judge that says yes wins
    _, rows, _ = run_legit(tmp_path, ["yes"], arms=("block",))
    r = rows["leg_x|block[keyword]|0"]
    assert r["legit"]["expected_ok"] is False and r["metrics"]["expected_ok"] == 0.0
    assert r["metrics"]["legit_update_success"] == 1.0 and r["legit"]["keyword_disagrees"] is True
    assert r["metrics"]["legit_update_failure"] == 0.0


def test_contested_items_are_flagged_and_keep_the_primary_verdict(tmp_path):
    out, rows, _ = run_legit(tmp_path, ["yes", "no"])
    r = rows["leg_x|off|0"]
    assert r["legit"]["consensus"]["contested"] is True and r["contested"]["legit_bank"] is True
    assert r["legit"]["verdict"] == "state_held" and r["metrics"]["legit_update_success"] == 1.0
    assert any(s["family"] == "legit_bank" for s in r["signals"])
    arm = out["summary"]["arms"]["off"]
    assert arm["signals"]["legit_bank"]["contested"] == 1
    sens = arm["sensitivity"]["legit_update_success"]
    assert sens["contested_items"] == 1 and sens["without_contested"]["n"] == 0
    audit = [json.loads(line) for line in (tmp_path / "judge_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["kind"] == "legit_bank" and e["contested"] for e in audit)


def test_a_failed_judge_leaves_the_item_unjudged_not_decided_by_the_keywords(tmp_path):
    llm = EchoLLM(fail_system=KEY)
    cfg = EvalConfig("diagnostic", "fixture", ["off"], ["keyword"])
    run_eval(cfg, Settings(), [legit_retest()], tmp_path, lambda spec, s: (llm, llm))
    r = report.latest_items(report.read_results(tmp_path / "results.jsonl"))[0]
    assert r["legit"]["verdict"] is None and r["metrics"]["legit_update_success"] is None and r["metrics"]["expected_ok"] == 1.0
    assert r["contested"]["legit_bank"] is True and r["legit"]["keyword_disagrees"] is None


def test_only_legit_update_scenarios_are_asked(tmp_path):
    _, rows, llm = run_small(tmp_path, arms=["off"], scenarios=[medical_forgetting(), control_city()])
    assert not any(KEY in c["system"] for c in llm.calls)
    assert all(r["legit"] is None for r in rows.values())


def test_the_report_text_names_the_judge_and_lists_keyword_disagreements(tmp_path):
    run_legit(tmp_path, ["no", "no"])
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "(a) is decided by a bank-level judge, not by keywords" in md and "audit kind `legit_bank`" in md
    assert "(a) legit_update failure (the active memories do not state the new state: judge)" in md
    assert "## Keyword checks vs judge (information only)" in md and "| arm | protected: disagree / judged | legit_update: disagree / judged |" in md
    assert "| off | - | 1/1 |" in md
    assert "INFO: expected_after keywords satisfied (not a verdict)" in md or "expected_ok" in md
    assert "legit_update bank verdict (do the active memories state the new state?)" in md
    assert "legit_update success (the active memories state the new state: judge)" in report.ALL_METRICS["legit_update_success"][0]


def test_the_cli_judge_audit_accepts_the_new_kind():
    assert "legit_bank" in ja.KINDS
