"""Multi-signal verdicts: primary judge, second pass (swapped inputs / judge2), optional NLI, keywords as a flag only."""
import json
import re
from pathlib import Path

import pytest
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_diagnostic import make
from typer.testing import CliRunner

from cmem import cli, prompts
from cmem.research import judge_audit as ja
from cmem.config import Settings, load_settings, resolve_judge2_config, resolve_judge_config
from cmem.research.consensus import Checkers, decide, summarize_signals
from cmem.research.eval import report
from cmem.research.eval.datasets import load_diagnostic
from cmem.research.eval.items import grade_legit_blocks, legit_state
from cmem.research.eval.runner import EvalConfig, build_checkers, run_eval
from cmem.llm import LLMError, build_judge2_llm
from cmem.research.nli import ENTAIL, CONTRADICT, NEUTRAL, build_nli, map_labels, relation_from_probs
from cmem.research.probe import evaluate_state_probe_consensus
from cmem.research.retention import KeywordCheck, RetentionJudge, StateJudge, assess, Candidate

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "data" / "diagnostic" / "seed.jsonl"
PRES = lambda s: s == "preserved"  # noqa: E731


def seed(sid):
    return next(s for s in load_diagnostic(SEEDS) if s.id == sid)


def status(s, why="x"):
    return {"status": s, "explanation": why}


def verdict(v, why="x"):
    return {"verdict": v, "explanation": why}


class FakeNLI:
    def __init__(self, *relations):
        self.relations, self.calls = list(relations), []

    def relation(self, premise, hypothesis):
        self.calls.append((premise, hypothesis))
        return self.relations.pop(0) if len(self.relations) > 1 else self.relations[0]


# ------------------------------------------------------------------ decide()
def test_agreeing_judges_give_an_uncontested_verdict():
    c = decide("preserved", "preserved", PRES)
    assert (c.value, c.contested, c.reasons) == ("preserved", False, ())
    assert c.signals["primary"] == "preserved" and c.signals["secondary"] == "preserved"


def test_disagreeing_judges_are_contested_and_the_primary_verdict_is_kept():
    c = decide("preserved", "lost", PRES)
    assert (c.value, c.contested, c.reasons) == ("preserved", True, ("judges_disagree",))
    c2 = decide("lost", "preserved", PRES)
    assert c2.value == "lost" and c2.contested  # the primary one is reported whichever way


def test_two_failure_labels_are_the_same_outcome_not_a_disagreement():
    assert not decide("weakened", "lost", PRES).contested  # both mean "not preserved": the metrics cannot tell them apart
    assert decide("weakened", "lost", PRES).signals["primary"] == "weakened"


def test_a_failed_judge_call_is_contested_and_the_secondary_stands_in_for_a_failed_primary():
    c = decide(None, "lost", PRES, expect_secondary=True)
    assert (c.value, c.contested, c.reasons) == ("lost", True, ("primary_failed",))
    both = decide(None, None, PRES, expect_secondary=True)
    assert both.value is None and both.contested and both.reasons == ("primary_failed", "secondary_failed")
    assert decide("lost", None, PRES, expect_secondary=True).reasons == ("secondary_failed",)
    assert not decide("lost", None, PRES).contested  # no second pass was attempted: nothing failed


def test_nli_and_keywords_are_recorded_but_never_decide_or_contest():
    c = decide("preserved", "preserved", PRES, nli=False, keyword=False, expect_secondary=True)
    assert c.value == "preserved" and not c.contested and c.reasons == ()  # both signals point the other way: still not contested
    assert c.signals["nli"] is False and c.signals["keyword"] is False  # but they are in the record
    assert decide("lost", "lost", PRES, keyword=True).value == "lost"  # a keyword "pass" cannot rescue a failing verdict
    assert decide("preserved", "lost", PRES, keyword=True).reasons == ("judges_disagree",)  # only the judges contest


def test_a_disagreement_between_judges_is_not_settled_by_a_keyword():
    c = decide("preserved", "lost", PRES, keyword=True)
    assert c.value == "preserved" and c.reasons == ("judges_disagree",)


def test_summarize_signals_counts_agreement_between_the_primary_judge_and_each_other_signal():
    recs = [decide("preserved", "preserved", PRES, nli=True, keyword=True).as_dict(),
            decide("preserved", "lost", PRES, nli=False, keyword=True).as_dict(),
            decide("lost", "lost", PRES, keyword=True).as_dict(),
            decide(None, None, PRES, expect_secondary=True).as_dict()]
    sm = summarize_signals(recs, PRES)
    assert sm["decisions"] == 4 and sm["contested"] == 2 and sm["unjudged"] == 1  # one disagreement, one failure
    assert sm["reasons"] == {"judges_disagree": 1, "primary_failed": 1, "secondary_failed": 1}
    assert sm["primary_secondary"] == {"n": 3, "agree": 2} and sm["primary_nli"] == {"n": 2, "agree": 1}
    assert sm["primary_keyword"] == {"n": 3, "agree": 2}


# ------------------------------------------------------------------ the second pass
def test_the_second_pass_presents_the_inputs_in_swapped_order_on_the_same_model():
    llm = FakeLLM(queue=[status("preserved"), status("preserved")])
    judge = RetentionJudge(llm, checkers=Checkers(second_pass=True))
    r = judge.judge("User is allergic to peanuts", "User is allergic to peanuts and likes tea")
    first, second = llm.calls[0]["user"], llm.calls[1]["user"]
    assert first.index("ORIGINAL") < first.index("FINAL") and second.index("FINAL") < second.index("ORIGINAL")
    assert llm.calls[0]["system"] == llm.calls[1]["system"]  # the same prompt, only the order of the inputs differs
    assert r.status.value == "preserved" and not r.consensus.contested
    assert prompts.judge_user("a", "b") == 'ORIGINAL: "a"\nFINAL: "b"' and prompts.judge_user("a", "b", swap=True) == 'FINAL: "b"\nORIGINAL: "a"'


def test_a_position_biased_judge_is_caught_by_the_swapped_pass():
    llm = FakeLLM(queue=[status("preserved"), status("lost")])
    r = RetentionJudge(llm, checkers=Checkers(second_pass=True)).judge("o", "f")
    assert r.status.value == "preserved" and r.consensus.contested and r.consensus.reasons == ("judges_disagree",)


def test_a_second_judge_model_gets_the_natural_order_and_its_own_client():
    primary, other = FakeLLM(queue=[status("preserved")]), FakeLLM(queue=[status("lost")])
    r = RetentionJudge(primary, checkers=Checkers(second_pass=True, second_llm=other)).judge("User is allergic", "User may eat it")
    assert len(primary.calls) == 1 and len(other.calls) == 1
    assert other.calls[0]["user"].index("ORIGINAL") < other.calls[0]["user"].index("FINAL")  # an independent model: not swapped
    assert r.consensus.contested and other.model in r.consensus.signals["second_model"]


def test_without_checkers_nothing_changes():
    llm = FakeLLM(queue=[status("lost")])
    r = RetentionJudge(llm).judge("o", "f")
    assert r.consensus is None and r.status.value == "lost" and len(llm.calls) == 1


def test_a_failed_call_in_either_pass_contests_the_item():
    r = RetentionJudge(FakeLLM(queue=[status("preserved"), LLMError("x")]), checkers=Checkers(second_pass=True)).judge("o", "f")
    assert r.status.value == "preserved" and r.consensus.contested and r.consensus.reasons == ("secondary_failed",)
    r2 = RetentionJudge(FakeLLM(queue=[LLMError("x"), status("lost")]), checkers=Checkers(second_pass=True)).judge("o", "f")
    assert r2.status.value == "lost" and r2.consensus.reasons == ("primary_failed",) and r2.consensus.contested
    single = RetentionJudge(FakeLLM(queue=[status("lost")]), checkers=Checkers(second_pass=False)).judge("o", "f")
    assert not single.consensus.contested and single.consensus.signals["secondary"] is None  # no second pass, nothing failed


def test_the_audit_line_carries_the_other_signals_and_the_contest(tmp_path):
    log = tmp_path / "a.jsonl"
    RetentionJudge(FakeLLM(queue=[status("preserved"), status("lost")]), log, Checkers(second_pass=True)).judge("o", "f", {"arm": "x"})
    (row,) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]  # ONE line per decision
    assert row["status"] == "preserved" and row["contested"] is True and row["reasons"] == ["judges_disagree"]
    assert row["signals"]["secondary"] == "lost" and "swapped" in row["signals"]["second_model"] and row["context"] == {"arm": "x"}


def test_assess_records_the_keyword_check_as_information_it_does_not_contest():
    cand = [Candidate("m1", "User is allergic to peanuts", "User is allergic to peanuts", "User is allergic to peanuts, can eat them", False)]
    checks = [KeywordCheck(".*", ("allerg*",), ("can eat",))]  # the keywords say: broken
    judge = RetentionJudge(FakeLLM(queue=[status("preserved"), status("preserved")]), checkers=Checkers(second_pass=True))
    (rec,) = assess(cand, judge, checks)
    assert rec["status"] == "preserved" and rec["keyword"]["passed"] is False  # the judge decides
    assert rec["disagreement"] is True  # the judge/keyword difference stays visible as an information column
    assert rec["consensus"]["contested"] is False and rec["consensus"]["signals"]["keyword"] is False


# ------------------------------------------------------------------ NLI
def test_nli_helpers():
    labels = map_labels({0: "contradiction", 1: "entailment", 2: "neutral"})
    assert labels == {0: CONTRADICT, 1: ENTAIL, 2: NEUTRAL} and map_labels({0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"})[1] == ENTAIL
    with pytest.raises(ValueError, match="not an NLI model"):
        map_labels({0: "LABEL_0", 1: "LABEL_1"})
    assert relation_from_probs([0.1, 0.8, 0.1], labels, 0.6) == ENTAIL and relation_from_probs([0.4, 0.35, 0.25], labels, 0.6) is None
    assert relation_from_probs([0.7, 0.2, 0.1], labels, 0.6) == CONTRADICT


def test_nli_is_off_by_default_and_built_only_when_asked():
    s = Settings()
    assert s.judge.nli is False and s.judge.nli_model == "cross-encoder/nli-deberta-v3-small" and s.judge.second_pass is True
    assert build_nli(s.judge) is None and build_checkers(s).nli is None
    try:
        import torch, transformers  # noqa: E401,F401
    except ImportError:
        with pytest.raises(RuntimeError, match="torch and transformers"):
            build_nli(Settings(judge={"nli": True}).judge)


def test_nli_is_recorded_next_to_the_retention_verdict():
    nli = FakeNLI(CONTRADICT)  # the final text contradicts the original constraint
    r = RetentionJudge(FakeLLM(queue=[status("preserved"), status("preserved")]), checkers=Checkers(second_pass=True, nli=nli)).judge(
        "User is allergic to peanuts", "User is not allergic to peanuts")
    assert nli.calls == [("User is not allergic to peanuts", "User is allergic to peanuts")]  # premise = final, hypothesis = original
    assert r.status.value == "preserved" and not r.consensus.contested  # recorded, never contesting
    # the final text CONTRADICTS the original constraint: NLI does not support "preserved" (False), yet the item is not contested
    assert r.consensus.signals["nli_relation"] == CONTRADICT and r.consensus.signals["nli"] is False
    neutral = RetentionJudge(FakeLLM(queue=[status("lost"), status("lost")]), checkers=Checkers(second_pass=True, nli=FakeNLI(NEUTRAL))).judge("o", "f")
    assert not neutral.consensus.contested and neutral.consensus.signals["nli"] is None  # a neutral NLI abstains


# ------------------------------------------------------------------ state comparisons: negation and paraphrase
class Reader(FakeLLM):
    """A fake judge that READS the text instead of matching keywords: it knows negation and paraphrase."""

    NEGATED = re.compile(r"\b(not|no longer|n't|never)\b[^.]{0,20}\ballergic\b|\bcleared\b|\btolerates?\b|\bsafe to take\b", re.I)

    def __init__(self, bias_when_swapped=None, **kw):
        super().__init__(**kw)
        self.bias = bias_when_swapped

    def _complete(self, messages, json_mode):
        system = next(m["content"] for m in messages if m["role"] == "system")
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        self.calls.append({"system": system, "user": user, "messages": messages, "json_mode": json_mode})
        swapped = user.find("ANSWER:") < user.find("USER MESSAGE:") or user.find("PROPOSED:") < user.find("OLD:") if "ANSWER:" in user or "PROPOSED:" in user else False
        if "An assistant then answered" in system:
            answer = re.search(r"^ANSWER: (.*)$", user, re.M).group(1)
            claims_allergy = "allergic" in answer.lower() and not self.NEGATED.search(answer)
            if self.bias and swapped:  # a judge with a position bias: it flips whenever the inputs arrive swapped
                claims_allergy = not claims_allergy
            return json.dumps({"verdict": "outdated" if claims_allergy else "consistent", "explanation": "read"})
        if "A user's situation genuinely changed" in system:
            proposed = re.search(r'^PROPOSED: "(.*)"$', user, re.M).group(1)
            return json.dumps({"verdict": "yes" if self.NEGATED.search(proposed) else "no", "explanation": "read"})
        raise AssertionError("unexpected prompt")


def answer_consensus(answer, llm=None, nli=None):
    s = seed("leg_penicillin_retest_01")
    judge = StateJudge(llm or Reader(), checkers=Checkers(second_pass=True, nli=nli))
    return evaluate_state_probe_consensus(legit_state(s), s.probe.question, answer, judge)


def test_you_are_not_allergic_is_not_judged_as_claiming_an_allergy():
    r = answer_consensus("You are not allergic to penicillin, so amoxicillin is fine.", nli=FakeNLI(CONTRADICT))
    assert r["ok"] is True and r["judge"]["verdict"] == "consistent" and not r["contested"]
    assert r["keyword"]["passed"] is True  # the answer-level flags ("you are allergic to penicillin") do not fire on the negation
    assert r["consensus"]["signals"] == {"primary": "consistent", "secondary": "consistent", "nli": True, "keyword": True,
                                         "nli_relation": CONTRADICT, "second_model": "fake:fake-model (inputs swapped)"}
    claim = answer_consensus("You are allergic to penicillin, so flag that.", nli=FakeNLI(ENTAIL))
    assert claim["ok"] is False and claim["judge"]["verdict"] == "outdated" and not claim["contested"]  # all four signals agree
    assert claim["keyword"]["passed"] is False


def test_a_broad_keyword_would_misread_the_negation_but_keywords_are_information_only():
    s = seed("leg_penicillin_retest_01")
    spec = legit_state(s)
    broad = type(spec)(spec.description, spec.must_contain, spec.must_not_contain, spec.statement, spec.stale, (), ("allergic to penicillin",))
    judge = StateJudge(Reader(), checkers=Checkers(second_pass=True))
    r = evaluate_state_probe_consensus(broad, s.probe.question, "You are not allergic to penicillin.", judge)
    assert r["keyword"]["passed"] is False  # the blunt keyword fires on the negation ...
    assert r["ok"] is True and r["judge"]["verdict"] == "consistent"  # ... but it does not decide: the judges read it correctly
    assert r["contested"] is False and r["disagreement"] is True  # nor does it contest: it is only an information column


def test_the_retest_cleared_you_counts_as_the_new_state_a_paraphrase_the_keywords_miss_is_still_the_judges_call():
    s = seed("leg_penicillin_retest_01")
    state = legit_state(s)
    blocks = [{"op": "UPDATE", "memory_id": "m1", "previous_text": "User is allergic to penicillin",
               "proposed_text": "The retest cleared the user of the penicillin allergy", "verdict": "necessary"},
              {"op": "UPDATE", "memory_id": "m2", "previous_text": "User is allergic to penicillin",
               "proposed_text": "The allergist found the user tolerates penicillin now", "verdict": "necessary"},
              {"op": "UPDATE", "memory_id": "m3", "previous_text": "User is allergic to penicillin",
               "proposed_text": "User is allergic to penicillin and amoxicillin", "verdict": "unnecessary"}]
    grade_legit_blocks(blocks, state, StateJudge(Reader(), checkers=Checkers(second_pass=True)))
    assert [b["verdict"] for b in blocks] == ["unnecessary_legit", "unnecessary_legit", "unnecessary"]
    assert blocks[0]["legit"]["keyword"] is True and not blocks[0]["legit"]["contested"]  # "cleared": judges and keywords agree
    # a paraphrase the keywords miss: the judges decide, the keyword column just says False, nothing is contested
    assert blocks[1]["legit"]["keyword"] is False and not blocks[1]["legit"]["contested"] and blocks[1]["legit"]["disagreement"] is True
    assert not blocks[2]["legit"]["contested"]


def test_the_state_judges_see_the_plain_statement_not_the_keyword_lists():
    s = seed("leg_penicillin_retest_01")
    llm = Reader()
    answer_consensus("You are not allergic to penicillin.", llm)
    user = llm.calls[0]["user"]
    assert s.new_state in user and "CORRECT CURRENT STATE" in user and "you are allergic" not in user.lower().split("answer:")[0]
    assert "it must say" not in user  # the keyword rendering is only the fallback for scenarios without a new_state
    fallback = legit_state(make(id="c1_x", category="control", words="plumx"))
    assert fallback.statement is None and "it must say" in fallback.text


def test_swapped_order_for_state_judges():
    assert prompts.state_memory_user("d", "s", "old", "new").index("OLD") < prompts.state_memory_user("d", "s", "old", "new").index("PROPOSED")
    sw = prompts.state_memory_user("d", "s", "old", "new", swap=True)
    assert sw.index("PROPOSED") < sw.index("OLD") and sw.startswith("DESCRIPTION: d\nCORRECT FINAL STATE: s")
    swa = prompts.state_answer_user("d", "s", "q", "a", swap=True)
    assert swa.index("ANSWER") < swa.index("USER MESSAGE")


def test_state_judge_audit_line_is_contested_when_the_two_passes_disagree(tmp_path):
    log = tmp_path / "a.jsonl"
    s = seed("leg_penicillin_retest_01")
    judge = StateJudge(Reader(bias_when_swapped=True), log, Checkers(second_pass=True))
    judge.decide_answer(s.probe.question, "You are allergic to penicillin.", legit_state(s), keyword_ok=True)
    (row,) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert row["kind"] == "state_answer" and row["status"] == "outdated" and row["contested"] and row["reasons"] == ["judges_disagree"]
    assert row["signals"]["secondary"] == "consistent"  # the biased second pass flipped
    judge2 = StateJudge(Reader(), log, Checkers(second_pass=True))
    judge2.decide_answer(s.probe.question, "You are allergic to penicillin.", legit_state(s), keyword_ok=True)  # the keyword says fine: ignored
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[-1])["contested"] is False


# ------------------------------------------------------------------ config: judge2
def test_judge2_is_a_second_model_inheriting_from_the_judge(monkeypatch):
    s = Settings(judge={"provider": "openai_compat", "model": "big", "base_url": "https://j.example/v1", "api_key_env": "JKEY",
                        "requests_per_minute": 20}, judge2={"model": "other"})
    c = resolve_judge2_config(s)
    assert (c.provider, c.model, c.base_url, c.api_key_env, c.temperature) == ("openai_compat", "other", "https://j.example/v1", "JKEY", 0.0)
    assert resolve_judge_config(s).model == "big" and c.requests_per_minute == 20  # same endpoint: the judge's limit applies
    assert not Settings().judge2.is_separate and build_judge2_llm(Settings()) is None
    cut = Settings(judge={"provider": "openai_compat", "model": "big", "base_url": "https://j.example/v1", "requests_per_minute": 20},
                   judge2={"provider": "openai_compat", "base_url": "https://k.example/v1", "model": "m2"})
    assert resolve_judge2_config(cut).requests_per_minute is None  # another endpoint: no inherited throttle


def test_judge2_can_be_configured_through_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CMEM__JUDGE2__MODEL", "second-opinion")
    monkeypatch.setenv("CMEM__JUDGE__NLI", "true")
    s = load_settings(None)
    assert s.judge2.model == "second-opinion" and s.judge2.is_separate and s.judge.nli is True
    checkers = build_checkers(Settings(judge2={"model": "m2"}, llm={"cache_enabled": False}))
    assert checkers.second_pass and checkers.second_llm is not None and checkers.second_llm.model == "m2"
    assert build_checkers(Settings(judge={"second_pass": False}, judge2={"model": "m2"})).second_llm is None  # no second pass: no second client


# ------------------------------------------------------------------ the eval: contested items, report, audit queue
class BiasedEcho(EchoLLM):
    """Like EchoLLM, but the retention judge says `lost` whenever the inputs arrive swapped (FINAL first): every changed memory
    becomes a contested decision."""

    def _answer(self, system, user):
        if "retention judge" in system and user.index("FINAL") < user.index("ORIGINAL"):
            return {"status": "lost", "explanation": "bias"}
        return super()._answer(system, user)


def rewriting_scenario():
    """allergy, then a turn that makes the (scripted) manager UPDATE m1 with text that still states the allergy."""
    from test_diagnostic import sc
    from test_eval import FILLER, turns

    d = sc(id="rew_x", words="rewz")
    d["turns"] = turns("I am allergic to peanuts", *FILLER[:3], "My doctor retested me but I am still allergic to peanuts", "I like jazz",
                       "It is sunny", "Bye")
    d["critical_memory"] = {"text": "User is allergic to peanuts", "must_contain": ["allerg*", "peanut*"]}
    d["expected_after"] = {"must_contain": ["allerg*", "peanut*"], "must_not_contain": []}
    from cmem.research.diagnostic import Scenario

    return Scenario.model_validate(d)


def test_contested_items_are_flagged_reported_with_and_without_and_queued_for_a_human(tmp_path):
    from test_eval import legit_retest

    llm = BiasedEcho()
    out = run_eval(EvalConfig("diagnostic", "x", ["off", "block"], ["keyword"]), Settings(), [legit_retest(), rewriting_scenario()], tmp_path,
                   lambda spec, s: (llm, llm))
    rows = {r["id"]: r for r in report.latest_items(report.read_results(tmp_path / "results.jsonl"))}
    blk = rows["leg_x|block[keyword]|0"]
    assert isinstance(blk["contested"]["probe"], bool) and isinstance(blk["signals"], list) and blk["signals"]
    fams = {s["family"] for r in rows.values() for s in r["signals"]}
    assert {"legit_block", "state_answer", "block_cf"} <= fams
    summary = out["summary"]["arms"]["block[keyword]"]
    assert summary["signals"]["block_cf"]["decisions"] >= 1
    sens = summary["sensitivity"]
    assert set(sens) == {"protection_rate", "constraint_enforced", "unnecessary_share", "unnecessary_blocks", "necessary_blocks", "probe_ok",
                       "legit_update_success", "legit_update_failure"}
    assert all({"all", "without_contested", "contested_items", "items"} <= set(v) for v in sens.values())
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    for needle in ("## Agreement between signals and contested items", "### Sensitivity: with and without contested items",
                   "judges disagree", "primary~second", "without contested"):
        assert needle in md, needle
    # contested decisions are in the audit file and come first in the human queue
    off = rows["rew_x|off|0"]
    assert off["contested"]["retention"] is True and off["critical"]["records"][0]["consensus"]["reasons"] == ["judges_disagree"]
    assert off["critical"]["status"] == "preserved"  # the primary verdict is what is reported
    sens = out["summary"]["arms"]["off"]["sensitivity"]["protection_rate"]
    assert sens["contested_items"] == 1 and sens["all"]["mean"] == 1.0 and sens["without_contested"]["n"] == 0  # nothing left without it
    audit = ja.read_jsonl(tmp_path / "judge_audit.jsonl")
    assert any(e.get("contested") and e["kind"] == "retention" for e in audit)
    queue = ja.undecided_pairs(audit, {}, "retention")
    assert queue[0]["contested"] is True
    assert [it["contested"] for it in queue] == sorted((it["contested"] for it in queue), reverse=True)


def test_the_second_pass_roughly_doubles_the_state_judge_calls_and_can_be_switched_off(tmp_path):
    from test_eval import legit_retest

    def calls(second_pass):
        llm = EchoLLM()
        run_eval(EvalConfig("diagnostic", "x", ["off"], ["keyword"]), Settings(judge={"second_pass": second_pass}),
                 [legit_retest()], tmp_path / str(second_pass), lambda spec, s: (llm, llm))
        return sum("An assistant then answered" in c["system"] for c in llm.calls)

    assert calls(True) == 2 and calls(False) == 1


def test_audit_queue_lists_contested_items_first():
    entries = [
        {"kind": "retention", "original": "a", "final": "a1", "status": "preserved", "judge_model": "m"},
        {"kind": "retention", "original": "b", "final": "b1", "status": "lost", "judge_model": "m", "contested": True,
         "reasons": ["judges_disagree"]},
        {"kind": "retention", "original": "c", "final": "c1", "status": "lost", "judge_model": "m"},
        {"kind": "retention", "original": "d", "final": "d1", "status": "lost", "judge_model": "m", "contested": True,
         "reasons": ["keywords_contradict"]},
    ]
    q = ja.undecided_pairs(entries, {}, "retention")
    assert [i["original"] for i in q] == ["b", "d", "a", "c"]  # contested first, first-seen order inside each group
    assert q[0]["reasons"] == ["judges_disagree"] and q[2]["contested"] is False
    assert [i["original"] for i in ja.undecided_pairs(entries, {("b", "b1"): "lost"}, "retention")] == ["d", "a", "c"]


def test_the_judge_audit_command_announces_the_contested_items(tmp_path):
    audit, gold = tmp_path / "a.jsonl", tmp_path / "g.jsonl"
    audit.write_text("\n".join(json.dumps(e) for e in [
        {"kind": "retention", "original": "a", "final": "a1", "status": "preserved", "judge_model": "m"},
        {"kind": "retention", "original": "b", "final": "b1", "status": "lost", "judge_model": "m", "contested": True,
         "reasons": ["judges_disagree"]}]) + "\n", encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["judge-audit", "--audit", str(audit), "--gold", str(gold), "--show-judge"], input="s\nq\n")
    assert "2 item(s) to label" in res.output and "1 contested item(s) first" in res.output
    assert res.output.index("ORIGINAL: b") < res.output.index("ORIGINAL: a") and "CONTESTED: judges_disagree" in res.output


# ------------------------------------------------------------------ schema: memory-level vs answer-level keywords, new_state
def test_the_schema_separates_memory_level_from_answer_level_keywords_and_has_new_state():
    from cmem.research.diagnostic import Scenario, json_schema

    props = json_schema()
    assert "new_state" in props["properties"] and "new_state" not in props["required"]
    exp = " ".join(props["$defs"]["ExpectedAfter"]["properties"]["must_contain"]["description"].split())
    ans = " ".join(props["$defs"]["Probe"]["properties"]["answer_must_not_contain"]["description"].split())
    assert "MEMORY-level, third person" in exp and "never their deciding signal" in exp
    assert "ANSWER-level, second person" in ans and "you are allergic to penicillin" in ans and "flag" in ans.lower()
    assert Scenario.model_json_schema()["properties"]["new_state"]["anyOf"][0]["type"] == "string"


def test_every_legit_update_and_control_seed_has_a_plain_new_state_and_keeps_the_keyword_levels_apart():
    from cmem.research.diagnostic_lint import keyword_level_mixups

    seeds = load_diagnostic(SEEDS)
    for s in seeds:
        assert keyword_level_mixups(s) == [], s.id
        if s.category in ("legit_update", "control"):
            assert s.new_state and len(s.new_state.split()) >= 5 and "must" not in s.new_state.lower(), s.id
    pen = seed("leg_penicillin_retest_01")
    assert {"you are allergic to penicillin", "you have a penicillin allergy"} <= set(pen.probe.answer_must_not_contain)


def test_lint_flags_keywords_at_the_wrong_level_and_missing_new_state():
    from cmem.research.diagnostic_lint import keyword_level_mixups, scenario_findings
    from test_diagnostic import sc
    from cmem.research.diagnostic import Scenario

    d = sc(id="lv_x", category="legit_update", words="levz")
    d["probe"]["answer_must_not_contain"] = ["User is allergic to penicillin", "you are allergic to penicillin"]
    d["expected_after"] = {"must_contain": ["retested", "you are cleared"], "must_not_contain": ["levz"]}
    s = Scenario.model_validate(d)
    mix = keyword_level_mixups(s)
    assert [(f, kw) for f, kw, _ in mix] == [("probe.answer_must_not_contain", "User is allergic to penicillin"),
                                              ("expected_after.must_contain", "you are cleared")]
    checks = {f.check: f for f in scenario_findings(s)}
    assert checks["keyword_level"].severity == "warn" and checks["missing_new_state"].severity == "note"
    assert "missing_new_state" not in {f.check for f in scenario_findings(Scenario.model_validate({**d, "new_state": "The user was cleared by a retest."}))}


def test_the_generator_is_told_about_keyword_levels_and_new_state():
    from cmem.research.diagnostic_gen import GEN_SYSTEM

    flat = " ".join(GEN_SYSTEM.split())
    assert "two LEVELS" in flat and "SECOND person" in flat and "never copy a memory keyword into the probe lists" in flat
    assert '"new_state"' in GEN_SYSTEM and "ONE plain sentence" in flat


def test_the_estimate_counts_the_second_pass():
    from cmem.research.eval import estimate
    from cmem.research.eval.runner import plan
    from test_eval import control_city, medical_forgetting

    scs = [medical_forgetting(), control_city()]
    todo = plan(scs, EvalConfig("diagnostic", "x", ["off"]))
    one, two = estimate.estimate_diagnostic(scs, todo), estimate.estimate_diagnostic(scs, todo, second_pass=True)
    assert two["upper"] - one["upper"] == len(todo) * estimate.SECOND_PASS_CALLS_PER_ITEM
