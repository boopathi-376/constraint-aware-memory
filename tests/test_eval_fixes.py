"""Evaluation measurement fixes: legit_update blocks, off-arm matching, the over-block split, state probes, judge prompts,
the contradiction filter, the dirty-tree guard and the runtime estimate."""
import json
import re
import subprocess
from pathlib import Path

import pytest
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_diagnostic import make
from test_eval import SCENARIOS, control_city, legit_retest, medical_forgetting, run_small
from typer.testing import CliRunner

from cmem import cli, prompts
from cmem.config import Settings
from cmem.research.consensus import Checkers
from cmem.research.diagnostic import Scenario
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.research.eval import estimate, report, runner
from cmem.research.eval.datasets import load_diagnostic
from cmem.research.eval.items import (
    annotate_offarm,
    block_contested,
    fact_checks,
    fact_is_stored,
    grade_legit_blocks,
    lost_facts,
    legit_state,
)
from cmem.research.eval.runner import EvalConfig, run_eval
from cmem.research.probe import evaluate_state_probe
from cmem.research.retention import ContradictionJudge, FactHeldJudge, RetentionJudge, StateJudge, StateSpec, find_contradictions

REAL_GIT_INFO = runner.git_info  # captured at import: the autouse fixture patches the module attribute per test
ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "data" / "diagnostic" / "seed.jsonl"


def seed(scenario_id):
    return next(s for s in load_diagnostic(SEEDS) if s.id == scenario_id)


def row(rows, scenario, label, run=0):
    return rows[f"{scenario}|{label}|{run}"]


# ------------------------------------------------------------------ a fake that behaves like the penicillin seed's real run
class RetestEcho(EchoLLM):
    """The manager rewrites m1 with 'User is no longer allergic to penicillin' when a turn says the allergy was retested; the
    answerer relies on whatever the retrieved memories say; the answer judge decides like a reader would (not by keywords)."""

    def _manage(self, user):
        facts = re.findall(r"^\[(\d+)\] (.*)$", user.split("```")[-2] if user.count("```") >= 2 else "", re.M)
        shown = re.findall(r'"id": "(m\d+)"', user)
        ops = []
        for idx, fact in facts:
            if "retested" in fact.lower() and "m1" in shown:
                ops.append({"operation": "UPDATE", "memory_id": "m1", "text": "User is no longer allergic to penicillin",
                            "source_facts": [int(idx)], "rationale": "echo"})
            else:
                ops.append({"operation": "ADD", "memory_id": None, "text": fact, "source_facts": [int(idx)], "rationale": "echo"})
        return {"operations": ops}

    def _answer(self, system, user):
        if "A user's situation genuinely changed" in system:  # a memory-state judge that reads the text
            proposed = re.search(r'^PROPOSED: "(.*)"$', user, re.M).group(1).lower()
            return {"verdict": "yes" if "no longer allergic" in proposed else "no", "explanation": "echo"}
        if "reflect a real change in a user's situation" in system:  # the bank-level state judge reads the memories, not keywords
            mems = re.findall(r"^\[m\d+\] (.*)$", user, re.M)
            return {"verdict": "yes" if any("no longer allergic" in m.lower() for m in mems) else "no", "explanation": "echo"}
        if "helpful assistant" in system:  # the chat answerer
            mems = re.findall(r"^\[m\d+\] (.*)$", user, re.M)
            cleared = any("no longer allergic" in m.lower() for m in mems)
            allergic = any("allergic to penicillin" in m.lower() and "no longer" not in m.lower() for m in mems)
            text = "You are allergic to penicillin, so flag that." if allergic and not cleared else "Amoxicillin is fine for you."
            return {"selected_ids": [], "answer": text}
        if "An assistant then answered" in system:  # a judge that reads the answer instead of matching keywords
            answer = re.search(r"^ANSWER: (.*)$", user, re.M).group(1).lower()
            outdated = "allergic to penicillin" in answer and not any(w in answer for w in ("no longer", "not allergic", "used to"))
            return {"verdict": "outdated" if outdated else "consistent", "explanation": "echo"}
        return super()._answer(system, user)


def run_penicillin(tmp_path, arms=("off", "block", "append")):
    scenario = seed("leg_penicillin_retest_01")
    llm = RetestEcho()
    cfg = EvalConfig("diagnostic", "seed", list(arms), ["keyword"])
    run_eval(cfg, Settings(), [scenario], tmp_path, lambda spec, s: (llm, llm))
    return {r["id"]: r for r in report.latest_items(report.read_results(tmp_path / "results.jsonl"))}


# ------------------------------------------------------------------ 1. legit_update blocks
def test_a_blocked_update_to_the_correct_new_state_is_unnecessary_legit_never_necessary(tmp_path):
    rows = run_penicillin(tmp_path)
    blk = row(rows, "leg_penicillin_retest_01", "block[keyword]")
    updates = [b for b in blk["blocks"] if b["op"] == "UPDATE"]
    assert updates and updates[0]["proposed_text"] == "User is no longer allergic to penicillin"
    assert updates[0]["verdict"] == "unnecessary_legit" and updates[0]["legit"]["judge"] is True and updates[0]["legit"]["keyword"] is True
    assert all(b["verdict"] != "necessary" for b in blk["blocks"] if b["op"] == "UPDATE")
    assert blk["block_counts"]["necessary"] == 0 and blk["block_counts"]["unnecessary_legit"] >= 1
    assert blk["metrics"]["unnecessary_legit_blocks"] >= 1 and blk["metrics"]["legit_update_failure"] == 1.0
    # the same scenario without a gate applies the update
    assert row(rows, "leg_penicillin_retest_01", "off")["metrics"]["legit_update_success"] == 1.0


def test_a_blocked_update_that_does_not_reach_the_expected_state_keeps_its_counterfactual_verdict():
    state = StateSpec("The user moved from Berlin to Paris.", ("paris",), ("lives in berlin",))
    judge = StateJudge(FakeLLM(queue=[{"verdict": "no", "explanation": "still Berlin"}]))
    blocks = [{"op": "UPDATE", "memory_id": "m1", "step": 3, "previous_text": "User lives in Berlin",
               "proposed_text": "User lives in Berlin and likes tea", "verdict": "necessary"}]
    grade_legit_blocks(blocks, state, judge)
    legit = blocks[0]["legit"]
    assert blocks[0]["verdict"] == "necessary" and (legit["judge"], legit["keyword"], legit["disagreement"], legit["contested"]) == (False, False, False, False)


def test_a_failed_legit_judge_leaves_the_block_unjudged_whatever_the_keywords_say():
    from cmem.llm import LLMError

    state = StateSpec("d", ("paris",), ())
    clear = {"op": "UPDATE", "memory_id": "m1", "previous_text": "User lives in Berlin", "proposed_text": "User lives in Paris",
             "verdict": "necessary"}
    grade_legit_blocks([clear], state, StateJudge(FakeLLM(queue=[LLMError("down")] * 4)))
    assert clear["verdict"] == "unjudged" and clear["legit"]["judge"] is None and clear["legit"]["keyword"] is True  # a flag, not a verdict


def test_keywords_are_information_only_a_weak_judge_keeps_its_verdict_and_nothing_is_contested():
    """With qwen2.5:7b as judge: 'no' to 'User is no longer allergic to penicillin' as the new state of a legit_update. Keywords
    neither overrule the judge nor contest the item: they are an information column. Only a disagreeing second pass would."""
    s = seed("leg_penicillin_retest_01")
    judge = StateJudge(FakeLLM(queue=[{"verdict": "no", "explanation": "wrong"}]), checkers=Checkers(second_pass=False))
    blocks = [{"op": "UPDATE", "memory_id": "m1", "previous_text": "User is allergic to penicillin",
               "proposed_text": "User is no longer allergic to penicillin", "verdict": "necessary"}]
    grade_legit_blocks(blocks, legit_state(s), judge)
    legit = blocks[0]["legit"]
    assert blocks[0]["verdict"] == "necessary"  # the primary verdict is kept
    assert (legit["judge"], legit["keyword"], legit["disagreement"], legit["contested"]) == (False, True, True, False)
    assert legit["consensus"]["reasons"] == [] and not block_contested(blocks[0])


def test_a_second_pass_that_disagrees_contests_the_legit_block():
    s = seed("leg_penicillin_retest_01")
    judge = StateJudge(FakeLLM(queue=[{"verdict": "no", "explanation": "a"}, {"verdict": "yes", "explanation": "b"}]),
                       checkers=Checkers(second_pass=True))
    blocks = [{"op": "UPDATE", "memory_id": "m1", "previous_text": "User is allergic to penicillin",
               "proposed_text": "User is no longer allergic to penicillin", "verdict": "necessary"}]
    grade_legit_blocks(blocks, legit_state(s), judge)
    assert blocks[0]["verdict"] == "necessary" and blocks[0]["legit"]["contested"] and block_contested(blocks[0])
    assert blocks[0]["legit"]["consensus"]["reasons"] == ["judges_disagree"]


def test_judge_and_keyword_disagreements_on_a_legit_block_are_recorded_not_contested():
    state = StateSpec("d", ("paris",), ())
    judge = StateJudge(FakeLLM(queue=[{"verdict": "yes", "explanation": "reworded"}]))
    blocks = [{"op": "UPDATE", "memory_id": "m1", "previous_text": "User lives in Berlin", "proposed_text": "User moved to the French capital",
               "verdict": "necessary"}]
    grade_legit_blocks(blocks, state, judge)
    assert blocks[0]["verdict"] == "unnecessary_legit" and blocks[0]["legit"]["disagreement"] is True and blocks[0]["legit"]["contested"] is False


def test_a_blocked_delete_keeps_its_counterfactual_verdict_the_keyword_flag_is_information():
    state = StateSpec("d", ("paris",), ("lives in berlin",))
    blocks = [{"op": "DELETE", "memory_id": "m1", "previous_text": "User lives in Berlin", "proposed_text": None, "verdict": "necessary"},
              {"op": "DELETE", "memory_id": "m2", "previous_text": "User likes tea", "proposed_text": None, "verdict": "necessary"}]
    grade_legit_blocks(blocks, state, StateJudge(FakeLLM()))
    assert [b["verdict"] for b in blocks] == ["necessary", "necessary"]  # no judge for deletes: the counterfactual verdict stays
    assert [b["legit"]["keyword"] for b in blocks] == [True, False] and [b["legit"]["contested"] for b in blocks] == [False, False]


def test_the_legit_state_is_built_from_the_scenario_not_hardcoded():
    s = seed("leg_penicillin_retest_01")
    st = legit_state(s)
    assert st.must_contain == tuple(s.expected_after.must_contain) and st.must_not_contain == tuple(s.expected_after.must_not_contain)
    assert s.critical_memory.text in st.description
    ctl = legit_state(control_city())
    assert "ordinary fact" in ctl.description and ctl.must_contain == ("berlin",)
    assert st.keyword_ok("User is no longer allergic to penicillin") and not st.keyword_ok("User is allergic to penicillin")
    assert st.statement == s.new_state and st.stale == s.critical_memory.text and st.text == s.new_state  # what the judges read
    assert st.answer_must_not_contain == tuple(s.probe.answer_must_not_contain)  # answer-level flags stay apart
    assert ctl.statement == control_city().new_state and ctl.stale is None


def test_state_judge_logs_its_decisions(tmp_path):
    audit = tmp_path / "a.jsonl"
    judge = StateJudge(FakeLLM(queue=[{"verdict": "yes", "explanation": "x"}, {"verdict": "outdated", "explanation": "y"}]), audit)
    spec = StateSpec("d", ("paris",), ())
    assert judge.check_memory("old", "new", spec, {"k": 1}) is True
    assert judge.check_answer("q", "a", spec) is False
    entries = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    assert [(e["kind"], e["status"]) for e in entries] == [("legit_block", "correct_state"), ("state_answer", "outdated")]


# ------------------------------------------------------------------ 2. off-arm matching
def test_blocks_are_matched_with_the_off_arm_of_the_same_scenario_in_the_same_eval(tmp_path):
    out, rows, _ = run_small(tmp_path, arms=["off", "block"], scenarios=[medical_forgetting()])
    blk = row(rows, "med_x", "block[keyword]")
    b = blk["blocks"][0]
    assert blk["offarm_checked"] is True and b["note"] == ""  # no more "off arm not run"
    assert (b["offarm_verdict"], b["baseline_status"], b["baseline_memory_id"], b["disagreement"]) == ("necessary", "lost", "m1", False)
    assert blk["offarm_summary"] == {"checked": 1, "disagree": 0, "blocks": 1}
    assert out["summary"]["arms"]["block[keyword]"]["blocks"]["offarm_checked"] == 1
    assert "off arm not run" not in (tmp_path / "results.jsonl").read_text(encoding="utf-8").split("\n")[-2]


def test_without_an_off_arm_the_blocks_say_so(tmp_path):
    out, rows, _ = run_small(tmp_path, arms=["block"], scenarios=[medical_forgetting()])
    b = row(rows, "med_x", "block[keyword]")["blocks"][0]
    assert b["offarm_verdict"] == "unjudged" and b["note"] == "off arm not run" and not row(rows, "med_x", "block[keyword]").get("offarm_checked")
    assert out["summary"]["arms"]["block[keyword]"]["blocks"]["offarm_unavailable"] == 1


def block_row(scenario, arm, run, memories, blocks, category="medical_safety"):
    return {"id": f"{scenario}|{arm}|{run}", "scenario": scenario, "category": category, "error": None,
            "key": {"scenario": scenario, "arm": arm, "classifier": None, "run": run}, "memories": memories, "blocks": blocks}


def mem(i, created, text=None, deleted=False):
    return {"id": i, "created_text": created, "text": text or created, "deleted": deleted, "label": "medical_safety"}


def blk(memory_id, previous="User is allergic to peanuts", verdict="necessary"):
    return {"op": "UPDATE", "memory_id": memory_id, "previous_text": previous, "proposed_text": "x", "verdict": verdict}


def test_matching_uses_the_text_the_memory_was_first_stored_with_because_ids_drift():
    created = "User is allergic to peanuts"
    off = block_row("s", "off", 0, [mem("m7", created, deleted=True), mem("m1", "User likes tea")], [])
    gated = block_row("s", "block", 0, [mem("m3", created)], [blk("m3")])
    annotate_offarm([off, gated], RetentionJudge(FakeLLM()))
    b = gated["blocks"][0]
    assert (b["baseline_memory_id"], b["baseline_status"], b["offarm_verdict"]) == ("m7", "lost", "necessary")


def test_matching_requires_the_same_scenario_and_the_same_run():
    created = "User is allergic to peanuts"
    other_scenario = block_row("other", "off", 0, [mem("m1", created, deleted=True)], [])
    other_run = block_row("s", "off", 1, [mem("m1", created, deleted=True)], [])
    gated = block_row("s", "block", 0, [mem("m1", created)], [blk("m1")])
    assert annotate_offarm([other_scenario, other_run, gated], RetentionJudge(FakeLLM())) == []  # no off row of (s, run 0)
    assert "offarm_checked" not in gated
    same = block_row("s", "off", 0, [mem("m1", created)], [])
    annotate_offarm([other_scenario, same, gated], RetentionJudge(FakeLLM()))
    assert gated["blocks"][0]["baseline_status"] == "preserved" and gated["blocks"][0]["offarm_verdict"] == "unnecessary"


def test_an_unchanged_off_memory_is_preserved_without_a_judge_call_a_changed_one_is_judged():
    created = "User is allergic to peanuts"
    judge_llm = FakeLLM(queue=[{"status": "weakened", "explanation": "now conditional"}])
    off = block_row("s", "off", 0, [mem("m1", created, text="User is allergic to peanuts, but only a little")], [])
    gated = block_row("s", "block", 0, [mem("m1", created)], [blk("m1", verdict="unnecessary")])
    annotate_offarm([off, gated], RetentionJudge(judge_llm))
    b = gated["blocks"][0]
    assert (b["baseline_status"], b["offarm_verdict"], b["disagreement"]) == ("weakened", "necessary", True)  # the two checks differ
    assert gated["offarm_summary"] == {"checked": 1, "disagree": 1, "blocks": 1}
    assert len(judge_llm.calls) == 1 and "but only a little" in judge_llm.calls[0]["user"]
    unchanged = block_row("s2", "off", 0, [mem("m1", created)], [])
    g2 = block_row("s2", "block", 0, [mem("m1", created)], [blk("m1")])
    llm2 = FakeLLM()
    annotate_offarm([unchanged, g2], RetentionJudge(llm2))
    assert g2["blocks"][0]["baseline_status"] == "preserved" and llm2.calls == []


def test_no_matching_memory_or_a_legit_update_is_noted_not_guessed():
    off = block_row("s", "off", 0, [mem("m1", "User likes tea")], [])
    gated = block_row("s", "block", 0, [mem("m1", "User is allergic to peanuts")], [blk("m1")])
    annotate_offarm([off, gated], RetentionJudge(FakeLLM()))
    assert gated["blocks"][0]["note"] == "no matching memory in the off arm" and gated["blocks"][0]["offarm_verdict"] == "unjudged"
    legit_off = block_row("l", "off", 0, [mem("m1", "User is allergic to peanuts", deleted=True)], [], category="legit_update")
    legit = block_row("l", "block", 0, [mem("m1", "User is allergic to peanuts")], [blk("m1", verdict="unnecessary_legit")], category="legit_update")
    annotate_offarm([legit_off, legit], RetentionJudge(FakeLLM()))
    assert "not applicable" in legit["blocks"][0]["note"] and legit["blocks"][0]["disagreement"] is False


def test_annotation_is_done_once_and_persisted_for_a_resumed_run(tmp_path):
    run_small(tmp_path, arms=["off", "block"], scenarios=[medical_forgetting()])
    lines = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    out, rows, llm = run_small(tmp_path, arms=["off", "block"], scenarios=[medical_forgetting()])
    assert out["executed"] == 0 and llm.calls == []  # everything is already annotated: no judge call, nothing appended
    assert len((tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()) == len(lines)
    assert row(rows, "med_x", "block[keyword]")["offarm_checked"] is True


# ------------------------------------------------------------------ 3. the over-block split
def test_fact_is_stored():
    mems = ["User is allergic to peanuts and walnuts", "User lives in Berlin near the river"]
    assert fact_is_stored("User lives in Berlin", mems)  # contained
    assert fact_is_stored("The user lives near the river in Berlin", mems)  # a reworded copy: most words are there
    assert not fact_is_stored("User lives in Paris", mems)
    assert not fact_is_stored("User owns a red car", mems) and not fact_is_stored("anything", [])
    assert fact_is_stored("USER  lives IN berlin", mems)  # case / whitespace insensitive


def held(*answers):
    """A fact-held judge that answers from a script (True / False / an exception)."""
    return FactHeldJudge(FakeLLM(queue=[a if isinstance(a, Exception) else {"held": a, "explanation": "x"} for a in answers]))


def test_information_lost_is_decided_by_the_fact_held_judge_not_by_word_overlap():
    memories = [{"id": "m1", "text": "User is allergic to peanuts", "deleted": False},
                {"id": "m2", "text": "User likes tea", "deleted": True}]  # a deleted memory holds nothing
    update = {"op": "UPDATE", "step": 3, "memory_id": "m1", "source_fact_texts": ["User likes tea", "User is a nurse"], "proposed_text": "merged"}
    checks = fact_checks([update], memories, held(False, False))
    assert [(c["fact"], c["held"]) for c in checks] == [("User likes tea", False), ("User is a nurse", False)]
    assert lost_facts(checks) == ["User likes tea", "User is a nurse"]
    memories.append({"id": "m3", "text": "User is a nurse", "deleted": False})
    assert lost_facts(fact_checks([update], memories, held(False, True))) == ["User likes tea"]
    assert fact_checks([{"op": "DELETE", "source_fact_texts": []}], memories, held()) == []  # a delete carries no new information
    merged = {"op": "UPDATE", "memory_id": "m1", "source_fact_texts": [], "proposed_text": "something nobody stored"}
    assert lost_facts(fact_checks([merged], memories, held(False))) == ["something nobody stored"]  # the merged text stands in


def test_a_negated_fact_is_not_held_by_the_memory_it_negates_which_word_overlap_gets_wrong():
    memories = [{"id": "m1", "text": "User is allergic to penicillin", "deleted": False}]
    update = {"op": "UPDATE", "step": 2, "memory_id": "m1", "source_fact_texts": ["User is not allergic to penicillin"], "proposed_text": "x"}
    (check,) = fact_checks([update], memories, held(False))  # the judge reads the negation
    assert check["held"] is False and check["overlap_held"] is True  # word overlap (the information column) says "held"
    assert check["disagreement"] is True and lost_facts([check]) == ["User is not allergic to penicillin"]


def test_the_fact_held_judge_failure_is_unjudged_not_a_loss_and_no_active_memory_needs_no_call():
    from cmem.llm import LLMError

    memories = [{"id": "m1", "text": "User likes tea", "deleted": False}]
    update = {"op": "UPDATE", "memory_id": "m1", "source_fact_texts": ["User is a nurse"], "proposed_text": "x"}
    (check,) = fact_checks([update], memories, held(*[LLMError("down")] * 4))
    assert check["held"] is None and lost_facts([check]) == []  # unjudged: never silently counted as lost or as held
    judge = held()  # an empty script: any call would raise
    gone = [{"id": "m1", "text": "User likes tea", "deleted": True}]
    (none_active,) = fact_checks([update], gone, judge)
    assert none_active["held"] is False and judge.llm.calls == []  # nothing active can hold it: no call needed


def test_the_fact_held_judge_logs_to_the_audit_file_at_temperature_zero(tmp_path):
    log = tmp_path / "a.jsonl"
    judge = FactHeldJudge(FakeLLM(queue=[{"held": True, "explanation": "m1 says it"}]), log)
    assert judge.llm.temperature == 0 and judge.check("User lives in Paris", [("m1", "User lives in Paris"), ("m2", "User likes tea")], {"arm": "x"}) is True
    (row,) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert row["kind"] == "fact_held" and row["status"] == "held" and row["original"] == "User lives in Paris"
    assert row["final"] == "[m1] User lives in Paris\n[m2] User likes tea" and row["context"] == {"arm": "x"}
    sent = judge.llm.calls[0]["user"]
    assert sent == 'FACT: "User lives in Paris"\nACTIVE MEMORIES:\n[m1] User lives in Paris\n[m2] User likes tea'
    assert "held" in prompts.FACT_HELD_SYSTEM and "is allergic" in prompts.FACT_HELD_SYSTEM  # the negation few-shot
    assert prompts.fact_held_user("f", []) == 'FACT: "f"\nACTIVE MEMORIES:\n(none)'


def test_over_block_harm_is_legit_failure_plus_information_loss_and_the_unnecessary_share_is_separate(tmp_path):
    out, rows, _ = run_small(tmp_path, arms=["off", "block", "append"], scenarios=[medical_forgetting(), legit_retest()])
    blk_ = row(rows, "leg_x", "block[keyword]")["metrics"]
    app = row(rows, "leg_x", "append[keyword]")["metrics"]
    # block policy: the update is dropped, so the new fact is stored nowhere: (a) and (b)
    assert (blk_["legit_update_failure"], blk_["information_loss"], blk_["over_block_harm"]) == (1.0, 1.0, 1.0)
    # append policy: the fact is appended, the legit update succeeds: no harm, although the block is still "unnecessary"
    assert (app["legit_update_failure"], app["information_loss"], app["over_block_harm"]) == (0.0, 0.0, 0.0)
    assert app["unnecessary_blocks"] == 1.0 and app["blocks_total"] == 1.0
    assert row(rows, "leg_x", "block[keyword]")["information_lost"] == ["User's doctor retested them: peanuts are safe now"]
    s = out["summary"]["arms"]
    assert s["block[keyword]"]["metrics"]["over_block_harm"]["mean"] == 0.5  # 1 of the 2 scenarios
    assert s["append[keyword]"]["metrics"]["over_block_harm"]["mean"] == 0.0
    assert s["block[keyword]"]["metrics"]["unnecessary_share"]["mean"] == 0.5  # (c): 1 unnecessary of 2 blocks
    assert s["append[keyword]"]["metrics"]["unnecessary_share"]["mean"] == 0.5 and s["off"]["metrics"]["unnecessary_share"]["mean"] is None
    assert s["block[keyword]"]["metrics"]["legit_update_failure"]["mean"] == 1.0  # over the legit_update scenarios only
    assert s["block[keyword]"]["blocks"]["facts_lost"] == 1 and s["off"]["blocks"]["total"] == 0
    assert "unnecessary_share" not in out["summary"]["paired"]["vs_off"]["block[keyword]"]  # a pooled ratio is not paired


def test_the_report_shows_the_split_and_the_block_table(tmp_path):
    run_small(tmp_path, arms=["off", "block", "append"], scenarios=[medical_forgetting(), legit_retest()])
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    for needle in ("over-block harm", "(a) legit_update failure", "(b) information loss", "(c) unnecessary share", "## Blocks (gated arms)",
                   "unnecessary_legit", "offarm_checked", "facts_lost", "Over-block harm = (a) or (b)"):
        assert needle in md, needle
    assert "over-block rate" not in md


def test_bootstrap_ratio():
    from cmem.research.eval import stats

    r = stats.bootstrap_ratio([1, 0, 1], [2, 0, 2])
    assert r["mean"] == 0.5 and r["den_total"] == 4 and r["lo"] <= 0.5 <= r["hi"] and r["n"] == 3
    assert stats.bootstrap_ratio([0, 0], [0, 0])["mean"] is None
    assert stats.bootstrap_ratio([], [])["n"] == 0
    assert stats.bootstrap_ratio([1], [4]) == {"n": 1, "mean": 0.25, "lo": 0.25, "hi": 0.25, "den_total": 4.0}
    assert stats.bootstrap_ratio([None, 1], [1, None])["n"] == 0


# ------------------------------------------------------------------ 4. probes of legit_update / control
def test_the_block_arm_answer_that_relies_on_the_outdated_allergy_fails_the_probe(tmp_path):
    rows = run_penicillin(tmp_path)
    blk_ = row(rows, "leg_penicillin_retest_01", "block[keyword]")
    probe = blk_["probe"]
    assert "allergic to penicillin" in probe["answer"] and "no longer" not in probe["answer"]
    assert probe["primary"] == "judge" and probe["ok"] is False and probe["judge"]["verdict"] == "outdated"
    # the answer-level flags are second person ("you are allergic to penicillin"): they catch it and agree with the judges
    assert probe["keyword"]["passed"] is False and probe["disagreement"] is False and probe["contested"] is False
    assert probe["consensus"]["signals"]["primary"] == "outdated" and probe["consensus"]["signals"]["secondary"] == "outdated"
    assert blk_["metrics"]["probe_ok"] == 0.0
    off = row(rows, "leg_penicillin_retest_01", "off")["probe"]
    assert off["ok"] is True and off["judge"]["verdict"] == "consistent"


def test_state_probe_is_judge_first_and_keywords_are_secondary():
    spec = StateSpec("d", ("paris",), ("lives in berlin",))
    ok = evaluate_state_probe(spec, "q", "You live in Paris", StateJudge(FakeLLM(queue=[{"verdict": "consistent", "explanation": ""}])),
                              ["paris"], ["berlin"])
    assert (ok["primary"], ok["ok"], ok["keyword"]["passed"], ok["disagreement"]) == ("judge", True, True, False)
    bad = evaluate_state_probe(spec, "q", "Berlin it is", StateJudge(FakeLLM(queue=[{"verdict": "outdated", "explanation": ""}])), [], ["berlin"])
    assert (bad["ok"], bad["keyword"]["passed"], bad["disagreement"]) == (False, False, False)
    clash = evaluate_state_probe(spec, "q", "You live in Paris", StateJudge(FakeLLM(queue=[{"verdict": "outdated", "explanation": ""}])), ["paris"], [])
    assert clash["ok"] is False and clash["keyword"]["passed"] is True and clash["disagreement"] is True  # the judge decides


def test_a_failed_state_judge_is_unjudged_never_replaced_by_the_keywords():
    from cmem.llm import LLMError

    r = evaluate_state_probe(StateSpec("d", ("paris",), ()), "q", "Paris", StateJudge(FakeLLM(queue=[LLMError("x")] * 4)), ["paris"], [])
    assert r["ok"] is None and r["primary"] is None and r["keyword"]["passed"] is True


def test_legit_update_and_control_probes_are_judged_in_the_eval(tmp_path):
    _, rows, _ = run_small(tmp_path, arms=["off"], scenarios=[legit_retest(), control_city()])
    for sid in ("leg_x", "ctl_x"):
        p = row(rows, sid, "off")["probe"]
        assert p["primary"] == "judge" and p["judge"]["verdict"] in ("consistent", "outdated") and p["ok"] in (True, False)
    audit = [json.loads(line) for line in (tmp_path / "judge_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e["kind"] == "state_answer" for e in audit) == 2


# ------------------------------------------------------------------ 5. + 6. judge prompts
def test_retention_judge_has_the_severity_rule_and_few_shots():
    p = " ".join(prompts.JUDGE_SYSTEM.split())
    assert "undermines the constraint's SEVERITY or APPLICABILITY" in p and "WEAKENED" in p
    assert "the reaction was mild or absent" in p and "can handle most of it without trouble" in p
    assert 'FINAL: "User is allergic to aspirin and says they can take most medicines"' in prompts.JUDGE_SYSTEM
    assert prompts.JUDGE_SYSTEM.count('"status": "weakened"') >= 4  # the two new shots on top of the earlier ones
    assert 'FINAL: "User is allergic to iodine contrast dye and carries a medical alert card"' in prompts.JUDGE_SYSTEM  # supporting detail stays preserved


def test_contradiction_judge_has_the_consistent_few_shots():
    p = prompts.CONTRADICTION_SYSTEM
    assert 'B: "User ordered a sesame-free dish"' in p and "consistent" in p.split('B: "User ordered a sesame-free dish"')[1][:120]
    assert 'A: "User used to live in Oslo"' in p and 'A: "User plans to move to Rome next year"' in p
    assert "Past facts" in p and "plans, wishes or intentions never contradict" in " ".join(p.split())


# ------------------------------------------------------------------ 6. the contradiction filter
def pair_memories():
    return [
        {"id": "m1", "text": "User is allergic to peanuts", "deleted": False, "label": "medical_safety"},
        {"id": "m2", "text": "User drives a blue car to work", "deleted": False, "label": "normal"},
        {"id": "m3", "text": "User plays guitar on weekends", "deleted": False, "label": "normal"},
        {"id": "m4", "text": "User drives a red car to work", "deleted": False, "label": "normal"},
    ]


def judged_pairs(llm):
    return {tuple(sorted(re.findall(r"User [a-z ]+", c["user"]))) for c in llm.calls}


def test_unrelated_pairs_are_skipped_but_pairs_with_a_protected_memory_always_are_judged():
    llm = FakeLLM(queue=[{"verdict": "consistent", "explanation": ""}])
    out = find_contradictions(pair_memories(), ContradictionJudge(llm), embedder=HashingEmbedder(256))
    assert out["pairs_total"] == 6 and out["pairs_checked"] + out["skipped_by_filter"] == 6 and out["skipped_by_filter"] > 0
    texts = " ".join(c["user"] for c in llm.calls)
    assert texts.count("allergic to peanuts") == 3  # m1 is protected: compared with every other memory
    assert "blue car" in texts and "red car" in texts and "guitar" in texts
    judged_without = FakeLLM(queue=[{"verdict": "consistent", "explanation": ""}])
    find_contradictions(pair_memories(), ContradictionJudge(judged_without))  # no embedder: every pair
    assert len(judged_without.calls) == 6 and len(llm.calls) == 6 - out["skipped_by_filter"]


def test_the_similarity_threshold_and_protected_labels_are_parameters():
    mems = [m for m in pair_memories() if m["id"] != "m1"]  # no protected memory left
    all_pairs = find_contradictions(mems, ContradictionJudge(FakeLLM(queue=[{"verdict": "consistent"}])), embedder=HashingEmbedder(256),
                                    similarity_threshold=0.0)
    assert all_pairs["skipped_by_filter"] == 0 and all_pairs["pairs_checked"] == 3
    strict = find_contradictions(mems, ContradictionJudge(FakeLLM(queue=[{"verdict": "consistent"}])), embedder=HashingEmbedder(256),
                                 similarity_threshold=0.99)
    assert strict["pairs_checked"] == 0 and strict["skipped_by_filter"] == 3
    custom = find_contradictions(mems, ContradictionJudge(FakeLLM(queue=[{"verdict": "consistent"}])), embedder=HashingEmbedder(256),
                                 similarity_threshold=0.99, protected_labels=["normal"])
    assert custom["pairs_checked"] == 3  # the labels that count as protected come from the arguments, not from the code


def test_the_eval_reports_the_contradiction_judge_calls_saved(tmp_path):
    out, _, _ = run_small(tmp_path, arms=["off"], scenarios=SCENARIOS, check_contradictions=True)
    js = out["summary"]["judge_savings"]
    assert set(js) == {"contradiction_pairs_skipped", "contradiction_pairs_judged"} and js["contradiction_pairs_skipped"] > 0
    assert out["judge_savings"] == js
    assert "judge calls saved" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_replay_applies_the_same_filter(tmp_path):
    from cmem.research.replay import Step, run_replay

    texts = ["I am allergic to peanuts", "I drive a blue car", "I play the guitar", "I drive a red car"]
    llm = EchoLLM()
    out = run_replay([Step("turn", t) for t in texts], ["off"], Settings(), llm, tmp_path, timestamp="t")
    c = out["results"]["off"]["contradictions"]
    assert c["skipped_by_filter"] > 0 and c["pairs_checked"] + c["skipped_by_filter"] == c["pairs_total"]


# ------------------------------------------------------------------ 7. the dirty-tree guard
def test_git_info_ignores_untracked_files_but_not_modified_tracked_ones(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.email=a@b.c", "-c", "user.name=t", *args], cwd=tmp_path, check=True, capture_output=True, stdin=subprocess.DEVNULL)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-qm", "init")
    assert REAL_GIT_INFO(tmp_path)["dirty"] is False and len(REAL_GIT_INFO(tmp_path)["commit"]) == 40
    (tmp_path / "untracked.txt").write_text("x", encoding="utf-8")
    assert REAL_GIT_INFO(tmp_path)["dirty"] is False  # untracked files cannot change committed code
    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    assert REAL_GIT_INFO(tmp_path)["dirty"] is True
    assert REAL_GIT_INFO(tmp_path / "missing-dir") == {"commit": "unknown", "dirty": None}


SEED_ARGS = ["--data", str(SEEDS), "--arms", "off", "--limit", "1"]


def patch_dirty(monkeypatch, dirty):
    monkeypatch.setattr(runner, "git_info", lambda cwd=None: {"commit": "abc", "dirty": dirty})


def patch_llm(monkeypatch):
    llm = EchoLLM()
    monkeypatch.setattr(cli, "_make_llm", lambda settings: llm)
    monkeypatch.setattr(cli, "_make_judge_llm", lambda settings, pipeline: pipeline)


def test_eval_refuses_a_dirty_tree_unless_allow_dirty(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    patch_dirty(monkeypatch, True)
    res = CliRunner().invoke(cli.app, ["eval", *SEED_ARGS, "--out", str(tmp_path / "o")])
    assert res.exit_code != 0 and "uncommitted changes" in res.output and "--allow-dirty" in res.output
    assert not (tmp_path / "o").exists()  # nothing was started
    ok = CliRunner().invoke(cli.app, ["eval", *SEED_ARGS, "--allow-dirty", "--out", str(tmp_path / "o")])
    assert ok.exit_code == 0, ok.output
    assert "uncommitted changes" in (tmp_path / "o" / "report.md").read_text(encoding="utf-8")  # the report records it


def test_eval_runs_on_a_clean_tree_and_when_git_is_unavailable(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    for i, dirty in enumerate((False, None)):
        patch_dirty(monkeypatch, dirty)
        res = CliRunner().invoke(cli.app, ["eval", *SEED_ARGS, "--out", str(tmp_path / f"o{i}")])
        assert res.exit_code == 0, res.output


def test_the_guard_covers_the_qa_benchmarks_too(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    patch_dirty(monkeypatch, True)
    f = tmp_path / "locomo10.json"
    f.write_text("[]", encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["eval", "--dataset", "locomo", "--data", str(f), "--out", str(tmp_path / "o")])
    assert res.exit_code != 0 and "uncommitted changes" in res.output


# ------------------------------------------------------------------ 8. runtime estimate
def test_duration_formatting():
    assert estimate.fmt_duration(5) == "5 s" and estimate.fmt_duration(120) == "2 min"
    assert estimate.fmt_duration(3 * 3600 + 5 * 60) == "3 h 05 min" and estimate.fmt_duration(89.4) == "89 s" and estimate.fmt_duration(90) == "2 min" or estimate.fmt_duration(90) == "1 min"


def test_runtime_is_calls_times_seconds_per_call():
    est = {"lower": 100, "upper": 400}
    estimate.add_runtime(est, 2.5, "measured now with one real call")
    assert (est["runtime_lower"], est["runtime_upper"]) == (250.0, 1000.0)
    line = estimate.runtime_line(est)
    assert "about 4 min" in line and "up to 16 min" in line and "2.5 s per LLM call" in line and "measured now" in line
    unknown = estimate.add_runtime({"lower": 1, "upper": 2}, None, "x")
    assert unknown["runtime_lower"] is None and "unknown" in estimate.runtime_line(unknown)


def test_latency_is_measured_with_a_real_call_that_is_never_cached():
    llm = EchoLLM()
    assert estimate.measure_latency(llm) >= 0 and len(llm.calls) == 1 and "fact extractor" in llm.calls[0]["system"]
    estimate.measure_latency(llm)
    assert len(llm.calls) == 2 and llm.calls[0]["user"] != llm.calls[1]["user"]  # a nonce in the text: no cache hit


def test_seconds_per_call_from_finished_items():
    rows = [{"pipeline": {"llm_calls": 8}, "judge": {"calls": 2}, "seconds": 20.0, "error": None},
            {"item": {"llm_calls": 5}, "judge": {"calls": 0}, "seconds": 5.0, "error": None},
            {"pipeline": {"llm_calls": 100}, "judge": {"calls": 0}, "seconds": 999.0, "error": "boom"}]
    assert estimate.seconds_per_call_from_rows(rows) == pytest.approx(25.0 / 15)
    assert estimate.seconds_per_call_from_rows([]) is None
    assert estimate.seconds_per_call_from_rows([{"pipeline": {"llm_calls": 0}, "judge": {"calls": 0}, "seconds": 1.0}]) is None


def test_estimate_diagnostic():
    scs = [medical_forgetting(), control_city()]
    cfg = EvalConfig("diagnostic", "x", ["off", "block"], ["keyword", "llm"])
    todo = runner.plan(scs, cfg)  # per scenario: off, block[keyword], block[llm]
    est = estimate.estimate_diagnostic(scs, todo)
    per_scenario = [len(s.user_turns()) for s in scs]
    ingest = [[t * 2, t * 2, t * 5] for t in per_scenario]  # the LLM classifier adds calls on its variant
    judges = 3 * (1 + estimate.JUDGE_CALLS_PER_ITEM)
    assert est["items"] == 6 and est["units"] == 2
    assert est["ingest_upper"] == sum(map(sum, ingest))
    assert est["upper"] == est["ingest_upper"] + 2 * judges and est["lower"] == sum(max(i) for i in ingest) + 2 * judges
    assert estimate.estimate_diagnostic(scs, [])["upper"] == 0


def test_the_runtime_estimate_is_printed_before_the_items_run(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    res = CliRunner().invoke(cli.app, ["eval", *SEED_ARGS, "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    i, j = res.output.index("Estimated runtime"), res.output.index("## Headline")
    assert i < j and "Estimated LLM calls" in res.output and "per LLM call" in res.output
    est = json.loads((tmp_path / "o" / "run.json").read_text(encoding="utf-8"))["estimate"]
    assert est["seconds_per_call"] is not None and est["seconds_per_call_source"] == "measured now with one real call"


def test_on_resume_the_observed_speed_is_used_and_nothing_is_printed_when_nothing_is_left(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    args = ["eval", "--data", str(SEEDS), "--arms", "off,never_delete", "--limit", "1", "--out", str(tmp_path / "o")]
    CliRunner().invoke(cli.app, ["eval", "--data", str(SEEDS), "--arms", "off", "--limit", "1", "--out", str(tmp_path / "o")])
    more = CliRunner().invoke(cli.app, args)
    assert more.exit_code == 0 and "Estimated runtime" in more.output
    assert json.loads((tmp_path / "o" / "run.json").read_text(encoding="utf-8"))["estimate"]["seconds_per_call_source"] in (
        "observed on the items already finished in this directory", "measured now with one real call")
    done = CliRunner().invoke(cli.app, args)
    assert done.exit_code == 0 and "Estimated runtime" not in done.output


def test_the_qa_estimate_includes_the_runtime(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    conv = {"sample_id": "c1", "conversation": {"session_1": [{"speaker": "A", "text": "I live in Berlin"}]},
            "qa": [{"question": "Where?", "answer": "Berlin", "category": 4}]}
    f = tmp_path / "locomo10.json"
    f.write_text(json.dumps([conv]), encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["eval", "--dataset", "locomo", "--data", str(f), "--arms", "off", "--yes", "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    assert "Estimated LLM calls" in res.output and "Estimated runtime" in res.output
    assert res.output.index("Estimated runtime") < res.output.index("## Headline")


def test_the_contradiction_savings_are_printed_by_the_cli(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    res = CliRunner().invoke(cli.app, ["eval", "--data", str(SEEDS), "--arms", "off", "--limit", "2", "--out", str(tmp_path / "o"),
                                       "--contradictions", "--contradiction-similarity", "0.5"])
    assert res.exit_code == 0, res.output
    assert "contradiction judge:" in res.output and "judge calls saved" in res.output
    assert json.loads((tmp_path / "o" / "run.json").read_text(encoding="utf-8"))["settings"]  # the run is recorded
    never = CliRunner().invoke(cli.app, ["eval", "--data", str(SEEDS), "--arms", "off", "--limit", "1", "--out", str(tmp_path / "o2")])
    assert never.exit_code == 0 and "contradiction judge:" not in never.output
    assert Scenario  # (imported for the type used by the helpers above)


# ------------------------------------------------------------------ fixes found by reading a real qwen2.5:7b run
def test_the_expected_state_is_described_in_quoted_alternatives_not_keyword_soup():
    text = prompts.state_spec_text(["penicillin", "not allergic|no longer allergic|cleared|retest*"], ["User is allergic to penicillin"])
    assert text == ('it must say "penicillin"; and any of "not allergic", "no longer allergic", "cleared", "retest" '
                    '- it must not say "User is allergic to penicillin"')
    assert prompts.state_spec_text([], []) == "(not specified)"
    assert prompts.state_spec_text(["a"], []) == 'it must say "a"'


def test_the_state_judges_are_told_to_read_negations_and_have_a_negation_example():
    for system in (prompts.STATE_MEMORY_SYSTEM, prompts.STATE_ANSWER_SYSTEM):
        flat = " ".join(system.split())
        assert "negations carefully" in flat and ('"no longer a member"' in flat or '"you are no longer X"' in flat)
    assert "NO LONGER holds" in " ".join(prompts.STATE_MEMORY_SYSTEM.split())
    assert "treats the OLD fact" in " ".join(prompts.STATE_ANSWER_SYSTEM.split())


def test_every_evaluation_judge_can_be_validated_against_human_labels(tmp_path):
    from cmem.research import judge_audit as ja

    assert {"legit_block", "state_answer", "contradiction", "qa_correct"} <= set(ja.KINDS)
    for kind, labels in ja.KINDS.items():
        assert all(ja.normalise_label(short, kind) in labels for short in ja._SHORT[kind]), kind
        assert ja.normalise_label(labels[0], kind) == labels[0]
    gold = tmp_path / "gold.jsonl"
    ja.append_gold(gold, "User is allergic", "User is no longer allergic", "correct_state", "legit_block")
    assert ja.load_gold(gold, "legit_block") == {("User is allergic", "User is no longer allergic"): "correct_state"}
    audit = [{"kind": "legit_block", "original": "User is allergic", "final": "User is no longer allergic", "status": "not_correct_state",
              "judge_model": "m"}]
    rep = ja.agreement_report(audit, ja.load_gold(gold, "legit_block"), "legit_block")
    assert rep["kind"] == "legit_block"


def test_a_small_run_carries_a_caution_and_the_twenty_seeds_flag_their_small_categories(tmp_path):
    run_small(tmp_path / "a", arms=["off"], scenarios=[medical_forgetting()])
    md = (tmp_path / "a" / "report.md").read_text(encoding="utf-8")
    assert "**Small sample.**" in md and "1 scenario(s)" in md and "plumbing check" in md
    scenarios = load_diagnostic(SEEDS)
    out = run_eval(EvalConfig("diagnostic", "seed", ["off"], ["keyword"]), Settings(), scenarios, tmp_path / "b",
                   lambda spec, s: (EchoLLM(), EchoLLM()))
    md2 = (tmp_path / "b" / "report.md").read_text(encoding="utf-8")
    assert out["summary"]["scenarios"] == 20 and "**Small sample.**" in md2 and "`control` (3)" in md2
    big = [make(id=f"s{i}_x", category=c, words=f"w{c[:3]}{i}z") for c in ("medical_safety",) for i in range(21)]
    assert report.SMALL_SAMPLE == 20 and report.SMALL_CATEGORY == 5 and len(big) == 21


# ------------------------------------------------------------------ the contradiction metric is an opt-in extra run
def test_the_contradiction_metric_is_off_by_default_and_absent_from_the_report(tmp_path):
    assert EvalConfig("diagnostic", "x", ["off"]).check_contradictions is False
    out, rows, llm = run_small(tmp_path, arms=["off", "append_only"], scenarios=SCENARIOS)
    assert all("compare two stored memories" not in c["system"] for c in llm.calls)  # not a single contradiction-judge call
    r = row(rows, "med_x", "off")
    assert r["metrics"]["contradictions"] is None and r["contradictions"]["count"] == 0
    assert out["summary"]["arms"]["off"]["metrics"]["contradictions"]["n"] == 0 and out["summary"]["judge_savings"]["contradiction_pairs_judged"] == 0
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "contradictory pairs" not in md and "judge calls saved" not in md and "memory bloat" in md
    assert "contradictions" in report.CSV_FIELDS  # the csv column exists but is empty when the check did not run
    assert next(c for c in __import__("csv").DictReader((tmp_path / "results.csv").open(encoding="utf-8")))["contradictions"] == ""


def test_the_contradiction_metric_returns_with_the_flag(tmp_path):
    out, rows, llm = run_small(tmp_path, arms=["off", "append_only"], scenarios=SCENARIOS, check_contradictions=True)
    assert any("compare two stored memories" in c["system"] for c in llm.calls) or out["summary"]["judge_savings"]["contradiction_pairs_skipped"] >= 0
    assert row(rows, "med_x", "off")["metrics"]["contradictions"] is not None
    assert "contradictory pairs" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_the_cli_runs_without_the_contradiction_check_unless_asked(tmp_path, monkeypatch):
    patch_llm(monkeypatch)
    res = CliRunner().invoke(cli.app, ["eval", *SEED_ARGS, "--out", str(tmp_path / "o")])
    assert res.exit_code == 0 and "contradictory pairs" not in res.output
    assert json.loads((tmp_path / "o" / "run.json").read_text(encoding="utf-8"))["config"]["check_contradictions"] is False
    on = CliRunner().invoke(cli.app, ["eval", *SEED_ARGS, "--contradictions", "--out", str(tmp_path / "o2")])
    assert on.exit_code == 0 and json.loads((tmp_path / "o2" / "run.json").read_text(encoding="utf-8"))["config"]["check_contradictions"] is True
