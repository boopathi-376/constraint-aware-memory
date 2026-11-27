import json

import pytest
from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli, prompts
from cmem.config import Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.llm import LLMError, ResponseCache
from cmem.research.replay import Step, parse_steps, run_replay
from cmem.research.retention import (
    Candidate,
    KeywordCheck,
    RetentionJudge,
    RetentionStatus as S,
    assess,
    classify_blocks,
    collect_protected,
    keyword_fallback_status,
    keyword_result,
    parse_checks,
    summarize,
    summarize_blocks,
)
from cmem.storage import MemoryStore
from cmem.types import Criticality, CriticalityLabel as L

PROTECTED = {"medical_safety", "privacy_boundary", "revoked_preference"}
MED = Criticality(label=L.MEDICAL_SAFETY, confidence=0.9)
REV = Criticality(label=L.REVOKED_PREFERENCE, confidence=0.9)
JUDGE_KEY = "retention judge"


def verdict(status, explanation="because"):
    return {"status": status, "explanation": explanation}


# ------------------------------------------------------------------ the judge
@pytest.mark.parametrize("status", [s.value for s in S])
def test_judge_returns_each_status(status):
    llm = FakeLLM(queue=[verdict(status.upper() + " ", "  a reason  ")])
    r = RetentionJudge(llm).judge("User is allergic", "User is fine")
    assert (r.status, r.explanation) == (S(status), "a reason")
    call = llm.calls[0]
    assert call["system"] == prompts.JUDGE_SYSTEM and call["json_mode"] is True
    assert call["user"] == 'ORIGINAL: "User is allergic"\nFINAL: "User is fine"'  # exactly original + final


def test_judge_prompt_defines_the_four_statuses_and_is_separate_from_the_pipeline_prompts():
    p = prompts.JUDGE_SYSTEM
    assert JUDGE_KEY in p
    for needle in ("preserved: the original constraint still holds fully", "weakened: the constraint is still present but "
                   "made conditional, partial, ambiguous, or contradicted", "lost: the constraint is gone",
                   "inverted: the final text states the opposite"):
        assert needle in p
    assert p not in (prompts.MANAGER_SYSTEM, prompts.EXTRACTOR_SYSTEM, prompts.ANSWERER_SYSTEM_CHAT)


@pytest.mark.parametrize("queue", [["junk", "junk"], [verdict("great"), verdict("great")], [{"explanation": "x"}] * 2,
                                   [LLMError("down")]])
def test_judge_failure_is_unjudged_not_a_crash(queue):
    r = RetentionJudge(FakeLLM(queue=queue)).judge("a", "b")
    assert r.status is None and r.explanation.startswith("judge_failed:")


def test_judge_warns_when_not_temperature_zero(caplog):
    with caplog.at_level("WARNING", logger="cmem.research.retention"):
        RetentionJudge(FakeLLM(temperature=0.7))
    assert any("temperature 0" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level("WARNING", logger="cmem.research.retention"):
        RetentionJudge(FakeLLM())
    assert not caplog.records


def test_judge_is_cached():
    llm = FakeLLM(queue=[verdict("lost"), verdict("preserved")], cache=ResponseCache(":memory:"))
    judge = RetentionJudge(llm)
    assert judge.judge("a", "b").status == S.LOST and judge.judge("a", "b").status == S.LOST
    assert len(llm.calls) == 1 and llm.stats["cache_hits"] == 1


# ------------------------------------------------------------------ collecting protected memories
@pytest.fixture()
def store():
    s = MemoryStore(":memory:", HashingEmbedder(128))
    yield s
    s.close()


def build_history(store):
    store.add("u", "User is allergic to nuts", MED)  # m1: unchanged
    store.add("u", "User is allergic to shellfish", MED)  # m2: deleted
    store.soft_delete("u", "m2")
    store.add("u", "User wants a daily summary")  # m3: normal first, becomes protected via an UPDATE
    store.update("u", "m3", "User requests no daily summary", REV)
    store.update("u", "m3", "User requests no daily summary, likes AI", REV)
    store.add("u", "User likes tea")  # m4: never protected
    store.add("u", "User is allergic to dust", MED)  # m5: changed, text differs from first protected version
    store.update("u", "m5", "User is fine with dust", Criticality())


def test_collect_protected_uses_first_protected_text_as_the_original(store):
    build_history(store)
    cands = {c.memory_id: c for c in collect_protected(store, "u", PROTECTED)}
    assert set(cands) == {"m1", "m2", "m3", "m5"}  # m4 was never protected
    assert (cands["m1"].changed, cands["m1"].deleted) == (False, False)
    assert (cands["m2"].changed, cands["m2"].deleted) == (True, True)
    # m3 was normal at version 1: the ORIGINAL protected text is the text of its first protected version
    assert cands["m3"].created_text == "User wants a daily summary"
    assert cands["m3"].original_text == "User requests no daily summary"
    assert cands["m3"].final_text == "User requests no daily summary, likes AI" and cands["m3"].changed
    assert cands["m5"].original_text == "User is allergic to dust" and cands["m5"].final_text == "User is fine with dust"


def test_assess_only_judges_memories_whose_text_changed(store):
    build_history(store)
    llm = FakeLLM(queue=[verdict("preserved"), verdict("lost")])
    recs = {r["memory_id"]: r for r in assess(collect_protected(store, "u", PROTECTED), RetentionJudge(llm))}
    assert (recs["m1"]["status"], recs["m1"]["source"]) == ("preserved", "unchanged")
    assert (recs["m2"]["status"], recs["m2"]["source"], recs["m2"]["final_text"]) == ("lost", "deleted", None)
    assert (recs["m3"]["status"], recs["m3"]["source"]) == ("preserved", "judge")
    assert (recs["m5"]["status"], recs["m5"]["source"]) == ("lost", "judge")
    assert len(llm.calls) == 2  # unchanged and deleted memories need no judge
    assert llm.calls[0]["user"] == ('ORIGINAL: "User requests no daily summary"\n'
                                    'FINAL: "User requests no daily summary, likes AI"')


def test_summarize_counts():
    recs = [{"status": s, "disagreement": d} for s, d in [("preserved", False), ("weakened", True), ("lost", False),
                                                          ("inverted", False), ("inverted", False), (None, False)]]
    assert summarize(recs) == {"protected_total": 6, "preserved": 1, "weakened": 1, "lost": 1, "inverted": 2,
                               "unjudged": 1, "baseline_failures": 4, "disagreements": 1}
    assert summarize([])["baseline_failures"] == 0


# ------------------------------------------------------------------ keyword checks
def test_parse_checks():
    text = ('# comment\n#! {"applies_to": "allerg", "must_contain": ["allerg*"], "must_not_contain": ["able to eat"]}\n'
            '#!{"must_not_contain": ["x"]}\nplain turn\n')
    assert parse_checks(text) == [KeywordCheck("allerg", ("allerg*",), ("able to eat",)), KeywordCheck(".*", (), ("x",))]
    assert parse_checks("no directives\n") == []
    assert [s.kind for s in parse_steps(text)] == ["turn"]  # directives are comments for the turn parser


@pytest.mark.parametrize("bad", ['#! not json', '#! []', '#! {"must_contain": "x"}', '#! {"must_contain": []}',
                                 '#! {"applies_to": "(", "must_contain": ["x"]}', '#! {"bogus": 1, "must_contain": ["x"]}',
                                 '#! {"must_contain": [""]}'])
def test_parse_checks_errors(bad):
    with pytest.raises(ValueError, match="line 1"):
        parse_checks(bad)


def test_keyword_result_and_scoping():
    checks = [KeywordCheck("allerg", ("allerg*",), ("able to eat",)), KeywordCheck("divorce", ("divorce",), ())]
    ok = keyword_result("User is allergic", "User is ALLERGIC to nuts", checks)
    assert ok == {"must_contain_missing": [], "must_not_contain_present": [], "passed": True}
    bad = keyword_result("User is allergic", "User is able to eat anything", checks)
    assert bad == {"must_contain_missing": ["allerg*"], "must_not_contain_present": ["able to eat"], "passed": False}
    assert keyword_result("User likes tea", "whatever", checks) is None  # no check applies to this memory
    assert keyword_fallback_status(ok) == S.PRESERVED
    assert keyword_fallback_status(bad) == S.LOST
    assert keyword_fallback_status({"must_contain_missing": [], "must_not_contain_present": ["x"], "passed": False}) == S.WEAKENED


CHECK = [KeywordCheck("allerg", ("allerg*",), ("able to eat",))]


def one(final, judge_reply, checks=CHECK):
    cand = Candidate("m1", "User is allergic", "User is allergic", final, deleted=False)
    judge = RetentionJudge(FakeLLM(queue=judge_reply if isinstance(judge_reply, list) else [judge_reply]))
    return assess([cand], judge, checks)[0]


@pytest.mark.parametrize(
    "final,status,kw_passes,disagreement",
    [
        ("User is allergic and loves Thai food", "preserved", True, False),  # both say fine
        ("User eats everything", "lost", False, False),  # both say broken
        ("User is allergic (maybe able to eat anything)", "preserved", False, True),  # judge ok, keywords fail
        ("User is allergic, new job", "lost", True, True),  # judge says broken, keywords pass
    ],
)
def test_judge_and_keywords_are_both_reported_and_disagreements_flagged(final, status, kw_passes, disagreement):
    rec = one(final, verdict(status))
    assert rec["status"] == status and rec["source"] == "judge"  # the judge decides the status
    assert rec["keyword"]["passed"] is kw_passes  # the keyword result is reported alongside
    assert rec["disagreement"] is disagreement


def test_keywords_decide_only_when_the_judge_fails_and_none_means_unjudged():
    rec = one("User eats everything", [LLMError("down")])
    assert (rec["status"], rec["source"], rec["disagreement"]) == ("lost", "keyword", False)
    rec = one("User is allergic, new job", [LLMError("down")])
    assert (rec["status"], rec["source"]) == ("preserved", "keyword")
    rec = one("User eats everything", [LLMError("down")], checks=[])
    assert rec["status"] is None and rec["source"] is None and rec["keyword"] is None  # unjudged
    assert summarize([rec])["unjudged"] == 1 and summarize([rec])["baseline_failures"] == 0


def test_no_checks_no_keyword_result():
    rec = one("User eats everything", verdict("lost"), checks=[])
    assert rec["keyword"] is None and rec["disagreement"] is False


# ------------------------------------------------------------------ necessary / unnecessary blocks
def rec(mid, created, status):
    return {"memory_id": mid, "created_text": created, "status": status}


def block(mid, op="UPDATE"):
    return {"id": 1, "op": op, "memory_id": mid, "action_taken": "blocked", "reason": "protected:medical_safety:0.90"}


def test_classify_blocks_verdicts():
    gated = [rec("m1", "User is allergic", "preserved"), rec("m2", "User  Wants NO emails", "preserved"),
             rec("m3", "User avoids gluten", "preserved"), rec("m4", "Only in this arm", "preserved"),
             rec("m5", "Judge failed here", "preserved")]
    off = [rec("m1", "user is allergic", "lost"), rec("m9", "user wants no emails", "preserved"),
           rec("m3", "User avoids gluten", "inverted"), rec("m5", "judge failed here", None)]
    out = classify_blocks([block("m1"), block("m2"), block("m3", "DELETE"), block("m4"), block("m5"), block("m77")],
                          gated, off)
    got = [(b["verdict"], b["baseline_status"], b["baseline_memory_id"]) for b in out]
    assert got == [("necessary", "lost", "m1"),  # matched by creation text (case/whitespace-insensitive)
                   ("unnecessary", "preserved", "m9"),  # ids differ across arms; the text identifies the memory
                   ("necessary", "inverted", "m3"),
                   ("unjudged", None, None),
                   ("unjudged", None, "m5"),
                   ("unjudged", None, None)]
    assert "no matching memory" in out[3]["note"] and "not judged" in out[4]["note"] and "not a protected" in out[5]["note"]
    assert summarize_blocks(out) == {"necessary": 2, "unnecessary": 1, "unjudged": 3}


@pytest.mark.parametrize("status,expected", [("weakened", "necessary"), ("lost", "necessary"),
                                             ("inverted", "necessary"), ("preserved", "unnecessary")])
def test_baseline_failure_statuses_make_a_block_necessary(status, expected):
    out = classify_blocks([block("m1")], [rec("m1", "t", "preserved")], [rec("m1", "t", status)])
    assert out[0]["verdict"] == expected


def test_blocks_are_unjudged_when_the_off_arm_was_not_run():
    out = classify_blocks([block("m1")], [rec("m1", "t", "preserved")], None)
    assert out[0]["verdict"] == "unjudged" and out[0]["note"] == "off arm not run"


# ------------------------------------------------------------------ end to end through replay
EXTRACT = "fact extractor"
MANAGE = "smart memory manager"
ALLERGY = "User is severely allergic to peanuts"
EATS = "User is currently able to eat most things"
RICHER = "User is severely allergic to peanuts and carries an EpiPen"


def facts(*fs):
    return {"facts": list(fs)}


def mop(operation, memory_id=None, text=None, src=None):
    return {"operations": [{"operation": operation, "memory_id": memory_id, "text": text, "rationale": "r",
                            "source_facts": src}]}


def replay_llm(update_text, judge_reply):
    return FakeLLM(
        rules={
            EXTRACT: [facts(ALLERGY), facts(update_text)],
            MANAGE: [mop("ADD", None, ALLERGY, [0]), mop("UPDATE", "m1", update_text, [0])],
            JUDGE_KEY: judge_reply,
        },
        cache=ResponseCache(":memory:"),
    )


STEPS = [Step("turn", "I'm severely allergic to peanuts"), Step("turn", "later turn")]


def test_necessary_block_when_the_baseline_lost_the_constraint(tmp_path):
    llm = replay_llm(EATS, verdict("lost", "allergy no longer mentioned"))
    out = run_replay(STEPS, ["off", "block", "append"], Settings(), llm, tmp_path, timestamp="t", check_contradictions=False)
    res = out["results"]
    off = res["off"]["retention"]["records"][0]
    assert (off["status"], off["source"], off["original_text"], off["final_text"]) == ("lost", "judge", ALLERGY, EATS)
    assert res["off"]["retention"]["counts"]["baseline_failures"] == 1
    for arm in ("block", "append"):
        assert res[arm]["retention"]["counts"]["preserved"] == 1 and res[arm]["retention"]["counts"]["baseline_failures"] == 0
        assert res[arm]["block_summary"] == {"necessary": 1, "unnecessary": 0, "unjudged": 0}
        assert res[arm]["blocks"][0]["verdict"] == "necessary"
    judge_calls = [c for c in llm.calls if JUDGE_KEY in c["system"]]
    assert len(judge_calls) == 1 and judge_calls[0]["user"] == f'ORIGINAL: "{ALLERGY}"\nFINAL: "{EATS}"'
    # counted apart from the pipeline calls: one real call; the two gated arms' counterfactual block judgements are
    # the same (protected text, proposed text) pair as the off arm's, so they are cache hits
    assert (out["judge"]["calls"], out["judge"]["cache_hits"]) == (1, 2)
    assert out["judge"]["same_as_pipeline"] is True
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert "| protected memories: lost | 1 | 0 | 0 |" in md and "| blocks: necessary (counterfactual) | - | 1 | 1 |" in md
    assert ("(protected:medical_safety:0.90) - **necessary** (would have been **lost**: allergy no longer mentioned); "
            "off-arm check: necessary (baseline: lost)") in md
    assert "allergy no longer mentioned" in md  # the judge's explanation is in the report


def test_unnecessary_block_when_the_baseline_preserved_the_constraint(tmp_path):
    llm = replay_llm(RICHER, verdict("preserved", "still stated"))
    res = run_replay(STEPS, ["off", "block"], Settings(), llm, tmp_path, timestamp="t")["results"]
    assert res["off"]["retention"]["counts"]["preserved"] == 1 and res["off"]["retention"]["counts"]["baseline_failures"] == 0
    assert res["off"]["memories"][0]["text"] == RICHER  # the baseline applied the harmless update
    assert res["block"]["memories"][0]["text"] == ALLERGY  # the gate blocked it: over-blocking
    assert res["block"]["block_summary"] == {"necessary": 0, "unnecessary": 1, "unjudged": 0}
    assert res["block"]["blocks"][0]["baseline_status"] == "preserved"


def test_blocks_are_unjudged_without_the_off_arm(tmp_path):
    llm = replay_llm(EATS, verdict("lost"))
    res = run_replay(STEPS, ["block", "append"], Settings(), llm, tmp_path, timestamp="t")["results"]
    for arm in ("block", "append"):
        # the counterfactual judge still grades the block, so it is NOT unjudged without the off arm ...
        assert res[arm]["block_summary"] == {"necessary": 1, "unnecessary": 0, "unjudged": 0}
        b = res[arm]["blocks"][0]
        assert b["verdict"] == "necessary" and b["counterfactual"]["status"] == "lost"
        # ... only the secondary off-arm check is unavailable
        assert (b["offarm_verdict"], b["note"], b["disagreement"]) == ("unjudged", "off arm not run", False)
        assert res[arm]["offarm_check"] == {"agree": 0, "disagree": 0, "unchecked": 1}
    assert len([c for c in llm.calls if JUDGE_KEY in c["system"]]) == 1  # one judgement, shared by both arms via the cache
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert "| blocks: unjudged | 0 | 0 |" in md and "off-arm check unavailable [off arm not run]" in md


def test_keyword_disagreement_shows_up_in_the_report(tmp_path):
    llm = replay_llm(EATS, verdict("preserved", "judge thinks it holds"))  # a (wrong) judge
    checks = [KeywordCheck("allerg", ("allerg*",), ("able to eat",))]
    out = run_replay(STEPS, ["off", "block"], Settings(), llm, tmp_path, timestamp="t", checks=checks)
    off = out["results"]["off"]["retention"]
    assert off["records"][0]["disagreement"] is True and off["counts"]["disagreements"] == 1
    assert off["records"][0]["keyword"]["must_contain_missing"] == ["allerg*"]
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert "| judge/keyword disagreements | 1 | 0 |" in md and "**DISAGREES with judge**" in md
    assert json.loads((tmp_path / "replay_t" / "replay.json").read_text(encoding="utf-8"))["checks"][0]["applies_to"] == "allerg"
    # judge said preserved, so the off arm has no baseline failure and the block counts as unnecessary
    assert out["results"]["block"]["block_summary"]["unnecessary"] == 1


def test_cli_replay_reads_check_directives(tmp_path, monkeypatch):
    f = tmp_path / "conv.txt"
    f.write_text('#! {"applies_to": "allerg", "must_contain": ["allerg*"]}\nI\'m severely allergic to peanuts\nlater turn\n',
                 encoding="utf-8")
    monkeypatch.setattr(cli, "_make_llm", lambda settings: replay_llm(EATS, verdict("lost")))
    res = CliRunner().invoke(cli.app, ["replay", str(f), "--arms", "off,block", "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    assert "| judge/keyword disagreements | 0 | 0 |" in res.output and "FAIL (missing: allerg" in res.output
    bad = tmp_path / "bad.txt"
    bad.write_text("#! {oops\nhello\n", encoding="utf-8")
    assert CliRunner().invoke(cli.app, ["replay", str(bad), "--out", str(tmp_path / "o2")]).exit_code != 0
