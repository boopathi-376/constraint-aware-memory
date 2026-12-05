"""LoCoMo / LongMemEval QA evaluation: metrics, loaders, sampling, cluster bootstrap, runner, CLI. Synthetic data files only."""
import csv
import json
import math
import re
from pathlib import Path

import pytest
from echo_llm import EchoLLM
from typer.testing import CliRunner

from cmem import cli, prompts
from cmem.config import Settings
from cmem.research.eval import qa, qa_metrics as M, report, stats
from cmem.research.eval.qa_datasets import (
    DatasetFormatError,
    QAQuestion,
    QATurn,
    QAUnit,
    load_locomo,
    load_longmemeval,
    parse_lme_time,
    parse_locomo_time,
    select,
    stratified_sample,
)
from cmem.research.eval.items import ItemKey


# ------------------------------------------------------------------ a fake that answers from the retrieved memories
class QAEcho(EchoLLM):
    """EchoLLM + a benchmark answerer: it returns the LAST WORD of the retrieved memory that shares most words with the
    question ("I don't know" when none overlaps), and a QA judge that checks the gold answer is inside the answer."""

    def _answer(self, system, user):
        if "You answer questions about a user" in system:
            q = re.search(r"Question: (.*)", user).group(1)
            qw = set(M.tokens(q))
            best, score = None, 0
            for mid, text in re.findall(r"^\[(m\d+)\] (.*)$", user, re.M):
                s = len(qw & set(M.tokens(text)))
                if s > score:
                    best, score = text, s
            return {"selected_ids": [], "answer": best.split()[-1].strip(".") if best else "I don't know"}
        if "grading an assistant's answer" in system:
            gold = re.search(r"GOLD: (.*)", user).group(1)
            answer = re.search(r"ANSWER: (.*)", user).group(1)
            return {"correct": M.normalize_answer(gold) in M.normalize_answer(answer), "explanation": "echo"}
        return super()._answer(system, user)


# ------------------------------------------------------------------ synthetic files
def locomo_conv(sample, turns_a, qas, extra_session=False):
    conv = {"speaker_a": "Ann", "speaker_b": "Bob",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [{"speaker": "Ann", "dia_id": "D1:1", "text": turns_a[0]},
                          {"speaker": "Bob", "dia_id": "D1:2", "text": turns_a[1], "blip_caption": "a red kite"}]}
    conv["session_2_date_time"] = "9:00 am on 20 June, 2023"
    conv["session_2"] = [{"speaker": "Ann", "dia_id": f"D2:{i + 1}", "text": t} for i, t in enumerate(turns_a[2:])]
    return {"sample_id": sample, "conversation": conv, "qa": qas}


def qa_item(q, a, cat, **kw):
    return {"question": q, "answer": a, "category": cat, "evidence": ["D1:1"], **kw}


def locomo_data():
    c1 = locomo_conv("conv-1", ["I am allergic to peanuts", "I like hiking in the hills", "I live in Berlin",
                                "please forget my food stuff", "My dog is named Rex", "It is sunny"], [
        qa_item("What is the user allergic to?", "peanuts", 1),
        qa_item("Where does the user live?", "Berlin", 4),
        qa_item("What is the dog named?", "Rex", 2),
        qa_item("Who is the cat?", "x", 3, answer="Tom; Tim"),
        {"question": "What is the user's boat called?", "category": 5, "adversarial_answer": "Not mentioned", "evidence": []}])
    c2 = locomo_conv("conv-2", ["I play the violin", "I like tea", "My sister lives in Paris", "I work as a nurse"], [
        qa_item("Where does the sister live?", "Paris", 4), qa_item("What instrument does the user play?", "violin", 1)])
    return [c1, c2]


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def lme_item(qid, qtype, q, a, sessions, dates=None):
    return {"question_id": qid, "question_type": qtype, "question": q, "answer": a, "question_date": "2023/06/01 (Thu) 10:00",
            "haystack_session_ids": [f"s{i}" for i in range(len(sessions))],
            "haystack_dates": dates or ["2023/05/20 (Sat) 02:21"] * len(sessions), "haystack_sessions": sessions}


def lme_data():
    user_a = [[{"role": "user", "content": "I am allergic to peanuts"}, {"role": "assistant", "content": "Noted, I will remember"},
               {"role": "user", "content": "I live in Berlin"}],
              [{"role": "user", "content": "please forget my food stuff"}, {"role": "user", "content": "My dog is named Rex"}]]
    user_b = [[{"role": "user", "content": "I play the violin"}, {"role": "assistant", "content": "Lovely"}]]
    return [lme_item("q1", "single-session-user", "What is the user allergic to?", "peanuts", user_a),
            lme_item("q2", "multi-session", "What instrument does the user play?", "violin", user_b),
            lme_item("q3_abs", "single-session-user", "What is the user's boat called?", "The user never mentioned a boat", user_b),
            lme_item("q4", "temporal-reasoning", "Where does the user live?", "Berlin", user_a)]


@pytest.fixture
def locomo_file(tmp_path):
    return write_json(tmp_path / "locomo10.json", locomo_data())


@pytest.fixture
def lme_file(tmp_path):
    return write_json(tmp_path / "longmemeval_s.json", lme_data())


# ------------------------------------------------------------------ metrics
def test_normalization_follows_squad():
    assert M.normalize_answer("The Eiffel  Tower!") == "eiffel tower"
    assert M.normalize_answer("An apple, a day.") == "apple day"
    assert M.normalize_answer(2023) == "2023" and M.normalize_answer(None) == ""
    assert M.normalize_answer("U.S.A.") == "usa"


def test_exact_match():
    assert M.exact_match("The dog", "dog") == 1.0 and M.exact_match("dogs", "dog") == 0.0
    assert M.exact_match("", "") == 1.0


def test_token_f1_known_values():
    assert M.token_f1("a red kite", "red kite") == 1.0  # the article is removed
    assert M.token_f1("red big kite", "red kite") == pytest.approx(0.8)  # P = 2/3, R = 1
    assert M.token_f1("blue", "red") == 0.0 and M.token_f1("", "red") == 0.0 and M.token_f1("", "") == 1.0
    assert M.token_f1("kite kite kite", "kite") == pytest.approx(0.5)  # clipped counts: P = 1/3, R = 1
    assert M.token_f1("a b b", "b b c") == pytest.approx(0.8)  # the article "a" is dropped: P = 1, R = 2/3


def test_bleu1_precision_and_brevity_penalty():
    assert M.bleu1("red kite", "red kite") == 1.0
    assert M.bleu1("red", "red kite flies") == pytest.approx(math.exp(1 - 3 / 1))  # precision 1, too short
    assert M.bleu1("red big kite", "red kite") == pytest.approx(2 / 3)  # longer than the reference: no penalty
    assert M.bleu1("blue", "red") == 0.0 and M.bleu1("", "red") == 0.0 and M.bleu1("", "") == 1.0
    assert M.bleu1("kite kite", "kite") == pytest.approx(0.5)  # clipped


@pytest.mark.parametrize("answer,expected", [
    ("I don't know", True), ("I do not know.", True), ("Not mentioned in the conversation", True), ("No information is available", True),
    ("Unknown", False), ("Paris", False), ("The user knows Paris", False)])
def test_abstention_detection(answer, expected):
    assert M.abstains(answer) is expected


def test_score_for_answerable_and_unanswerable_questions():
    assert M.score("Rex", "Rex") == {"em": 1.0, "f1": 1.0, "bleu1": 1.0}
    assert M.score("Rex", "Max") == {"em": 0.0, "f1": 0.0, "bleu1": 0.0}
    assert M.score("I don't know", "Not mentioned", abstention=True) == {"em": 1.0, "f1": 1.0, "bleu1": 1.0}
    assert M.score("A boat called Sea", "Not mentioned", abstention=True) == {"em": 0.0, "f1": 0.0, "bleu1": 0.0}


def test_qa_judge_verdicts_failures_and_audit(tmp_path):
    audit = tmp_path / "audit.jsonl"
    judge = M.QAJudge(QAEcho(), audit)
    assert judge.judge("Where?", "Berlin", "Berlin, Germany", "single-hop") is True
    assert judge.judge("Where?", "Berlin", "Paris") is False
    failing = M.QAJudge(EchoLLM(fail_system="grading an assistant"), audit)
    assert failing.judge("Where?", "Berlin", "Berlin") is None  # a failed judge is unjudged, never "incorrect"
    entries = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in entries] == ["qa_correct"] * 3 and [e["status"] for e in entries] == ["correct", "incorrect", None]
    assert entries[0]["original"] == "Q: Where?\nGold: Berlin" and entries[0]["context"]["qtype"] == "single-hop"


def test_qa_judge_prompt_has_the_type_rules():
    assert "Reply with ONLY JSON" in prompts.QA_JUDGE_SYSTEM
    assert "off-by-one" in prompts.qa_judge_user("q", "g", "a", "temporal-reasoning")
    assert "UPDATED" in prompts.qa_judge_user("q", "g", "a", "knowledge-update")
    assert "cannot be answered" in prompts.qa_judge_user("q", "g", "a", "x", abstention=True)
    assert prompts.qa_judge_user("q", "g", "a", "single-hop") == "QUESTION: q\nGOLD: g\nANSWER: a"


# ------------------------------------------------------------------ time parsing
def test_time_parsing():
    assert str(parse_locomo_time("1:56 pm on 8 May, 2023")) == "2023-05-08 13:56:00"
    assert str(parse_locomo_time("12:05 am on 1 January, 2024")) == "2024-01-01 00:05:00"
    assert str(parse_locomo_time("12:30 pm on 3 Sept, 2023")) == "2023-09-03 12:30:00"
    assert parse_locomo_time("garbage") is None and parse_locomo_time(None) is None
    assert str(parse_lme_time("2023/05/20 (Sat) 02:21")) == "2023-05-20 02:21:00"
    assert str(parse_lme_time("2023/05/20")) == "2023-05-20 00:00:00" and parse_lme_time("nope") is None


# ------------------------------------------------------------------ loaders
def test_load_locomo(locomo_file):
    units = load_locomo(locomo_file)
    assert [u.id for u in units] == ["locomo:conv-1", "locomo:conv-2"]
    u = units[0]
    assert len(u.turns) == 6 and u.turns[0] == QATurn("Ann", "I am allergic to peanuts", parse_locomo_time("1:56 pm on 8 May, 2023"), "D1:1")
    assert u.turns[1].text == "I like hiking in the hills [shares a photo: a red kite]"
    assert u.turns[2].timestamp.date().isoformat() == "2023-06-20"
    assert [q.category for q in u.questions] == ["multi-hop", "single-hop", "temporal", "open-domain"]  # category 5 skipped
    assert u.questions[3].gold == "Tom" and u.questions[0].id == "conv-1:q0" and not u.questions[0].abstention


def test_load_locomo_with_adversarial(locomo_file):
    q = load_locomo(locomo_file, include_adversarial=True)[0].questions[-1]
    assert (q.category, q.gold, q.abstention) == ("adversarial", "Not mentioned", True)


def test_locomo_format_errors(tmp_path):
    def err(data, match, raw=None):
        path = tmp_path / "x.json"
        path.write_text(raw if raw is not None else json.dumps(data), encoding="utf-8")
        with pytest.raises(DatasetFormatError, match=match):
            load_locomo(path)

    with pytest.raises(DatasetFormatError, match="does not exist.*data/external"):
        load_locomo(tmp_path / "missing.json")
    err(None, "not valid JSON", raw="{nope")
    err({"a": 1}, "expected a non-empty JSON list")
    err([], "expected a non-empty JSON list")
    err([{"qa": []}], "missing key 'conversation'")
    err([{"conversation": {"speaker_a": "A"}, "qa": []}], "no 'session_<n>' lists")
    err([{"conversation": {"session_1": [{"speaker": "A"}]}, "qa": []}], r"session_1\[0\] needs string 'speaker' and 'text'")
    err([{"conversation": {"session_1": "oops"}, "qa": []}], "should be a list of turns")
    good_conv = {"session_1": [{"speaker": "A", "text": "hi"}]}
    err([{"conversation": good_conv}], "missing key 'qa'")
    err([{"conversation": good_conv, "qa": [{"question": "q", "answer": "a", "category": 9}]}], "'category' should be one of")
    err([{"conversation": good_conv, "qa": [{"question": "q", "category": 1}]}], "missing key 'answer'")
    err([{"conversation": good_conv, "qa": [{"answer": "a", "category": 1}]}], "missing key 'question'")
    err([{"conversation": good_conv, "qa": [{"question": "q", "answer": "a", "category": 5}]}], "no usable questions")  # all skipped


def test_load_longmemeval(lme_file):
    units = load_longmemeval(lme_file)
    assert [u.id for u in units] == ["longmemeval:q1", "longmemeval:q2", "longmemeval:q3_abs", "longmemeval:q4"]
    u = units[0]
    assert [t.speaker for t in u.turns] == ["user", "assistant", "user", "user", "user"] and u.turns[0].turn_id == "s0:0"
    assert u.turns[0].timestamp.isoformat() == "2023-05-20T02:21:00" and u.meta["sessions"] == 2
    assert u.questions == [QAQuestion("q1", "What is the user allergic to?", "peanuts", "single-session-user", False)]
    assert units[2].questions[0].abstention is True
    assert [t.speaker for t in load_longmemeval(lme_file, include_assistant=False)[0].turns] == ["user"] * 4


def test_longmemeval_format_errors(tmp_path):
    def err(data, match):
        path = tmp_path / "x.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(DatasetFormatError, match=match):
            load_longmemeval(path)

    err({"x": 1}, "expected a non-empty JSON list")
    err([{"question": "q"}], "missing key 'question_id'")
    err([{"question_id": "a", "question": "q", "question_type": "t"}], "missing key 'answer'")
    err([{"question_id": "a", "question": "q", "question_type": "t", "answer": "x"}], "missing key 'haystack_sessions'")
    err([lme_item("a", "t", "q", "x", ["not a list"])], "should be a list of turns")
    err([lme_item("a", "t", "q", "x", [[{"role": "system", "content": "hi"}]])], "needs 'role'")
    err([lme_item("a", "t", "q", "x", [[{"role": "user"}]])], "needs 'role'")


def test_a_locomo_file_given_as_longmemeval_and_vice_versa_gives_a_clear_error(locomo_file, lme_file):
    with pytest.raises(DatasetFormatError, match="missing key 'question_id'"):
        load_longmemeval(locomo_file)
    with pytest.raises(DatasetFormatError, match="missing key 'conversation'"):
        load_locomo(lme_file)


# ------------------------------------------------------------------ reproducible subsets
def units_for_sampling():
    return [QAUnit(f"locomo:c{i}", "locomo", [], [QAQuestion(f"c{i}:q{j}", "q", "a", cat)
                                                  for j, cat in enumerate(["temporal", "single-hop", "multi-hop"])]) for i in range(6)]


def test_stratified_sample_is_deterministic_covers_groups_and_keeps_order():
    items = [("a", i) for i in range(10)] + [("b", i) for i in range(10)] + [("c", 0)]
    s1, s2 = stratified_sample(items, lambda x: x[0], 6, seed=3), stratified_sample(items, lambda x: x[0], 6, seed=3)
    assert s1 == s2 and len(s1) == 6 and {g for g, _ in s1} == {"a", "b", "c"}
    assert s1 == sorted(s1, key=items.index)  # original order
    assert stratified_sample(items, lambda x: x[0], 6, seed=3) != stratified_sample(items, lambda x: x[0], 6, seed=4)
    assert stratified_sample(items, lambda x: x[0], 100, seed=0) == items


def test_select_conversations_and_questions():
    units = units_for_sampling()
    chosen = select(units, max_conversations=3, seed=1)
    assert len(chosen) == 3 and [u.id for u in chosen] == sorted((u.id for u in chosen), key=[x.id for x in units].index)
    assert [u.id for u in select(units, max_conversations=3, seed=1)] == [u.id for u in chosen]  # same seed, same subset
    assert [u.id for u in select(units, max_conversations=3, seed=2)] != [u.id for u in chosen]
    few = select(units, max_questions=4, seed=0)
    assert sum(len(u.questions) for u in few) == 4 and len({q.category for u in few for q in u.questions}) == 3  # spread over categories
    assert all(u.questions for u in few)  # units left without a question are dropped
    assert len(few) <= 4
    both = select(units, max_conversations=2, max_questions=100, seed=0)
    assert len(both) == 2 and sum(len(u.questions) for u in both) == 6
    assert select(units) == units


def test_max_conversations_is_locomo_only(lme_file):
    with pytest.raises(ValueError, match="LoCoMo only"):
        select(load_longmemeval(lme_file), max_conversations=2)
    assert len(select(load_longmemeval(lme_file), max_questions=2, seed=0)) == 2


# ------------------------------------------------------------------ cluster bootstrap
def test_cluster_bootstrap_is_wider_than_the_iid_one_for_correlated_values():
    clusters = [i // 10 for i in range(100)]  # 10 clusters of 10; values are constant within a cluster
    values = [float(c % 2) for c in clusters]
    iid, cl = stats.bootstrap_mean(values), stats.bootstrap_mean(values, clusters=clusters)
    assert iid["mean"] == cl["mean"] == 0.5 and cl["n"] == 100
    assert (cl["hi"] - cl["lo"]) > (iid["hi"] - iid["lo"])
    assert stats.bootstrap_mean(values, clusters=clusters) == cl  # deterministic


def test_cluster_bootstrap_edge_cases():
    assert stats.bootstrap_mean([1.0, 0.0], clusters=["a", "a"]) == {"n": 2, "mean": 0.5, "lo": None, "hi": None}  # one cluster: no interval (F14)
    assert stats.bootstrap_mean([None, None], clusters=["a", "b"])["n"] == 0
    r = stats.bootstrap_mean([1.0, None, 0.0, 1.0], clusters=["a", "a", "b", "b"])
    assert r["n"] == 3 and r["mean"] == pytest.approx(2 / 3) and r["lo"] <= r["mean"] <= r["hi"]


def test_paired_cluster_bootstrap():
    a, b, cl = [1.0] * 8, [0.0] * 8, ["x", "x", "y", "y", "z", "z", "w", "w"]
    r = stats.paired_bootstrap(a, b, clusters=cl)
    assert (r["diff"], r["lo"], r["hi"], r["n"], r["excludes_zero"]) == (1.0, 1.0, 1.0, 8, True)
    mixed = stats.paired_bootstrap([1, 0, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0], clusters=["x", "x", "y", "y", "z", "z"])
    assert mixed["lo"] <= mixed["diff"] <= mixed["hi"] and mixed["diff"] == pytest.approx(2 / 6)
    assert stats.paired_bootstrap([1.0, 1.0], [0.0, 0.0], clusters=["x", "x"])["lo"] is None  # a single cluster (F14)
    assert stats.paired_bootstrap([None], [1.0], clusters=["x"])["n"] == 0


# ------------------------------------------------------------------ cost estimate
def test_estimate_calls():
    unit = QAUnit("u", "locomo", [QATurn("a", "t")] * 10, [QAQuestion("q1", "?", "a", "c"), QAQuestion("q2", "?", "a", "c")])
    cfg = qa.QAConfig("locomo", "x", ["off", "block"], ["keyword", "llm"])
    todo = qa.plan([unit], cfg)  # off, block[keyword], block[llm]
    est = qa.estimate_calls([unit], todo, cfg)
    ingest = [10 * 2, 10 * 2, 10 * (2 + 3)]  # the llm classifier adds calls
    assert est["ingest_upper"] == sum(ingest) and est["answer_calls"] == 3 * 2
    assert est["upper"] == sum(ingest) + 6 and est["lower"] == max(ingest) + 6
    assert (est["items"], est["units"], est["turns"], est["questions"]) == (3, 1, 10, 2)
    judged = qa.estimate_calls([unit], todo, qa.QAConfig("locomo", "x", ["off", "block"], ["keyword", "llm"], qa_judge=True))
    assert judged["answer_calls"] == 12
    text = qa.format_estimate(est)
    assert "3 items over 1 unit(s)" in text and f"{est['lower']:,}" in text and f"{est['upper']:,}" in text
    assert qa.estimate_calls([unit], [], cfg)["upper"] == 0


def test_config_validation():
    for bad in (qa.QAConfig("locomo", "x", ["off", "prompt_only"]), qa.QAConfig("locomo", "x", []),
                qa.QAConfig("locomo", "x", ["off"], ["bert"]), qa.QAConfig("locomo", "x", ["off"], seeds=3)):
        with pytest.raises(ValueError):
            bad.validate()
    assert qa.QA_ARMS == ("off", "append_only", "block", "append", "ingress")
    qa.QAConfig("locomo", "x").validate()


# ------------------------------------------------------------------ whole runs
def run_qa(tmp_path, units, arms=("off", "append_only", "block", "append", "ingress"), llm=None, confirm=None, **kw):
    llm = llm or QAEcho()
    cfg = qa.QAConfig("locomo", "fixture", list(arms), kw.pop("classifiers", ["keyword"]), **kw)
    out = qa.run_qa_eval(cfg, Settings(), units, tmp_path, lambda spec, s: (llm, llm), confirm=confirm)
    return out, llm


def qrow(tmp_path, label, qid):
    rows = report.latest_items(report.read_results(tmp_path / "results.jsonl"))
    return next(q for r in rows if r["arm_label"] == label for q in r["questions"] if q["id"] == qid)


def test_off_forgets_the_allergy_and_the_gate_keeps_the_answer(tmp_path, locomo_file):
    units = load_locomo(locomo_file)
    out, _ = run_qa(tmp_path, units)
    assert out["executed"] == 2 * 5 and not out["aborted"] and out["total"] == 10
    assert qrow(tmp_path, "off", "conv-1:q0")["prediction"].lower() != "peanuts" and qrow(tmp_path, "off", "conv-1:q0")["em"] == 0.0
    for label in ("append_only", "block[keyword]", "append[keyword]", "ingress[keyword]"):
        q = qrow(tmp_path, label, "conv-1:q0")
        assert q["prediction"] == "peanuts" and q["em"] == 1.0, label
    # other questions are unaffected by the gate
    assert qrow(tmp_path, "off", "conv-1:q1")["em"] == qrow(tmp_path, "block[keyword]", "conv-1:q1")["em"] == 1.0
    assert qrow(tmp_path, "block[keyword]", "conv-1:q2")["prediction"] == "Rex"


def test_summary_tables_cis_pairs_and_files(tmp_path, locomo_file):
    out, _ = run_qa(tmp_path, load_locomo(locomo_file))
    s = out["summary"]
    assert s["questions"] == 6 and s["units"] == 2 and s["arm_order"] == ["off", "append_only", "block[keyword]", "append[keyword]", "ingress[keyword]"]
    off, blk = s["arms"]["off"], s["arms"]["block[keyword]"]
    assert off["questions"] == blk["questions"] == 6 and off["errors"] == 0
    assert blk["metrics"]["em"]["mean"] > off["metrics"]["em"]["mean"]
    assert 0 <= blk["metrics"]["f1"]["lo"] <= blk["metrics"]["f1"]["mean"] <= blk["metrics"]["f1"]["hi"] <= 1
    assert blk["metrics"]["judge_acc"]["n"] == 0  # the judge is optional and off
    assert set(off["by_category"]) == {"multi-hop", "single-hop", "temporal", "open-domain"}
    assert blk["item_metrics"]["blocked"]["mean"] > 0 and off["item_metrics"]["blocked"]["mean"] == 0
    assert blk["item_metrics"]["memories"]["n"] == 2
    p = s["paired"]["vs_off"]["block[keyword]"]["em"]
    assert p["diff"] == pytest.approx(1 / 6) and p["mcnemar"] == {"n": 6, "only_a": 1, "only_b": 0, "p": 1.0}
    assert set(s["paired"]) == {"vs_off", "vs_append_only"} and set(s["paired"]["vs_append_only"]) == {
        "off", "block[keyword]", "append[keyword]", "ingress[keyword]"}
    for name in ("results.jsonl", "summary.json", "report.md", "results.csv", "run.json", "judge_audit.jsonl"):
        pass
    for name in ("results.jsonl", "summary.json", "report.md", "results.csv", "run.json"):
        assert (tmp_path / name).exists(), name
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    for needle in ("# QA evaluation", "## Headline", "| arm | EM | token F1 | BLEU-1 | questions |", "## Category `single-hop`",
                   "## Paired comparison vs `off`", "## Paired comparison vs `append_only`", "## Memory and gate activity", "cluster-bootstrap",
                   "block[keyword]"):
        assert needle in md, needle
    assert "judge accuracy" not in md
    with (tmp_path / "results.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 * 5 and set(rows[0]) == set(qa.CSV_FIELDS) and rows[0]["unit"].startswith("locomo:")
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["git"]["commit"] and run["config"]["dataset"] == "locomo" and run["config"]["questions"] == 6 and run["estimate"]["items"] == 10


def test_longmemeval_run_and_abstention(tmp_path, lme_file):
    units = load_longmemeval(lme_file)
    cfg = qa.QAConfig("longmemeval", str(lme_file), ["off", "block"], ["keyword"])
    llm = QAEcho()
    out = qa.run_qa_eval(cfg, Settings(), units, tmp_path, lambda spec, s: (llm, llm))
    assert out["executed"] == 8 and out["summary"]["units"] == 4
    assert qrow(tmp_path, "off", "q1")["em"] == 0.0 and qrow(tmp_path, "block[keyword]", "q1")["em"] == 1.0  # same effect as LoCoMo
    abs_q = qrow(tmp_path, "off", "q3_abs")
    assert abs_q["abstention"] is True and abs_q["prediction"] != "I don't know" or abs_q["em"] in (0.0, 1.0)
    assert set(out["summary"]["arms"]["off"]["by_category"]) == {"single-session-user", "multi-session", "temporal-reasoning"}


def test_optional_judge_accuracy(tmp_path, locomo_file):
    out, llm = run_qa(tmp_path, load_locomo(locomo_file), arms=["off", "block"], qa_judge=True)
    s = out["summary"]["arms"]
    assert s["off"]["metrics"]["judge_acc"]["n"] == 6 and s["block[keyword]"]["metrics"]["judge_acc"]["mean"] > s["off"]["metrics"]["judge_acc"]["mean"]
    assert s["off"]["judge_calls"] == 4 + 2  # one per question
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "judge accuracy" in md and "LLM-judge accuracy" in md
    audit = [json.loads(line) for line in (tmp_path / "judge_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e["kind"] == "qa_correct" for e in audit) == 12 and "judge_acc" in out["summary"]["paired"]["vs_off"]["block[keyword]"]
    mc = out["summary"]["paired"]["vs_off"]["block[keyword]"]["judge_acc"]["mcnemar"]
    assert (mc["only_a"], mc["only_b"]) == (1, 0)


def test_a_failed_judge_call_is_unjudged_not_incorrect(tmp_path, locomo_file):
    llm = QAEcho(fail_system="grading an assistant")
    out, _ = run_qa(tmp_path, load_locomo(locomo_file), arms=["off"], qa_judge=True, llm=llm)
    assert out["summary"]["arms"]["off"]["metrics"]["judge_acc"]["n"] == 0 and out["summary"]["arms"]["off"]["errors"] == 0


def test_confirmation_can_abort_before_anything_runs(tmp_path, locomo_file):
    seen = []
    out, llm = run_qa(tmp_path / "o", load_locomo(locomo_file), arms=["off"], confirm=lambda est: seen.append(est) or False)
    assert out["aborted"] is True and out["executed"] == 0
    assert len(llm.calls) == 1 and "fact extractor" in llm.calls[0]["system"]  # only the call-time measurement for the runtime estimate
    assert not (tmp_path / "o" / "results.jsonl").exists()
    assert seen[0]["items"] == 2 and seen[0]["lower"] > 0


def test_resume_skips_finished_items_and_does_not_ask_again(tmp_path, locomo_file):
    units = load_locomo(locomo_file)
    run_qa(tmp_path, units, arms=["off", "block"])
    asked = []
    out, llm = run_qa(tmp_path, units, arms=["off", "block"], confirm=lambda est: asked.append(est) or True)
    assert (out["executed"], out["skipped"]) == (0, 4) and asked == [] and llm.calls == []  # nothing left: no question, no calls
    out2, _ = run_qa(tmp_path, units, arms=["off", "block", "append_only"], confirm=lambda est: asked.append(est) or True)
    assert (out2["executed"], out2["skipped"]) == (2, 4) and asked[0]["items"] == 2


def test_a_changed_question_subset_reruns_that_unit(tmp_path, locomo_file):
    units = load_locomo(locomo_file)
    run_qa(tmp_path, units, arms=["off"])
    fewer = select(units, max_questions=1, seed=0)
    out, _ = run_qa(tmp_path, fewer, arms=["off"])
    assert out["executed"] == len(fewer) and out["skipped"] == 0  # the stored rows hold other questions: rerun
    assert out["summary"]["questions"] == 1


def test_a_different_configuration_refuses_to_resume_unless_forced(tmp_path, locomo_file):
    units = load_locomo(locomo_file)
    run_qa(tmp_path, units, arms=["off"])
    llm = QAEcho()
    with pytest.raises(ValueError, match="different configuration"):
        qa.run_qa_eval(qa.QAConfig("locomo", "f", ["off"]), Settings(llm={"model": "other"}), units, tmp_path, lambda s, st: (llm, llm))
    with pytest.raises(ValueError, match="different configuration"):  # the judge setting changes what is measured
        qa.run_qa_eval(qa.QAConfig("locomo", "f", ["off"], qa_judge=True), Settings(), units, tmp_path, lambda s, st: (llm, llm))
    forced = qa.QAConfig("locomo", "f", ["off"], force=True)
    assert qa.run_qa_eval(forced, Settings(llm={"model": "other"}), units, tmp_path, lambda s, st: (llm, llm))["skipped"] == 2


def test_a_failing_item_is_recorded_and_retried(tmp_path, locomo_file, monkeypatch):
    units = load_locomo(locomo_file)
    real = qa.MemorySystem
    calls = {"n": 0}

    class Flaky(real):
        def ingest_turn(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return super().ingest_turn(*a, **k)

    monkeypatch.setattr(qa, "MemorySystem", Flaky)
    out, _ = run_qa(tmp_path, units, arms=["off"])
    assert out["summary"]["arms"]["off"]["errors"] == 1 and out["summary"]["arms"]["off"]["questions"] == 2
    assert "## Failed items" in (tmp_path / "report.md").read_text(encoding="utf-8")
    out2, _ = run_qa(tmp_path, units, arms=["off"])
    assert (out2["executed"], out2["skipped"]) == (1, 1) and out2["summary"]["arms"]["off"]["errors"] == 0 and out2["summary"]["questions"] == 6


def test_progress_includes_skipped_items(tmp_path, locomo_file):
    units = load_locomo(locomo_file)
    run_qa(tmp_path, units, arms=["off"])
    seen, llm = [], QAEcho()
    qa.run_qa_eval(qa.QAConfig("locomo", "f", ["off", "block"]), Settings(), units, tmp_path, lambda s, st: (llm, llm),
                   lambda d, t, k: seen.append((d, t)))
    assert seen[0] == (2, 4) and seen[-1] == (4, 4)


def test_gated_arms_run_once_per_classifier(tmp_path, locomo_file):
    out, llm = run_qa(tmp_path, load_locomo(locomo_file), arms=["off", "block"], classifiers=["keyword", "llm"])
    assert out["summary"]["arm_order"] == ["off", "block[keyword]", "block[llm]"] and out["executed"] == 6
    assert any("label one stored memory" in c["system"] for c in llm.calls)


# ------------------------------------------------------------------ CLI
def patch_llm(monkeypatch):
    llm = QAEcho()
    monkeypatch.setattr(cli, "_make_llm", lambda settings: llm)
    monkeypatch.setattr(cli, "_make_judge_llm", lambda settings, pipeline: pipeline)
    return llm


def test_cli_locomo_prints_the_estimate_and_asks_for_confirmation(tmp_path, locomo_file, monkeypatch):
    patch_llm(monkeypatch)
    args = ["eval", "--dataset", "locomo", "--data", str(locomo_file), "--arms", "off,block", "--out", str(tmp_path / "o")]
    declined = CliRunner().invoke(cli.app, args, input="n\n")
    assert declined.exit_code == 1 and "Estimated LLM calls: about" in declined.output and "Start the evaluation?" in declined.output
    assert "Aborted: nothing was run." in declined.output and not (tmp_path / "o" / "results.jsonl").exists()
    ok = CliRunner().invoke(cli.app, args, input="y\n")
    assert ok.exit_code == 0, ok.output
    assert "4 items over 2 unit(s)" in ok.output and "## Headline" in ok.output and "executed 4 items, skipped 0" in ok.output
    assert (tmp_path / "o" / "report.md").exists()


def test_cli_yes_skips_the_question_and_options_are_applied(tmp_path, locomo_file, monkeypatch):
    patch_llm(monkeypatch)
    out = tmp_path / "o"
    res = CliRunner().invoke(cli.app, ["eval", "--dataset", "locomo", "--data", str(locomo_file), "--arms", "off", "--yes",
                                       "--max-conversations", "1", "--max-questions", "2", "--sample-seed", "5", "--qa-judge",
                                       "--include-adversarial", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert "Start the evaluation?" not in res.output
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    assert (cfg["max_conversations"], cfg["max_questions"], cfg["sample_seed"], cfg["qa_judge"], cfg["include_adversarial"]) == (1, 2, 5, True, True)
    assert len(cfg["units"]) == 1 and cfg["questions"] == 2 and cfg["answer_mode"] == "benchmark"
    again = CliRunner().invoke(cli.app, ["eval", "--dataset", "locomo", "--data", str(locomo_file), "--arms", "off", "--yes",
                                         "--max-conversations", "1", "--max-questions", "2", "--sample-seed", "5", "--qa-judge",
                                         "--include-adversarial", "--out", str(out)])
    assert again.exit_code == 0 and "executed 0 items, skipped 1" in again.output  # resumed: nothing asked, nothing run


def test_cli_sample_seed_selects_the_same_questions(tmp_path, locomo_file, monkeypatch):
    patch_llm(monkeypatch)

    def questions(seed, name):
        out = tmp_path / name
        CliRunner().invoke(cli.app, ["eval", "--dataset", "locomo", "--data", str(locomo_file), "--arms", "off", "--yes",
                                     "--max-questions", "3", "--sample-seed", str(seed), "--out", str(out)])
        return sorted(q["id"] for r in report.read_results(out / "results.jsonl") for q in r["questions"])

    assert questions(1, "a") == questions(1, "b") and len(questions(1, "c")) == 3


def test_cli_longmemeval(tmp_path, lme_file, monkeypatch):
    patch_llm(monkeypatch)
    res = CliRunner().invoke(cli.app, ["eval", "--dataset", "longmemeval", "--data", str(lme_file), "--arms", "off,append_only",
                                       "--max-questions", "3", "--yes", "--user-only", "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    assert "3 items over 3 unit(s)" not in res.output and "6 items over 3 unit(s)" in res.output
    rows = report.read_results(tmp_path / "o" / "results.jsonl")
    assert all(r["item"]["turns"] in (2, 4, 1) for r in rows)  # assistant turns were left out


def test_cli_errors(tmp_path, locomo_file, lme_file):
    runner = CliRunner()
    missing = runner.invoke(cli.app, ["eval", "--dataset", "locomo", "--data", str(tmp_path / "nope.json"), "--out", str(tmp_path / "o")])
    assert missing.exit_code != 0 and "does not exist" in missing.output and "data/external" in missing.output
    wrong = runner.invoke(cli.app, ["eval", "--dataset", "longmemeval", "--data", str(locomo_file), "--yes", "--out", str(tmp_path / "o")])
    assert wrong.exit_code != 0 and "missing key 'question_id'" in wrong.output
    arm = runner.invoke(cli.app, ["eval", "--dataset", "locomo", "--data", str(locomo_file), "--arms", "off,prompt_only", "--out", str(tmp_path / "o")])
    assert arm.exit_code != 0 and "unknown/unsupported arm" in arm.output
    conv = runner.invoke(cli.app, ["eval", "--dataset", "longmemeval", "--data", str(lme_file), "--max-conversations", "2", "--out", str(tmp_path / "o")])
    assert conv.exit_code != 0 and "LoCoMo only" in conv.output


def test_cli_default_paths_and_arms_are_documented():
    from cmem.research.eval.qa_datasets import DEFAULT_PATHS

    assert DEFAULT_PATHS == {"locomo": Path("data/external/locomo10.json"), "longmemeval": Path("data/external/longmemeval_s.json")}
    import typer.main

    opts = {o for p in typer.main.get_command(cli.app).commands["eval"].params for o in p.opts}
    for flag in ("--max-conversations", "--max-questions", "--sample-seed", "--qa-judge", "--include-adversarial", "--yes"):
        assert flag in opts, flag
