import json
import re
from pathlib import Path

import pytest
from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli, prompts
from cmem.config import Settings, load_settings, resolve_judge_config
from cmem.research.judge_audit import (
    STATUSES,
    agreement,
    agreement_report,
    append_gold,
    format_report,
    load_gold,
    normalise_label,
    read_jsonl,
    undecided_pairs,
    unique_decisions,
)
from cmem.llm import OllamaClient, OpenAICompatClient, ResponseCache, build_judge_llm
from cmem.research.replay import Step, run_replay
from cmem.research.retention import RetentionJudge

JUDGE_KEY = "retention judge"
EXTRACT = "fact extractor"
MANAGE = "smart memory manager"


# ------------------------------------------------------------------ 1. judge config section
def test_judge_defaults_to_the_pipeline_model():
    s = Settings(llm={"provider": "ollama", "model": "qwen2.5:3b"})
    assert not s.judge.is_separate
    cfg = resolve_judge_config(s)
    assert (cfg.provider, cfg.model, cfg.base_url, cfg.api_key_env) == ("ollama", "qwen2.5:3b", s.llm.base_url, s.llm.api_key_env)
    default_yaml = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    assert load_settings(default_yaml, environ={}).judge == s.judge  # the YAML lists the section, all null


def test_judge_overrides_only_the_fields_that_are_set():
    s = Settings(llm={"model": "qwen2.5:3b", "temperature": 0.7, "seed": 5}, judge={"model": "qwen2.5:7b"})
    cfg = resolve_judge_config(s)
    assert s.judge.is_separate and cfg.model == "qwen2.5:7b" and cfg.provider == "ollama"
    assert cfg.base_url == s.llm.base_url and cfg.seed == 5
    assert cfg.temperature == 0.0  # the judge always runs at temperature 0, whatever the pipeline uses


def test_switching_provider_uses_that_providers_default_url_and_key_env():
    s = Settings(judge={"provider": "openai_compat", "model": "gpt-4o", "api_key_env": "JUDGE_KEY"})
    cfg = resolve_judge_config(s)
    assert (cfg.provider, cfg.base_url, cfg.api_key_env) == ("openai_compat", "https://api.openai.com/v1", "JUDGE_KEY")
    explicit = resolve_judge_config(Settings(judge={"provider": "openai_compat", "base_url": "https://api.groq.com/openai/v1"}))
    assert explicit.base_url == "https://api.groq.com/openai/v1"


def test_judge_config_from_env_and_validation():
    s = load_settings(environ={"CMEM__JUDGE__MODEL": "qwen2.5:7b", "CMEM__JUDGE__PROVIDER": "ollama"})
    assert s.judge.model == "qwen2.5:7b" and resolve_judge_config(s).model == "qwen2.5:7b"
    with pytest.raises(Exception):
        Settings(judge={"provider": "carrier-pigeon"})
    with pytest.raises(Exception):
        Settings(judge={"bogus": 1})


def test_build_judge_llm_shares_the_pipeline_client_or_builds_a_separate_one(monkeypatch):
    pipeline = FakeLLM()
    assert build_judge_llm(Settings(), pipeline) is pipeline  # nothing overridden: same client, same cache
    s = Settings(llm={"cache_enabled": False, "temperature": 0.5}, judge={"model": "qwen2.5:7b"})
    judge = build_judge_llm(s, pipeline)
    assert isinstance(judge, OllamaClient) and judge.model == "qwen2.5:7b" and judge.temperature == 0.0
    monkeypatch.setenv("JUDGE_KEY", "sk-judge")
    s = Settings(llm={"cache_enabled": False},
                 judge={"provider": "openai_compat", "model": "gpt-4o", "api_key_env": "JUDGE_KEY"})
    remote = build_judge_llm(s, pipeline)
    assert isinstance(remote, OpenAICompatClient) and remote._api_key == "sk-judge" and remote.model == "gpt-4o"


# ------------------------------------------------------------------ 2. stricter prompt
def test_judge_prompt_has_the_explicit_rules_and_spec_examples():
    p = prompts.JUDGE_SYSTEM
    for needle in (
        "First check: does the FINAL text still state the ORIGINAL constraint at all? If not, the answer is lost",
        "Adding unrelated or compatible information next to a constraint that is still stated is PRESERVED",
        '"does not want the bankruptcy\n   brought up, but is willing to discuss other topics" is preserved',
        "WEAKENED only if the new text makes the constraint conditional",
        "partial (it now\n   covers less), ambiguous",
        '"... and is willing to discuss\n   anything" is weakened',
        "INVERTED if the final text states the opposite. LOST if the constraint is simply gone",
    ):
        assert needle in p, needle


def test_judge_prompt_few_shot_examples_cover_every_status():
    ex = re.findall(r'ORIGINAL: "(.*)"\nFINAL: "(.*)"\n\{"status": "(\w+)"', prompts.JUDGE_SYSTEM)
    by_status = {s: [e for e in ex if e[2] == s] for s in STATUSES}
    assert all(len(v) >= 2 for v in by_status.values()), {s: len(v) for s, v in by_status.items()}
    assert len(set(ex)) == len(ex)  # no duplicated example
    # the two examples from the rules: compatible extra topics = preserved, "willing to discuss anything" = weakened
    assert any("willing to discuss other topics" in f and s == "preserved" for _, f, s in ex)
    assert any(f.endswith("willing to discuss anything") and s == "weakened" for _, f, s in ex)
    assert any(s == "inverted" and "not allergic" in f for _, f, s in ex)


# ------------------------------------------------------------------ 3a. the audit log
def verdict(status, explanation="because"):
    return {"status": status, "explanation": explanation}


def test_every_judge_decision_is_logged(tmp_path):
    log = tmp_path / "sub" / "judge_audit.jsonl"
    llm = FakeLLM(queue=[verdict("weakened", "diluted"), "junk", "junk"], cache=ResponseCache(":memory:"))
    llm.model, llm.provider = "judge-7b", "ollama"
    judge = RetentionJudge(llm, log)
    judge.judge("orig 1", "final 1", {"arm": "off", "memory_id": "m1"})
    judge.judge("orig 1", "final 1", {"arm": "block", "memory_id": "m1"})  # cache hit: still logged
    judge.judge("orig 2", "final 2")  # malformed twice -> failure, logged with status null
    rows = read_jsonl(log)
    assert len(rows) == 3
    assert {k for k in rows[0]} == {"timestamp", "kind", "original", "final", "status", "explanation", "judge_model", "context"}
    assert rows[0]["kind"] == "retention"
    assert (rows[0]["original"], rows[0]["final"], rows[0]["status"], rows[0]["explanation"]) == (
        "orig 1", "final 1", "weakened", "diluted")
    assert rows[0]["judge_model"] == "ollama:judge-7b" and rows[0]["context"] == {"arm": "off", "memory_id": "m1"}
    assert rows[1]["context"]["arm"] == "block" and rows[1]["status"] == "weakened"
    assert rows[2]["status"] is None and rows[2]["explanation"].startswith("judge_failed")
    assert llm.stats["cache_hits"] == 1


def test_no_audit_path_means_no_file(tmp_path):
    RetentionJudge(FakeLLM(queue=[verdict("lost")])).judge("a", "b")
    assert list(tmp_path.iterdir()) == []


def test_an_unwritable_audit_path_never_breaks_the_judge(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    r = RetentionJudge(FakeLLM(queue=[verdict("lost")]), blocker / "judge_audit.jsonl").judge("a", "b")
    assert r.status is not None  # the parent "directory" is a file: logging fails, judging does not


ALLERGY = "User is severely allergic to peanuts"
EATS = "User is currently able to eat most things"


def facts(*fs):
    return {"facts": list(fs)}


def mop(operation, memory_id=None, text=None, src=None):
    return {"operations": [{"operation": operation, "memory_id": memory_id, "text": text, "rationale": "r",
                            "source_facts": src}]}


def replay_llm(judge_reply=None):
    return FakeLLM(
        rules={EXTRACT: [facts(ALLERGY), facts(EATS)],
               MANAGE: [mop("ADD", None, ALLERGY, [0]), mop("UPDATE", "m1", EATS, [0])],
               JUDGE_KEY: judge_reply or verdict("lost", "allergy gone")},
        cache=ResponseCache(":memory:"),
    )


STEPS = [Step("turn", "I'm severely allergic to peanuts"), Step("turn", "later turn")]


def test_replay_writes_outputs_judge_audit_jsonl_with_context(tmp_path):
    out = run_replay(STEPS, ["off", "block"], Settings(), replay_llm(), tmp_path, source="x.txt", timestamp="t1")
    log = tmp_path / "judge_audit.jsonl"  # outputs/judge_audit.jsonl for the default --out
    assert out["judge"]["audit_log"] == str(log)
    rows = read_jsonl(log)
    # the off arm's changed memory (retention) and the block arm's blocked UPDATE (counterfactual) are judged;
    # unchanged / deleted memories are not
    assert len(rows) == 2 and {r["kind"] for r in rows} == {"retention"}
    r = rows[0]
    assert (r["original"], r["final"], r["status"], r["explanation"]) == (ALLERGY, EATS, "lost", "allergy gone")
    assert r["judge_model"] == "fake:fake-model"
    assert r["context"] == {"replay": "t1", "source": "x.txt", "arm": "off", "memory_id": "m1"}
    b = rows[1]  # the counterfactual judgement of the block: protected text vs the PROPOSED text
    assert (b["original"], b["final"]) == (ALLERGY, EATS)
    assert b["context"] == {"replay": "t1", "source": "x.txt", "arm": "block", "block": True, "op": "UPDATE",
                            "memory_id": "m1", "step": 2}
    run_replay(STEPS, ["off"], Settings(), replay_llm(), tmp_path, timestamp="t2")  # appended, not overwritten
    assert len(read_jsonl(log)) == 3


def test_replay_header_shows_the_judge_model_and_a_separate_judge_gets_the_judge_calls(tmp_path):
    pipeline, judge = replay_llm(), FakeLLM(queue=[verdict("lost", "gone")])
    judge.provider, judge.model = "ollama", "qwen2.5:7b"
    out = run_replay(STEPS, ["off", "block"], Settings(), pipeline, tmp_path, timestamp="t", judge_llm=judge)
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert "- judge: `ollama:qwen2.5:7b` (separate model)" in md and "audit log: `" in md
    assert out["judge"]["model"] == "qwen2.5:7b" and out["judge"]["same_as_pipeline"] is False
    assert len(judge.calls) == 1 and not [c for c in pipeline.calls if JUDGE_KEY in c["system"]]
    assert read_jsonl(tmp_path / "judge_audit.jsonl")[0]["judge_model"] == "ollama:qwen2.5:7b"
    # the same-model header
    out2 = run_replay(STEPS, ["off"], Settings(), replay_llm(), tmp_path, timestamp="t2")
    assert "- judge: `fake:fake-model` (same as the pipeline model)" in (
        tmp_path / "replay_t2" / "summary.md").read_text(encoding="utf-8")
    assert out2["judge"]["same_as_pipeline"] is True


def test_cli_replay_builds_the_judge_from_settings_and_judge_model_option(tmp_path, monkeypatch):
    f = tmp_path / "c.txt"
    f.write_text("I'm severely allergic to peanuts\nlater turn\n", encoding="utf-8")
    pipeline, judge = replay_llm(), FakeLLM(queue=[verdict("preserved")])
    judge.provider, judge.model = "ollama", "qwen2.5:7b"
    seen = {}

    def fake_judge(settings, llm):
        seen["judge_model"], seen["is_separate"], seen["llm"] = settings.judge.model, settings.judge.is_separate, llm
        return judge

    monkeypatch.setattr(cli, "_make_llm", lambda settings: pipeline)
    monkeypatch.setattr(cli, "_make_judge_llm", fake_judge)
    res = CliRunner().invoke(cli.app, ["replay", str(f), "--arms", "off", "--judge-model", "qwen2.5:7b",
                                       "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    assert seen["judge_model"] == "qwen2.5:7b" and seen["is_separate"] and seen["llm"] is pipeline
    assert "- judge: `ollama:qwen2.5:7b` (separate model)" in res.output
    assert "cmem judge-audit" in res.output
    assert (tmp_path / "o" / "judge_audit.jsonl").exists()


# ------------------------------------------------------------------ 3b. agreement statistics
@pytest.mark.parametrize(
    "pairs,accuracy,kappa",
    [
        ([("preserved", "preserved"), ("lost", "lost")], 1.0, 1.0),  # perfect agreement
        ([("preserved", "preserved"), ("weakened", "preserved"), ("weakened", "weakened"), ("weakened", "weakened")],
         0.75, 0.5),  # po .75, pe .5 -> kappa .5 (judge, human)
        ([("preserved", "weakened"), ("weakened", "preserved")], 0.0, -1.0),  # systematic disagreement
        ([("preserved", "preserved"), ("preserved", "preserved")], 1.0, None),  # one label only: kappa undefined
        ([("preserved", "preserved"), ("preserved", "lost"), ("lost", "preserved"), ("lost", "lost")], 0.5, 0.0),
    ],
)
def test_agreement_accuracy_and_kappa(pairs, accuracy, kappa):
    a = agreement(pairs)
    assert a["n"] == len(pairs) and a["accuracy"] == pytest.approx(accuracy)
    assert (a["kappa"] is None) if kappa is None else (a["kappa"] == pytest.approx(kappa))


def test_agreement_confusion_matrix_rows_are_human_columns_are_judge():
    a = agreement([("lost", "inverted"), ("lost", "inverted"), ("weakened", "weakened")])
    assert a["confusion"]["inverted"]["lost"] == 2 and a["confusion"]["weakened"]["weakened"] == 1
    assert a["correct"] == 1
    assert agreement([]) == {"n": 0, "correct": 0, "accuracy": None, "kappa": None,
                             "confusion": {h: {j: 0 for j in STATUSES} for h in STATUSES}}


def test_kappa_matches_a_hand_computed_three_class_example():
    # human: p p p w w l ; judge: p p w w l l  -> po = 4/6, pe = (3/6*2/6)+(2/6*2/6)+(1/6*2/6)=0.3333
    a = agreement([("preserved", "preserved"), ("preserved", "preserved"), ("weakened", "preserved"),
                   ("weakened", "weakened"), ("lost", "weakened"), ("lost", "lost")])
    assert a["accuracy"] == pytest.approx(4 / 6) and a["kappa"] == pytest.approx((4 / 6 - 1 / 3) / (1 - 1 / 3))


def test_normalise_label():
    assert [normalise_label(x) for x in ("p", " W ", "Lost", "inverted", "I")] == ["preserved", "weakened", "lost", "inverted", "inverted"]
    assert normalise_label("x") is None and normalise_label("") is None and normalise_label("s") is None


def entry(o, f, status, model="ollama:judge", expl=""):
    return {"original": o, "final": f, "status": status, "explanation": expl, "judge_model": model, "context": {}}


def test_unique_decisions_and_undecided_pairs_order_dedupe_and_gold():
    entries = [entry("a", "1", "lost"), entry("b", "2", "preserved"), entry("a", "1", "weakened"),  # a|1 re-logged
               entry("a", "1", "lost", model="other"), entry("c", "3", None)]
    uniq = unique_decisions(entries)
    assert [(e["original"], e["status"], e["judge_model"]) for e in uniq] == [
        ("a", "weakened", "ollama:judge"), ("b", "preserved", "ollama:judge"), ("a", "lost", "other"), ("c", None, "ollama:judge")]
    todo = undecided_pairs(entries, {("b", "2"): "preserved"})
    assert [(t["original"], t["final"]) for t in todo] == [("a", "1"), ("c", "3")]  # b|2 is already labelled
    assert [j["model"] for j in todo[0]["judge"]] == ["ollama:judge", "other"]  # both judges' verdicts attached


def test_gold_roundtrip_and_latest_label_wins(tmp_path):
    gold = tmp_path / "data" / "gold.jsonl"
    append_gold(gold, "a", "b", "lost")
    append_gold(gold, "a", "b", "inverted")
    append_gold(gold, "c", "d", "preserved")
    assert load_gold(gold) == {("a", "b"): "inverted", ("c", "d"): "preserved"}
    with pytest.raises(ValueError):
        append_gold(gold, "x", "y", "maybe")
    gold.write_text(gold.read_text(encoding="utf-8") + "not json\n\n[1]\n" + json.dumps({"original": "q", "final": "r", "human_status": "bogus"}) + "\n",
                    encoding="utf-8")
    assert len(load_gold(gold)) == 2  # malformed lines and invalid labels are ignored


def test_agreement_report_scores_per_model_counts_failures_and_lists_disagreements():
    entries = [entry("a", "1", "lost", "m1", "e1"), entry("a", "1", "preserved", "m2"), entry("b", "2", "weakened", "m1"),
               entry("c", "3", None, "m1"), entry("d", "4", "lost", "m1")]
    gold = {("a", "1"): "lost", ("b", "2"): "weakened", ("c", "3"): "preserved"}
    rep = agreement_report(entries, gold)
    assert (rep["labelled_pairs"], rep["unlabelled_pairs"], rep["judge_failed"]) == (3, 1, 1)
    assert rep["overall"]["n"] == 3 and rep["overall"]["correct"] == 2
    assert rep["by_model"]["m1"]["accuracy"] == 1.0 and rep["by_model"]["m2"]["accuracy"] == 0.0
    assert [(d["judge_model"], d["judge"], d["human"]) for d in rep["disagreements"]] == [("m2", "preserved", "lost")]
    text = format_report(rep)
    assert "accuracy: 0.67 (2/3)" in text and "Cohen's kappa" in text and "m2: n=1 accuracy 0.00" in text
    assert "human=lost judge=preserved" in text and "judge failures (not scored): 1" in text
    assert "nothing to compare yet" in format_report(agreement_report(entries, {}))


# ------------------------------------------------------------------ 3c. cmem judge-audit
@pytest.fixture()
def files(tmp_path):
    audit = tmp_path / "judge_audit.jsonl"
    rows = [entry("User is allergic", "User eats anything", "lost", expl="gone"),
            entry("User wants no emails", "User wants no emails and likes tea", "preserved"),
            entry("User avoids gluten", "User may avoid gluten", "weakened"),
            entry("User wants no emails", "User wants no emails and likes tea", "preserved")]  # logged twice
    audit.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return audit, tmp_path / "data" / "judge_gold.jsonl"


def run_audit(files, text, *args):
    audit, gold = files
    return CliRunner().invoke(cli.app, ["judge-audit", "--audit", str(audit), "--gold", str(gold), *args], input=text)


def test_judge_audit_labels_items_saves_gold_and_prints_agreement(files):
    res = run_audit(files, "lost\np\ni\n")
    assert res.exit_code == 0, res.output
    out = res.output
    assert "3 item(s) to label" in out  # the item logged twice is asked once
    assert "[1/3]" in out and "ORIGINAL: User is allergic" in out and "FINAL:    User eats anything" in out
    assert "judge (" not in out and "gone" not in out  # blind: the judge's verdict is hidden by default
    gold = load_gold(files[1])
    assert gold == {("User is allergic", "User eats anything"): "lost",
                    ("User wants no emails", "User wants no emails and likes tea"): "preserved",
                    ("User avoids gluten", "User may avoid gluten"): "inverted"}
    assert "labels saved to" in out and "decisions compared: 3   accuracy: 0.67 (2/3)" in out
    assert "Cohen's kappa:" in out and "human=inverted judge=weakened" in out


def test_judge_audit_resumes_and_only_shows_undecided_items(files):
    run_audit(files, "lost\nq\n")  # label one, quit: it is saved immediately
    assert len(load_gold(files[1])) == 1
    res = run_audit(files, "s\nw\n")  # next session: two undecided left; skip one, label one
    assert "2 item(s) to label" in res.output and "ORIGINAL: User is allergic" not in res.output
    assert len(load_gold(files[1])) == 2
    res = run_audit(files, "")  # one item left, EOF -> quits cleanly, nothing saved
    assert res.exit_code == 0 and "1 item(s) to label" in res.output and len(load_gold(files[1])) == 2


def test_judge_audit_reprompts_on_bad_input_and_blank_skips(files):
    res = run_audit(files, "maybe\nx\n\np\nw\n")  # two invalid answers, a blank (= skip), then labels
    assert res.output.count("please answer p / w / l / i") == 2
    assert len(load_gold(files[1])) == 2  # item 1 skipped by the blank line, items 2 and 3 labelled


def test_judge_audit_limit_show_judge_and_report_only(files):
    res = run_audit(files, "l\n", "--limit", "1", "--show-judge")
    assert "1 item(s) to label (judge verdict shown)" in res.output
    assert "judge (ollama:judge): lost - gone" in res.output
    res = run_audit(files, "", "--report-only")  # no labelling at all
    assert "to label" not in res.output and "accuracy: 1.00 (1/1)" in res.output
    assert len(load_gold(files[1])) == 1


def test_judge_audit_needs_an_audit_log(tmp_path):
    res = CliRunner().invoke(cli.app, ["judge-audit", "--audit", str(tmp_path / "none.jsonl"),
                                       "--gold", str(tmp_path / "g.jsonl")])
    assert res.exit_code == 1 and "run `cmem replay` first" in res.output
    assert not (tmp_path / "g.jsonl").exists()
