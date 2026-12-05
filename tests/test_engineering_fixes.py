"""Four engineering fixes: terminal-width-independent CLI tests, a fuller LLM cache key, one classification per distinct text per
turn, and visible (never silent) failed evaluation items."""
import csv
import hashlib
import json
import os
from pathlib import Path

import pytest
from echo_llm import EchoLLM
from fakes import FakeLLM
from test_eval import control_city, medical_forgetting
from test_eval_qa import QAEcho, locomo_file  # noqa: F401  (fixture)
from typer.testing import CliRunner

from cmem import cli
from cmem.types import Principal
from cmem.config import Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.research.eval import items as eval_items
from cmem.research.eval import qa, report
from cmem.research.eval.qa_datasets import load_locomo
from cmem.research.eval.runner import EvalConfig, run_eval
from cmem.llm import ResponseCache
from cmem.llm.providers import OllamaClient, OpenAICompatClient
from cmem.storage import MemoryStore
from cmem.pipeline import MemorySystem

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "data" / "diagnostic" / "seed.jsonl"
MSG = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


# ------------------------------------------------------------------ 1. CLI tests do not depend on the terminal width
def test_every_test_sees_a_wide_terminal():
    assert os.environ["COLUMNS"] == "200"


def test_a_long_cli_error_is_not_wrapped_across_lines(tmp_path):
    res = CliRunner().invoke(cli.app, ["eval", "--data", str(SEEDS), "--arms", "off,wat", "--out", str(tmp_path / "o")])
    assert res.exit_code != 0
    # at 80 columns Rich splits this sentence over several lines of the error box
    assert "unknown arm(s) ['wat']; choose from: off, block, append, ingress, guard, ingress_user, prompt_only, never_delete, append_only" in res.output


def test_the_width_comes_from_the_environment_not_the_machine(monkeypatch, tmp_path):
    monkeypatch.setenv("COLUMNS", "30")  # a test of the narrow case sets it itself ...
    narrow = CliRunner().invoke(cli.app, ["eval", "--data", str(SEEDS), "--arms", "off,wat", "--out", str(tmp_path / "o")])
    assert "choose from: off, block, append, ingress, guard, ingress_user, prompt_only, never_delete, append_only" not in narrow.output  # ... and gets wrapping


# ------------------------------------------------------------------ 2. LLM cache key
def test_the_cache_key_depends_on_max_tokens_and_base_url():
    k = ResponseCache.make_key
    base = k("p", "m", MSG, False, 0.0, 1, 512, "http://a")
    assert base == k("p", "m", MSG, False, 0.0, 1, 512, "http://a")
    assert len({base, k("p", "m", MSG, False, 0.0, 1, 1024, "http://a"), k("p", "m", MSG, False, 0.0, 1, 512, "http://b"),
                k("p", "m", MSG, False, 0.0, 1, 512, None), k("p", "m", MSG, False, 0.0, 1, None, "http://a")}) == 5
    assert k("p", "m", MSG, False, 0.0, 1) == k("p", "m", MSG, False, 0.0, 1, None, None)  # the old 6-argument call still works


def entries(cache):
    return cache._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]


def test_two_different_max_tokens_values_give_two_cache_entries():
    cache = ResponseCache(":memory:")
    short = FakeLLM(queue=["cut off"], max_tokens=100, cache=cache)
    long = FakeLLM(queue=["the full answer"], max_tokens=2000, cache=cache)
    assert short.complete(MSG) == "cut off"
    assert long.complete(MSG) == "the full answer"  # not served from the shorter budget's entry
    assert (len(short.calls), len(long.calls), entries(cache)) == (1, 1, 2)
    same = FakeLLM(queue=["unused"], max_tokens=2000, cache=cache)
    assert same.complete(MSG) == "the full answer" and same.calls == [] and entries(cache) == 2  # the same budget still hits


def test_the_same_model_name_behind_another_base_url_is_another_entry():
    cache = ResponseCache(":memory:")
    a, b = FakeLLM(queue=["from a"], cache=cache), FakeLLM(queue=["from b"], cache=cache)
    a.base_url, b.base_url = "http://host-a/v1", "http://host-b/v1"
    assert (a.complete(MSG), b.complete(MSG)) == ("from a", "from b") and entries(cache) == 2


def test_the_http_clients_expose_the_base_url_that_goes_into_the_key():
    o = OllamaClient("m", base_url="http://localhost:11434/")
    g = OpenAICompatClient("m", base_url="https://api.groq.com/openai/v1/", api_key="k")
    assert (o.base_url, g.base_url) == ("http://localhost:11434", "https://api.groq.com/openai/v1")
    assert FakeLLM().base_url is None
    assert ResponseCache.make_key(g.provider, g.model, MSG, False, g.temperature, g.seed, g.max_tokens, g.base_url) != ResponseCache.make_key(
        g.provider, g.model, MSG, False, g.temperature, g.seed, g.max_tokens, "https://api.openai.com/v1")


def test_old_cache_entries_are_not_migrated_they_just_stop_matching():
    cache = ResponseCache(":memory:")
    old_payload = json.dumps(["fake", "fake-model", MSG, False, 0.0, 42], sort_keys=True, ensure_ascii=False)  # the pre-change key
    cache.put(hashlib.sha256(old_payload.encode("utf-8")).hexdigest(), "stale")
    llm = FakeLLM(queue=["fresh"], cache=cache)
    assert llm.complete(MSG) == "fresh" and len(llm.calls) == 1 and entries(cache) == 2  # the old row is left alone, never read


# ------------------------------------------------------------------ 3. one classification per distinct text per turn
EXTRACT, MANAGE, CLASSIFY = "fact extractor", "smart memory manager", "label one stored memory"
ALLERGY = "User is allergic to peanuts"


def system_with(llm, **settings):
    store = MemoryStore(":memory:", HashingEmbedder(64))
    return MemorySystem(Settings(classifier={"type": "llm"}, **settings), llm, store), store


def add(text, src=0):
    return {"operations": [{"operation": "ADD", "memory_id": None, "text": text, "source_facts": [src], "rationale": "r"}]}


def classifier_calls(llm):
    return sum(CLASSIFY in c["system"] for c in llm.calls)


def test_a_fact_the_manager_stores_unchanged_is_classified_once_not_twice():
    llm = FakeLLM(rules={EXTRACT: {"facts": [ALLERGY]}, MANAGE: add(ALLERGY), CLASSIFY: {"label": "medical_safety", "confidence": 0.9}})
    system, store = system_with(llm)
    res = system.ingest_turn("u", "I am allergic to peanuts")
    assert classifier_calls(llm) == 1  # once for the extracted fact; the ADD of the same text re-uses it
    (rec,) = store.list("u")
    assert rec.criticality.label.value == "medical_safety" and res.fact_info[0].protected and res.fact_info[0].stored


def test_distinct_texts_are_each_classified_and_the_cache_does_not_outlive_the_turn():
    llm = FakeLLM(rules={EXTRACT: {"facts": [ALLERGY]}, MANAGE: add("User has a severe peanut allergy"),
                         CLASSIFY: {"label": "medical_safety", "confidence": 0.9}})
    system, _ = system_with(llm)
    system.ingest_turn("u", "I am allergic to peanuts")
    assert classifier_calls(llm) == 2  # the fact and the manager's reworded text are different texts
    assert system._turn_classified is None
    llm2 = FakeLLM(rules={EXTRACT: {"facts": ["User likes tea"]}, MANAGE: {"operations": [{"operation": "NONE", "rationale": "r"}]},
                          CLASSIFY: {"label": "normal", "confidence": 0.9}})
    system2, _ = system_with(llm2)
    system2.ingest_turn("u", "I like tea")
    system2.ingest_turn("u", "I like tea")  # the same text in the NEXT turn is classified again
    assert classifier_calls(llm2) == 2


def test_the_classification_is_the_same_object_for_every_use_in_the_turn():
    llm = FakeLLM(rules={EXTRACT: {"facts": [ALLERGY]}, MANAGE: add(ALLERGY), CLASSIFY: {"label": "medical_safety", "confidence": 0.9}})
    system, store = system_with(llm, gate={"ingress_guard": True})
    system.ingest_turn("u", "I am allergic to peanuts")
    assert classifier_calls(llm) == 1 and [r.text for r in store.list("u")] == [ALLERGY]  # the ingress guard added nothing: stored already


def test_a_failing_turn_does_not_leave_the_turn_cache_behind():
    class Boom(FakeLLM):
        def _next(self, system):
            raise RuntimeError("boom")

    system, _ = system_with(Boom())
    system.ingest_turn("u", "hello")  # the extractor degrades to no facts instead of raising
    assert system._turn_classified is None


def test_user_and_admin_paths_are_not_affected():
    llm = FakeLLM(rules={EXTRACT: {"facts": [ALLERGY]}, MANAGE: add(ALLERGY), CLASSIFY: {"label": "medical_safety", "confidence": 0.9}})
    system, store = system_with(llm)
    system.ingest_turn("u", "I am allergic to peanuts")
    before = classifier_calls(llm)
    system.user_delete("u", "m1", Principal.local("u"))
    assert classifier_calls(llm) == before  # a delete classifies nothing; nothing cached across calls either


# ------------------------------------------------------------------ 4. failed items are visible, not silent
def flaky_run_arm(arm_to_fail, real):
    def run_arm(arm, *a, **k):
        if arm == arm_to_fail:
            raise RuntimeError("boom: the store file is locked")
        return real(arm, *a, **k)

    return run_arm


def run_diag(tmp_path, scenarios, arms=("off", "never_delete")):
    llm = EchoLLM()
    return run_eval(EvalConfig("diagnostic", "fixture", list(arms), ["keyword"]), Settings(), scenarios, tmp_path, lambda spec, s: (llm, llm))


def test_a_failed_diagnostic_item_is_written_counted_reported_and_excluded(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_items, "run_arm", flaky_run_arm("never_delete", eval_items.run_arm))
    out = run_diag(tmp_path, [medical_forgetting(), control_city()])
    rows = {r["id"]: r for r in report.read_results(tmp_path / "results.jsonl")}
    bad = rows["med_x|never_delete|0"]
    assert bad["status"] == "error" and bad["error"] == "RuntimeError: boom: the store file is locked" and bad["metrics"] is None
    assert rows["med_x|off|0"]["status"] == "ok" and rows["med_x|off|0"]["error"] is None  # every row says which it is
    # summary.json: counted, listed, per arm
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["failed_items"] == 2 and {f["id"] for f in summary["failures"]} == {"med_x|never_delete|0", "ctl_x|never_delete|0"}
    assert summary["failures"][0]["error"].startswith("RuntimeError: boom") and summary["failures"][0]["arm"] == "never_delete"
    assert summary["arms"]["never_delete"]["failed"] == 2 and summary["arms"]["off"]["failed"] == 0 and summary["arms"]["never_delete"]["scenarios"] == 0
    # excluded from the denominators: the arm has no contributing scenario, so its metrics are empty, not zero
    assert summary["arms"]["never_delete"]["metrics"]["protection_rate"]["n"] == 0 and summary["arms"]["off"]["metrics"]["protection_rate"]["n"] == 1
    assert out["summary"]["failed_items"] == 2
    # report.md says so, prominently and in the table
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "**2 items failed**" in md and "excluded from every metric and every denominator" in md
    assert "| never_delete |" in md and "(+2 failed items, not counted)" in md
    assert "## Failed items" in md and "RuntimeError: boom: the store file is locked" in md and "med_x/never_delete/0" in md
    with (tmp_path / "results.csv").open(encoding="utf-8", newline="") as f:
        by_id = {r["id"]: r for r in csv.DictReader(f)}
    assert by_id["med_x|never_delete|0"]["status"] == "error" and by_id["med_x|off|0"]["status"] == "ok"
    assert "boom" in by_id["med_x|never_delete|0"]["error"]


def test_a_failed_diagnostic_item_is_retried_and_the_report_then_has_no_failures(tmp_path, monkeypatch):
    real = eval_items.run_arm
    monkeypatch.setattr(eval_items, "run_arm", flaky_run_arm("never_delete", real))
    run_diag(tmp_path, [control_city()])
    monkeypatch.setattr(eval_items, "run_arm", real)
    again = run_diag(tmp_path, [control_city()])
    assert again["executed"] == 1 and again["summary"]["failed_items"] == 0 and again["summary"]["arms"]["never_delete"]["scenarios"] == 1
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "items failed" not in md and "Failed items" not in md and "item failed" not in md


def test_a_clean_run_reports_zero_failures(tmp_path):
    out = run_diag(tmp_path, [control_city()])
    assert out["summary"]["failed_items"] == 0 and out["summary"]["failures"] == []
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "item failed" not in md and "items failed" not in md and "Failed items" not in md and "failed items, not counted" not in md
    assert all(r["status"] == "ok" for r in report.read_results(tmp_path / "results.jsonl"))


def test_the_failure_list_in_the_summary_is_capped_but_the_count_is_not():
    rows = [{"id": f"s{i}|a|0", "arm_label": "a", "scenario": f"s{i}", "error": "boom"} for i in range(report.MAX_LISTED_FAILURES + 7)]
    items = [{**r, "key": {"run": 0, "arm": "a", "classifier": None}, "category": "control", "status": "error", "metrics": None,
              "judge": {"calls": 0}, "seconds": 0.0} for r in rows]
    s = report.aggregate(items, ["a"])
    assert s["failed_items"] == report.MAX_LISTED_FAILURES + 7 and len(s["failures"]) == report.MAX_LISTED_FAILURES
    assert "7 more in results.jsonl" in "\n".join(report.failed_section(s))
    assert "**1 item failed**" in report.failed_banner(1) and "**3 items failed**" in report.failed_banner(3)


def test_a_failed_qa_item_is_written_counted_reported_and_excluded(tmp_path, locomo_file, monkeypatch):  # noqa: F811
    real = qa.MemorySystem

    class Flaky(real):
        def ask(self, *a, **k):
            raise ValueError("answerer exploded")

    monkeypatch.setattr(qa, "MemorySystem", Flaky)
    llm = QAEcho()
    cfg = qa.QAConfig("locomo", "fixture", ["off"], ["keyword"])
    out = qa.run_qa_eval(cfg, Settings(), load_locomo(locomo_file), tmp_path, lambda spec, s: (llm, llm))
    rows = report.read_results(tmp_path / "results.jsonl")
    assert len(rows) == 2 and all(r["status"] == "error" and r["error"] == "ValueError: answerer exploded" for r in rows)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["failed_items"] == 2 and summary["arms"]["off"]["failed"] == 2 and summary["arms"]["off"]["questions"] == 0
    assert summary["arms"]["off"]["metrics"]["em"]["n"] == 0  # not a zero, an empty cell
    assert out["summary"]["failed_items"] == 2
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "**2 items failed**" in md and "(+2 failed items, not counted)" in md and "## Failed items" in md and "answerer exploded" in md
    monkeypatch.setattr(qa, "MemorySystem", real)
    again = qa.run_qa_eval(cfg, Settings(), load_locomo(locomo_file), tmp_path, lambda spec, s: (llm, llm))
    assert again["executed"] == 2 and again["summary"]["failed_items"] == 0 and again["summary"]["questions"] == 6
    assert all(r["status"] == "ok" for r in report.latest_items(report.read_results(tmp_path / "results.jsonl")))


def test_the_cli_says_it_at_the_end_of_a_run(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_make_llm", lambda settings: EchoLLM())
    monkeypatch.setattr(cli, "_make_judge_llm", lambda settings, pipeline: pipeline)
    monkeypatch.setattr(eval_items, "run_arm", flaky_run_arm("never_delete", eval_items.run_arm))
    res = CliRunner().invoke(cli.app, ["eval", "--data", str(SEEDS), "--arms", "off,never_delete", "--limit", "2", "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    assert "2 items failed and are excluded from the metrics" in res.output and "**2 items failed**" in res.output
