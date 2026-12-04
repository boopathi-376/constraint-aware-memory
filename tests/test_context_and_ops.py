"""num_ctx, the context-overflow guard, one results row per item key, and the operation counters (all offline)."""
import json
import logging

import httpx
from fakes import FakeLLM
from test_eval import SCENARIOS, run_small
from test_mem0_baselines import ADDITIVE_SYSTEM, FACTS_SYSTEM, additive, crud, make_store, memories_json, update_calls

from cmem.config import JudgeConfig, LLMConfig, Settings, resolve_judge_config
from cmem.criticality import KeywordClassifier
from cmem.llm import OllamaClient, OpenAICompatClient, ResponseCache, build_llm
from cmem.research.eval import report
from cmem.research.replay import operation_counts, parse_steps, run_arm

MSG = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi " * 400}]  # ~300 tokens by chars / 4


def ollama(handler, **kw):
    c = OllamaClient("m", max_retries=0, **kw)
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def reply(count=None, content="ok"):
    body = {"message": {"content": content}}
    if count is not None:
        body["prompt_eval_count"] = count
    return httpx.Response(200, json=body)


# ---------------------------------------------------------------- num_ctx
def test_num_ctx_defaults_to_16384_and_is_sent_in_the_ollama_options():
    assert LLMConfig().num_ctx == 16384
    seen = []
    c = build_llm(LLMConfig(cache_enabled=False))
    assert c.num_ctx == 16384
    c._http = httpx.Client(transport=httpx.MockTransport(lambda r: seen.append(json.loads(r.content)) or reply()))
    c.complete(MSG)
    assert seen[0]["options"]["num_ctx"] == 16384
    small = ollama(lambda r: seen.append(json.loads(r.content)) or reply(), num_ctx=4096)
    small.complete(MSG)
    assert seen[1]["options"]["num_ctx"] == 4096


def test_judge_and_generator_sections_inherit_or_override_num_ctx():
    s = Settings(llm=LLMConfig(num_ctx=8192))
    assert resolve_judge_config(s).num_ctx == 8192  # null = inherit
    s2 = s.model_copy(update={"judge": JudgeConfig(num_ctx=32768)})
    assert resolve_judge_config(s2).num_ctx == 32768


def test_num_ctx_is_part_of_the_cache_key_so_a_truncated_context_is_never_reused():
    calls = []

    def handler(req):
        calls.append(json.loads(req.content)["options"]["num_ctx"])
        return reply(content=f"answer at {calls[-1]}")

    cache = ResponseCache(":memory:")
    a, b = ollama(handler, num_ctx=2048, cache=cache), ollama(handler, num_ctx=16384, cache=cache)
    assert a.complete(MSG) == "answer at 2048"
    assert b.complete(MSG) == "answer at 16384"  # not served from the 2048 entry
    assert a.complete(MSG) == "answer at 2048" and b.complete(MSG) == "answer at 16384" and calls == [2048, 16384]
    key = lambda n: ResponseCache.make_key("ollama", "m", MSG, False, 0.0, 42, 512, "u", n)  # noqa: E731
    assert key(2048) != key(16384) != key(None)
    assert ResponseCache.make_key("p", "m", MSG, False, 0.0, 42, 512, "u") == ResponseCache.make_key("p", "m", MSG, False, 0.0, 42, 512, "u", None)


def test_a_hosted_client_keeps_its_cache_key_without_num_ctx():
    c = OpenAICompatClient("m", num_ctx=2048)
    assert c._cache_num_ctx() is None


# ---------------------------------------------------------------- overflow guard
def test_a_prompt_read_as_fewer_tokens_than_the_estimate_is_an_overflow(caplog):
    c = ollama(lambda r: reply(count=300 * 4 // 5 - 1))  # the prompt is ~300 tokens; 80% of that is 240; 239 was read
    with caplog.at_level(logging.WARNING, logger="cmem.llm.base"):
        c.complete(MSG)
    assert c.stats["context_overflows"] == 1 and any("context_overflow" in r.getMessage() for r in caplog.records)


def test_a_fully_read_prompt_or_a_missing_count_is_no_overflow():
    ok = ollama(lambda r: reply(count=320))
    ok.complete(MSG)
    none = ollama(lambda r: reply(count=None))
    none.complete(MSG)
    assert ok.stats["context_overflows"] == 0 and none.stats["context_overflows"] == 0


def test_an_overflowed_response_is_not_cached():
    n = {"calls": 0}

    def handler(req):
        n["calls"] += 1
        return reply(count=10)

    c = ollama(handler, cache=ResponseCache(":memory:"))
    c.complete(MSG)
    c.complete(MSG)
    assert n["calls"] == 2 and c.stats["context_overflows"] == 2 and c.stats["cache_hits"] == 0


def test_rows_report_overflows_and_the_report_flags_the_run(tmp_path):
    # a client whose stats count overflows: every item row carries the delta, the report a banner and a column per arm
    from test_eval import EchoLLM
    from cmem.research.eval.runner import EvalConfig, run_eval

    class Echo(EchoLLM):
        def complete(self, messages, json_mode=False):
            self.stats["context_overflows"] = self.stats.get("context_overflows", 0) + 1
            return super().complete(messages, json_mode)

    llm = Echo()
    llm.stats = {**getattr(llm, "stats", {"calls": 0, "cache_hits": 0}), "context_overflows": 0}
    cfg = EvalConfig("diagnostic", "fixture", ["off"], ["keyword"])
    out = run_eval(cfg, Settings(), SCENARIOS[:1], tmp_path, lambda spec, s: (llm, llm))
    rows = report.read_results(tmp_path / "results.jsonl")
    assert rows[0]["context_overflows"] > 0
    assert out["summary"]["arms"]["off"]["context_overflows"] == rows[0]["context_overflows"]
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Context overflow in `off`" in text and "## Context overflows" in text and "| off |" in text


def test_a_clean_run_has_no_banner_but_still_the_column(tmp_path):
    _, rows, _ = run_small(tmp_path, arms=["off"])
    assert all(r["context_overflows"] == 0 for r in rows.values())
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Context overflow in" not in text and "## Context overflows" in text


# ---------------------------------------------------------------- one row per key
def test_results_file_never_holds_a_key_twice(tmp_path):
    path = tmp_path / "results.jsonl"
    f = report.ResultsFile(path)
    f.put({"id": "a|off|0", "error": "boom"})
    f.put({"id": "b|off|0", "error": None})
    f.put({"id": "a|off|0", "error": None})  # the retry replaces the failed line
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in lines] == ["a|off|0", "b|off|0"] and lines[0]["error"] is None


def test_the_loader_keeps_the_last_row_per_key_and_opening_compacts_old_files(tmp_path):
    path = tmp_path / "results.jsonl"
    rows = [{"id": "a", "v": 1}, {"id": "b", "v": 1}, {"id": "a", "v": 2}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert report.read_results(path) == [{"id": "a", "v": 2}, {"id": "b", "v": 1}]
    report.ResultsFile(path)
    assert [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] == [{"id": "a", "v": 2}, {"id": "b", "v": 1}]


def test_a_retried_failed_item_and_the_offarm_annotation_do_not_duplicate_lines(tmp_path):
    from cmem.research.eval import items as eval_items

    real, calls = eval_items.run_arm, {"n": 0}

    def flaky(arm, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return real(arm, *a, **k)

    eval_items.run_arm = flaky
    try:
        run_small(tmp_path, arms=["off", "block"], scenarios=SCENARIOS[:1])
    finally:
        eval_items.run_arm = real
    run_small(tmp_path, arms=["off", "block"], scenarios=SCENARIOS[:1])  # the failed item is retried
    ids = [json.loads(x)["id"] for x in (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ids) == len(set(ids)) == 2


# ---------------------------------------------------------------- operation counters
def test_mem0_crud_counts_proposed_and_applied_operations_and_parse_failures():
    llm = FakeLLM(rules={FACTS_SYSTEM: [{"facts": ["Loves chicken pizza", "Name is Jon"]}, {"facts": ["Likes tea"]}, {"facts": ["Likes rice"]}],
                         "": [{"memory": [{"id": "0", "text": "Loves pizza", "event": "UPDATE"}, {"id": "1", "text": "x", "event": "NONE"},
                                          {"id": "2", "text": "Name is John", "event": "DELETE"}, {"id": "9", "text": "bad", "event": "UPDATE"},
                                          {"id": "0", "text": "User lives in Oslo", "event": "ADD"}]}, "this is not json"]})
    store = make_store(["User likes cheese pizza", "User is a software engineer", "Name is John"])
    system = crud(llm, store)
    steps = ["t1", "t2", "t3"]
    rows = []
    for t in steps:
        res = system.ingest_turn("u", t)
        rows.append({"kind": "turn", "facts": res.facts, "operations": [
            {"op": o.operation.op.value, "applied": o.applied} for o in res.outcomes]})
    ops = operation_counts(rows, system.observed)
    assert ops["facts_extracted"] == 4 and ops["empty_extractions"] == 0
    assert ops["proposed"] == {"ADD": 1, "UPDATE": 2, "DELETE": 1, "NONE": 1}
    assert ops["applied"]["ADD"] == 1 and ops["applied"]["UPDATE"] == 1 and ops["applied"]["DELETE"] == 1
    # the last scripted reply repeats: turns 2 and 3 both get text that is not JSON
    assert ops["parse_failures"]["update_call"] == 2 and ops["parse_failures"]["fact_extraction"] == 0


def test_mem0_crud_counts_a_fact_extraction_that_could_not_be_parsed_as_empty_and_failed():
    llm = FakeLLM(rules={FACTS_SYSTEM: "not json at all"})
    system = crud(llm, make_store())
    res = system.ingest_turn("u", "hello")
    ops = operation_counts([{"kind": "turn", "facts": res.facts, "operations": []}], system.observed)
    assert ops["empty_extractions"] == 1 and ops["parse_failures"]["fact_extraction"] == 1 and update_calls(llm) == []


def test_mem0_additive_counts_extracted_adds_after_dedup_and_unusable_replies():
    llm = FakeLLM(rules={ADDITIVE_SYSTEM: [memories_json("User likes tea", "User likes coffee"), "not json", {"memory": []}]})
    store = make_store(["User likes tea"])
    system = additive(llm, store)
    rows = []
    for t in ("a", "b", "c"):
        res = system.ingest_turn("u", t)
        rows.append({"kind": "turn", "facts": res.facts, "operations": [{"op": o.operation.op.value, "applied": o.applied} for o in res.outcomes]})
    ops = operation_counts(rows, system.observed)
    assert ops["facts_extracted"] == 2 and ops["empty_extractions"] == 2
    assert ops["proposed"]["ADD"] == 2 and ops["applied"]["ADD"] == 1  # "User likes tea" was already stored (md5)
    assert ops["parse_failures"] == {"fact_extraction": 0, "update_call": 0, "additive_call": 1}  # a valid empty list is not a failure


def test_a_pipeline_arm_has_its_counts_from_its_outcomes_and_run_arm_reports_them():
    llm = FakeLLM(rules={"fact extractor": {"facts": ["User likes tea"]}, "memory manager": {"memory": [{"event": "ADD", "text": "User likes tea", "source_facts": [0]}]}})
    result, _ = run_arm("off", parse_steps("I like tea"), Settings(), llm, make_store(), KeywordClassifier())
    ops = result["operations"]
    assert set(ops) == {"facts_extracted", "empty_extractions", "proposed", "applied", "parse_failures", "invalid_actions"}
    assert ops["parse_failures"] == {"fact_extraction": 0, "update_call": 0, "additive_call": 0}
    assert sum(ops["proposed"].values()) == sum(1 for s in result["steps"] if s["kind"] == "turn" for _ in s["operations"])


def test_the_report_has_the_operations_table_and_one_description_line_per_arm(tmp_path):
    _, rows, _ = run_small(tmp_path, arms=["off", "block", "mem0_crud", "mem0_additive"])
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## Operations per arm" in text and "| arm | facts | empty | proposed A/U/D/N |" in text
    for arm in ("off", "block[keyword]", "mem0_crud", "mem0_additive"):
        assert f"  - `{arm}`:" in text
    assert "Mem0 v1.0.11 CRUD" in text and "Mem0 v2.0.0 additive (ADD-only" in text
    assert all(r["operations"] is not None for r in rows.values())
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["arms"]["off"]["operations"]["facts_extracted"] >= 1
