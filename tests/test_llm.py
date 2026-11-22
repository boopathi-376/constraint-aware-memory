import httpx
import pytest
from fakes import FakeLLM
from pydantic import BaseModel

from cmem.config import LLMConfig
from cmem.llm import (
    LLMError,
    LLMOutputError,
    OllamaClient,
    OpenAICompatClient,
    ResponseCache,
    build_llm,
    extract_json,
)


class Out(BaseModel):
    answer: str
    n: int = 0


MSG = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


# ---- extract_json
@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('  \n{"a": 1}\n ', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('```\n{"a": 1}\n```', {"a": 1}),
        ('Sure! Here you go:\n```json\n{"a": [1, 2]}\n```\nHope it helps', {"a": [1, 2]}),
        ('The answer is {"a": "x}y"} as requested.', {"a": "x}y"}),
        ("{not json} then {\"a\": 2}", {"a": 2}),
        ('[1, 2, 3]', [1, 2, 3]),
        ('{"a": {"b": {"c": 1}}} trailing', {"a": {"b": {"c": 1}}}),
    ],
)
def test_extract_json_ok(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "no json here", "{broken", "42", '"str"'])
def test_extract_json_errors(text):
    with pytest.raises(LLMOutputError):
        extract_json(text)


# ---- cache
def test_cache_hit_avoids_second_call():
    llm = FakeLLM(queue=["first", "second"], cache=ResponseCache(":memory:"))
    assert llm.complete(MSG) == "first"
    assert llm.complete(MSG) == "first"
    assert len(llm.calls) == 1
    assert llm.stats["cache_hits"] == 1
    # different json flag -> different key
    assert llm.complete(MSG, json_mode=True) == "second"


def test_cache_key_depends_on_all_inputs():
    k = ResponseCache.make_key
    base = k("p", "m", MSG, False, 0.0, 1)
    assert base == k("p", "m", MSG, False, 0.0, 1)
    assert len({base, k("q", "m", MSG, False, 0.0, 1), k("p", "n", MSG, False, 0.0, 1),
                k("p", "m", MSG[:1], False, 0.0, 1), k("p", "m", MSG, True, 0.0, 1),
                k("p", "m", MSG, False, 0.5, 1), k("p", "m", MSG, False, 0.0, 2)}) == 7


def test_cache_persists_on_disk(tmp_path):
    p = tmp_path / "c.sqlite"
    c = ResponseCache(p)
    c.put("k", "v")
    c.close()
    assert ResponseCache(p).get("k") == "v"


# ---- retries
def test_retry_on_transient_exception():
    delays = []
    llm = FakeLLM(queue=[ConnectionError("boom"), TimeoutError("slow"), "ok"],
                  max_retries=3, retry_backoff_s=1.0, sleep=delays.append)
    assert llm.complete(MSG) == "ok"
    assert delays == [1.0, 2.0]
    assert llm.stats["retries"] == 2


def test_gives_up_after_max_retries():
    llm = FakeLLM(queue=[ConnectionError("x")] * 5, max_retries=2)
    with pytest.raises(LLMError, match="3 attempts"):
        llm.complete(MSG)
    assert len(llm.calls) == 3


def test_no_retry_on_llm_error():
    llm = FakeLLM(queue=[LLMError("bad request"), "never"], max_retries=3)
    with pytest.raises(LLMError, match="bad request"):
        llm.complete(MSG)
    assert len(llm.calls) == 1


# ---- complete_json
def test_complete_json_valid():
    llm = FakeLLM(rules={"sys": '```json\n{"answer": "yes", "n": 2}\n```'})
    out = llm.complete_json("sys", "q", Out)
    assert out == Out(answer="yes", n=2)
    assert llm.calls[0]["json_mode"] is True


def test_complete_json_repairs_once():
    llm = FakeLLM(queue=['{"wrong": 1}', {"answer": "fixed"}])
    out = llm.complete_json("sys", "q", Out)
    assert out.answer == "fixed"
    assert len(llm.calls) == 2
    repair = llm.calls[1]["messages"]
    assert repair[-2]["role"] == "assistant" and repair[-2]["content"] == '{"wrong": 1}'
    assert "answer" in repair[-1]["content"]  # validation error is sent back


def test_complete_json_repairs_on_non_json():
    llm = FakeLLM(queue=["not json at all", {"answer": "ok"}])
    assert llm.complete_json("sys", "q", Out).answer == "ok"


def test_complete_json_fails_after_repair_budget():
    llm = FakeLLM(queue=["junk", "junk", "junk"])
    with pytest.raises(LLMOutputError):
        llm.complete_json("sys", "q", Out, repair_attempts=1)
    assert len(llm.calls) == 2
    llm = FakeLLM(queue=["junk", "junk"])
    with pytest.raises(LLMOutputError):
        llm.complete_json("sys", "q", Out, repair_attempts=0)
    assert len(llm.calls) == 1


# ---- FakeLLM rules
def test_fake_rules_match_system_substring_and_record():
    llm = FakeLLM(rules={"extract": '{"a": 1}', "manage": ["one", "two"]}, queue=["q"])
    assert llm.complete([{"role": "system", "content": "You extract facts"}, {"role": "user", "content": "u"}]) == '{"a": 1}'
    sys_m = [{"role": "system", "content": "You manage memory"}, {"role": "user", "content": "u"}]
    assert [llm.complete(sys_m), llm.complete(sys_m)] == ["one", "two"]
    assert llm.calls[0]["user"] == "u"


# ---- providers via mock transport
def _client(cls, handler, **kw):
    c = cls("m", max_retries=0, **kw)
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def test_ollama_request_and_parse():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["body"] = __import__("json").loads(req.content)
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    c = _client(OllamaClient, handler, temperature=0.0, seed=7)
    assert c.complete(MSG, json_mode=True) == '{"ok": true}'
    assert seen["url"].endswith("/api/chat")
    b = seen["body"]
    assert b["stream"] is False and b["format"] == "json"
    assert b["options"]["temperature"] == 0.0 and b["options"]["seed"] == 7


def test_ollama_404_mentions_pull():
    c = _client(OllamaClient, lambda r: httpx.Response(404, text="model not found"))
    with pytest.raises(LLMError, match="ollama pull m"):
        c.complete(MSG)


def test_openai_auth_and_response_format_fallback():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = __import__("json").loads(req.content)
        calls.append((req.headers.get("authorization"), "response_format" in body))
        if "response_format" in body:
            return httpx.Response(400, text="response_format unsupported")
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    c = _client(OpenAICompatClient, handler, api_key="sk-x", base_url="http://x/v1")
    assert c.complete(MSG, json_mode=True) == "{}"
    assert calls == [("Bearer sk-x", True), ("Bearer sk-x", False)]


def test_openai_5xx_is_retried_4xx_is_not():
    n = {"c": 0}

    def flaky(req):
        n["c"] += 1
        return httpx.Response(503) if n["c"] < 2 else httpx.Response(
            200, json={"choices": [{"message": {"content": "hi"}}]})

    c = OpenAICompatClient("m", max_retries=2, sleep=lambda s: None)
    c._http = httpx.Client(transport=httpx.MockTransport(flaky))
    assert c.complete(MSG) == "hi" and n["c"] == 2

    c = _client(OpenAICompatClient, lambda r: httpx.Response(401, text="bad key"))
    with pytest.raises(LLMError, match="401"):
        c.complete(MSG)


# ---- build_llm
def test_build_llm_reads_key_from_named_env_var():
    cfg = LLMConfig(provider="openai_compat", model="gpt", base_url="http://x/v1",
                    api_key_env="MY_KEY", cache_enabled=False)
    llm = build_llm(cfg, environ={"MY_KEY": "secret"})
    assert isinstance(llm, OpenAICompatClient) and llm._api_key == "secret"
    assert llm.cache is None


def test_build_llm_ollama(tmp_path):
    cfg = LLMConfig(cache_path=str(tmp_path / "cache.sqlite"))
    llm = build_llm(cfg, environ={})
    assert isinstance(llm, OllamaClient) and llm.cache is not None
