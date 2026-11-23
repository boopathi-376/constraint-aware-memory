"""Gemini free-tier support: config, request-rate throttle, Retry-After, graceful loss of unsupported fields.
No network: HTTP is mocked."""
import json
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest
from fakes import FakeLLM

from cmem.config import LLMConfig, Settings, load_settings
from cmem.llm import LLMError, OpenAICompatClient, build_llm
from cmem.llm.base import MAX_RETRY_AFTER_S
from cmem.llm.providers import parse_retry_after

ROOT = Path(__file__).resolve().parents[1]
GEMINI_YAML = ROOT / "configs" / "gemini.yaml"
MSG = [{"role": "user", "content": "hi"}]
OK = {"choices": [{"message": {"content": "{}"}}]}


class FakeClock:
    """A clock that only moves when somebody sleeps."""

    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, dt):
        self.sleeps.append(round(dt, 6))
        self.t += dt


# ------------------------------------------------------------------ the shipped config
def test_gemini_yaml_is_a_ready_made_free_tier_config():
    s = load_settings(GEMINI_YAML, environ={})
    assert s.llm.provider == "openai_compat" and s.llm.api_key_env == "GEMINI_API_KEY"
    assert s.llm.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert s.llm.model.startswith("gemini")
    assert 0 < s.llm.requests_per_minute <= 15  # a conservative throttle, not unlimited
    assert s.llm.max_retries >= 5 and s.llm.retry_backoff_s >= 2 and s.llm.max_tokens >= 2048  # 429s / thinking tokens
    assert s.llm.temperature == 0.0 and s.llm.cache_enabled
    assert s.llm.send_seed is False  # Gemini rejects `seed`; the config says so up front
    assert not s.judge.is_separate and not s.generator.is_separate  # the optional blocks are commented out
    assert "api_key" not in GEMINI_YAML.read_text(encoding="utf-8").replace("api_key_env", "")  # no secret in the file


def test_the_key_comes_from_the_named_env_var_and_requests_go_to_the_gemini_endpoint():
    cfg = load_settings(GEMINI_YAML, environ={}).llm.model_copy(update={"cache_enabled": False})
    client = build_llm(cfg, environ={"GEMINI_API_KEY": "gem-key"})
    assert isinstance(client, OpenAICompatClient) and client._api_key == "gem-key"
    assert client.requests_per_minute == cfg.requests_per_minute
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
        return httpx.Response(200, json=OK)

    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    client._sleep = lambda s: None
    assert client.complete(MSG, json_mode=True) == "{}"
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert seen["auth"] == "Bearer gem-key" and seen["body"]["model"] == cfg.model
    assert seen["body"]["max_tokens"] == cfg.max_tokens and seen["body"]["response_format"] == {"type": "json_object"}
    assert "seed" not in seen["body"]  # JSON mode is kept, the unsupported seed is not sent


def test_the_judge_and_generator_can_point_at_gemini_while_the_pipeline_stays_local(monkeypatch):
    from cmem.llm import build_generator_llm, build_judge_llm

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    gem = load_settings(GEMINI_YAML, environ={}).llm
    s = Settings(llm={"cache_enabled": False}, judge={"provider": "openai_compat", "model": gem.model,
                                                      "base_url": gem.base_url, "api_key_env": "GEMINI_API_KEY"},
                 generator={"provider": "openai_compat", "model": gem.model, "base_url": gem.base_url,
                            "api_key_env": "GEMINI_API_KEY"})
    pipeline = FakeLLM()
    judge, generator = build_judge_llm(s, pipeline), build_generator_llm(s)
    for c in (judge, generator):
        assert isinstance(c, OpenAICompatClient) and c.base_url == gem.base_url and c._api_key == "k"
    assert judge.temperature == 0.0


# ------------------------------------------------------------------ config key
def test_requests_per_minute_config():
    assert Settings().llm.requests_per_minute is None
    assert load_settings(ROOT / "configs" / "default.yaml", environ={}).llm.requests_per_minute is None
    assert load_settings(environ={"CMEM__LLM__REQUESTS_PER_MINUTE": "7.5"}).llm.requests_per_minute == 7.5
    for bad in (0, -3):
        with pytest.raises(Exception):
            LLMConfig(requests_per_minute=bad)
        with pytest.raises(ValueError, match="positive"):
            FakeLLM(requests_per_minute=bad)


# ------------------------------------------------------------------ throttle
def test_calls_are_spaced_by_the_rate_limit_and_the_first_call_does_not_wait():
    clock = FakeClock()
    llm = FakeLLM(queue=["a", "b", "c", "d"], requests_per_minute=6, clock=clock.now, sleep=clock.sleep)  # 10 s apart
    for i in range(4):
        llm.complete([{"role": "user", "content": str(i)}])
    assert clock.sleeps == [10.0, 10.0, 10.0]
    # time that passed anyway counts: after waiting 4 s on its own, only 6 s remain
    clock2 = FakeClock()
    llm = FakeLLM(queue=["a", "b"], requests_per_minute=6, clock=clock2.now, sleep=clock2.sleep)
    llm.complete(MSG)
    clock2.t += 4
    llm.complete([{"role": "user", "content": "other"}])
    assert clock2.sleeps == [6.0]
    # a long pause means no wait at all
    clock2.t += 500
    llm._complete = lambda messages, json_mode: "z"  # type: ignore[method-assign]
    llm.complete([{"role": "user", "content": "third"}])
    assert clock2.sleeps == [6.0]


def test_cache_hits_never_wait_or_use_a_slot():
    from cmem.llm import ResponseCache

    clock = FakeClock()
    llm = FakeLLM(queue=["a", "b"], requests_per_minute=1, clock=clock.now, sleep=clock.sleep, cache=ResponseCache(":memory:"))
    llm.complete(MSG)
    for _ in range(5):
        assert llm.complete(MSG) == "a"  # all cached
    assert clock.sleeps == [] and llm.stats["cache_hits"] == 5
    llm.complete([{"role": "user", "content": "new"}])
    assert clock.sleeps == [60.0]  # only the second REAL call waited


def test_retries_count_against_the_rate_limit_too():
    clock = FakeClock()
    llm = FakeLLM(queue=[ConnectionError("x"), "ok"], requests_per_minute=30, retry_backoff_s=1.0, clock=clock.now, sleep=clock.sleep)
    assert llm.complete(MSG) == "ok"
    # attempt 1 (no wait) fails -> backoff 1 s; attempt 2 needs the 2 s slot spacing: 1 s of the backoff already passed
    assert clock.sleeps == [1.0, 1.0]
    assert llm.stats["calls"] == 2 and llm.stats["retries"] == 1


def test_no_limit_means_no_waiting():
    clock = FakeClock()
    llm = FakeLLM(queue=["a", "b", "c"], clock=clock.now, sleep=clock.sleep)
    for i in range(3):
        llm.complete([{"role": "user", "content": str(i)}])
    assert clock.sleeps == []


def test_threads_get_distinct_slots_with_a_real_clock():
    import time

    llm = FakeLLM(queue=[], requests_per_minute=600, sleep=time.sleep, clock=time.monotonic)  # 100 ms apart (Windows timers are ~15 ms coarse)
    stamps = []

    def provider_call(messages, json_mode):
        stamps.append(time.monotonic())
        return "x"

    llm._complete = provider_call  # type: ignore[method-assign]
    threads = [threading.Thread(target=llm.complete, args=([{"role": "user", "content": str(i)}],)) for i in range(6)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    stamps.sort()
    assert len(stamps) == 6
    assert all(b - a >= 0.07 for a, b in zip(stamps, stamps[1:])), [round(b - a, 3) for a, b in zip(stamps, stamps[1:])]


# ------------------------------------------------------------------ Retry-After and 429
def test_parse_retry_after():
    assert parse_retry_after("7") == 7.0 and parse_retry_after(" 2.5 ") == 2.5 and parse_retry_after("-4") == 0.0
    assert parse_retry_after(None) is None and parse_retry_after("") is None and parse_retry_after("soon") is None
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 25 <= parse_retry_after(future) <= 31
    assert parse_retry_after(format_datetime(datetime.now(timezone.utc) - timedelta(seconds=30), usegmt=True)) == 0.0


def client_for(handler, **kw):
    delays = []
    c = OpenAICompatClient("m", base_url="http://x/v1", api_key="k", sleep=delays.append, **kw)
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c, delays


def test_a_429_is_retried_waiting_at_least_as_long_as_retry_after():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(429, headers={"Retry-After": "17"}, text='{"error": {"status": "RESOURCE_EXHAUSTED"}}')
        return httpx.Response(200, json=OK)

    c, delays = client_for(handler, max_retries=4, retry_backoff_s=1.0)
    assert c.complete(MSG) == "{}"
    assert delays == [17.0, 17.0] and calls["n"] == 3 and c.stats["retries"] == 2  # backoff alone would have been 1 s, 2 s


def test_without_retry_after_the_normal_backoff_applies_and_a_short_retry_after_does_not_shorten_it():
    seq = iter([httpx.Response(429), httpx.Response(503, headers={"Retry-After": "1"}), httpx.Response(200, json=OK)])
    c, delays = client_for(lambda req: next(seq), max_retries=4, retry_backoff_s=5.0)
    assert c.complete(MSG) == "{}"
    assert delays == [5.0, 10.0]  # max(backoff, retry_after): 5 s, then 10 s


def test_retry_after_is_capped():
    seq = iter([httpx.Response(429, headers={"Retry-After": "86400"}), httpx.Response(200, json=OK)])
    c, delays = client_for(lambda req: next(seq), max_retries=2)
    c.complete(MSG)
    assert delays == [MAX_RETRY_AFTER_S]


def test_a_daily_quota_that_never_recovers_ends_in_a_clear_error():
    body = '{"error": {"code": 429, "message": "You exceeded your current quota", "status": "RESOURCE_EXHAUSTED"}}'
    c, delays = client_for(lambda req: httpx.Response(429, text=body), max_retries=2, retry_backoff_s=1.0)
    with pytest.raises(LLMError) as exc:
        c.complete(MSG)
    assert "after 3 attempts" in str(exc.value) and "429" in str(exc.value) and "exceeded your current quota" in str(exc.value)
    assert len(delays) == 2 and c.stats["failures"] == 1


def test_4xx_other_than_429_is_still_not_retried():
    c, delays = client_for(lambda req: httpx.Response(401, text="API key not valid"), max_retries=5)
    with pytest.raises(LLMError, match="API key not valid"):
        c.complete(MSG)
    assert delays == []


# ------------------------------------------------------------------ fields the server may not accept
def recording_server(rejects):
    """A server that answers 400 whenever the request body contains any key in `rejects`."""
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if any(k in body for k in rejects):
            return httpx.Response(400, text=f"Unknown field: {sorted(set(rejects) & set(body))[0]}")
        return httpx.Response(200, json=OK)

    return handler, bodies


def test_when_both_fields_are_rejected_each_is_tried_alone_then_both_dropped_and_remembered():
    handler, bodies = recording_server(["response_format", "seed"])
    c, _ = client_for(handler, seed=42)
    assert c.complete(MSG, json_mode=True) == "{}"
    # full request, without response_format, without seed, without either
    assert ["response_format" in b for b in bodies] == [True, False, True, False]
    assert ["seed" in b for b in bodies] == [True, True, False, False]
    assert c._unsupported == {"response_format", "seed"}
    n = len(bodies)
    c.complete([{"role": "user", "content": "again"}], json_mode=True)
    assert len(bodies) == n + 1 and "seed" not in bodies[-1] and "response_format" not in bodies[-1]  # no wasted calls


def test_only_the_rejected_field_is_dropped_the_other_keeps_working():
    handler, bodies = recording_server(["seed"])  # JSON mode is fine, seed is not (the likely Gemini situation)
    c, _ = client_for(handler, seed=1)
    c.complete(MSG, json_mode=True)
    assert len(bodies) == 3 and "response_format" in bodies[-1] and "seed" not in bodies[-1]
    assert c._unsupported == {"seed"}
    c.complete([{"role": "user", "content": "next"}], json_mode=True)
    assert len(bodies) == 4 and "response_format" in bodies[-1] and "seed" not in bodies[-1]  # JSON mode still used
    handler, bodies = recording_server(["response_format"])
    c, _ = client_for(handler, seed=1)
    c.complete(MSG, json_mode=True)
    assert len(bodies) == 2 and "seed" in bodies[-1] and c._unsupported == {"response_format"}


def test_a_genuinely_bad_request_does_not_make_the_client_forget_working_fields():
    c, _ = client_for(lambda req: httpx.Response(400, text="model not found"), seed=1)
    with pytest.raises(LLMError, match="model not found"):
        c.complete(MSG, json_mode=True)
    assert c._unsupported == set()  # nothing was learned: even the stripped request failed


def test_servers_that_accept_everything_see_one_request():
    handler, bodies = recording_server([])
    c, _ = client_for(handler, seed=1)
    c.complete(MSG, json_mode=True)
    assert len(bodies) == 1 and bodies[0]["seed"] == 1 and bodies[0]["response_format"] == {"type": "json_object"}


def test_send_seed_false_saves_the_failed_requests_a_gemini_like_server_would_cost():
    """Gemini (seen live): 400 for `seed`, 200 for JSON mode. Without send_seed the first call needed 3 requests."""
    handler, bodies = recording_server(["seed"])
    learning, _ = client_for(handler, seed=42)  # send_seed defaults to True: the client has to learn it the hard way
    learning.complete(MSG, json_mode=True)
    assert len(bodies) == 3
    handler, bodies = recording_server(["seed"])
    configured, _ = client_for(handler, seed=42, send_seed=False)
    assert configured.complete(MSG, json_mode=True) == "{}"
    assert len(bodies) == 1 and "seed" not in bodies[0] and bodies[0]["response_format"] == {"type": "json_object"}


def test_send_seed_config_default_and_plumbing():
    assert Settings().llm.send_seed is True
    assert load_settings(ROOT / "configs" / "default.yaml", environ={}).llm.send_seed is True
    assert load_settings(environ={"CMEM__LLM__SEND_SEED": "false"}).llm.send_seed is False
    plain = build_llm(LLMConfig(provider="openai_compat", base_url="http://x/v1", cache_enabled=False), environ={})
    assert plain._unsupported == set()  # default: seed is sent
    off = build_llm(LLMConfig(provider="openai_compat", base_url="http://x/v1", cache_enabled=False, send_seed=False), environ={})
    assert off._unsupported == {"seed"}
    from cmem.llm import OllamaClient

    assert isinstance(build_llm(LLMConfig(cache_enabled=False, send_seed=False), environ={}), OllamaClient)  # ollama ignores it


# ------------------------------------------------------------------ smoke script
def test_the_smoke_script_explains_a_missing_key_instead_of_failing_with_a_401(tmp_path):
    env = {k: v for k, v in __import__("os").environ.items() if k != "GEMINI_API_KEY"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_llm.py"), "--config", str(GEMINI_YAML)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                       timeout=60, env=env)
    assert r.returncode == 2
    assert "GEMINI_API_KEY is not set" in r.stderr and "generativelanguage.googleapis.com" in r.stderr
