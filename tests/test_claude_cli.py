"""The claude_cli provider (`claude -p` on the user's subscription), tested with a fake runner: no process is started."""
import json
import subprocess
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from cmem.config import LLMConfig
from cmem.llm.base import FatalLLMError, LLMError
from cmem.llm.claude_cli import ClaudeCliClient
from cmem.llm.providers import build_llm


class FakeRunner:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, args, **kw):
        system = open(args[args.index("--system-prompt-file") + 1], encoding="utf-8").read()
        self.calls.append({"args": args, "system": system, **kw})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def ok(result, usage=None):
    body = {"type": "result", "is_error": False, "result": result, "usage": usage or {"input_tokens": 10, "output_tokens": 5}}
    return SimpleNamespace(returncode=0, stdout=json.dumps(body), stderr="")


def failed(result, code=1):
    return SimpleNamespace(returncode=code, stdout=json.dumps({"type": "result", "is_error": True, "result": result}), stderr="")


def client(runner, **kw):
    kw.setdefault("max_retries", 0)
    return ClaudeCliClient("haiku", runner=runner, sleep=lambda _s: None, **kw)


class Facts(BaseModel):
    facts: list[str]


def test_one_call_is_an_isolated_tool_less_claude_p_run_with_our_system_prompt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("project instructions that must not leak in")
    runner = FakeRunner(ok('{"facts": ["User likes chess"]}'))
    out = client(runner).complete_json("You are a fact extractor.", "Turn: I like chess", Facts)
    assert out.facts == ["User likes chess"]
    call = runner.calls[0]
    args = call["args"]
    assert args[1:7] == ["-p", "--model", "haiku", "--output-format", "json", "--system-prompt-file"]
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in args
    assert args[args.index("--disallowedTools") + 1] == "*"
    assert "--bare" not in args  # bare mode would ignore the subscription login
    assert call["system"] == "You are a fact extractor." and call["input"] == "Turn: I like chess"
    assert call["cwd"] != str(tmp_path) and not any(p.name == "CLAUDE.md" for p in __import__("pathlib").Path(call["cwd"]).iterdir())


def test_a_fenced_answer_is_accepted_and_a_bad_one_gets_one_repair_round_as_text():
    runner = FakeRunner(ok("not json at all"), ok('```json\n{"facts": []}\n```'))
    out = client(runner).complete_json("sys", "Turn: hi", Facts)
    assert out.facts == [] and len(runner.calls) == 2
    repair = runner.calls[1]["input"]
    assert repair.startswith("Earlier in this exchange:") and "[ASSISTANT]\nnot json at all" in repair


def test_usage_limits_and_login_problems_stop_the_run():
    with pytest.raises(FatalLLMError):
        client(FakeRunner(failed("Claude AI usage limit reached|1765000000"))).complete([{"role": "user", "content": "x"}])
    with pytest.raises(FatalLLMError):
        client(FakeRunner(failed("Invalid API key · Please run /login"))).complete([{"role": "user", "content": "x"}])
    with pytest.raises(FatalLLMError):
        client(FakeRunner(FileNotFoundError("claude"))).complete([{"role": "user", "content": "x"}])


def test_other_failures_are_errors_and_a_timeout_is_retried():
    with pytest.raises(LLMError):
        client(FakeRunner(failed("something odd"))).complete([{"role": "user", "content": "x"}])
    runner = FakeRunner(subprocess.TimeoutExpired("claude", 1), ok("fine"))
    assert client(runner, max_retries=1).complete([{"role": "user", "content": "x"}]) == "fine" and len(runner.calls) == 2


def test_usage_is_counted():
    c = client(FakeRunner(ok("hi", {"input_tokens": 3, "cache_read_input_tokens": 7, "output_tokens": 2})))
    c.complete([{"role": "user", "content": "x"}])
    assert c.stats["prompt_tokens"] == 10 and c.stats["completion_tokens"] == 2


def test_build_llm_makes_a_claude_cli_client():
    llm = build_llm(LLMConfig(provider="claude_cli", model="haiku", base_url="claude", cache_enabled=False))
    assert isinstance(llm, ClaudeCliClient) and llm.model == "haiku" and llm.provider == "claude_cli"
