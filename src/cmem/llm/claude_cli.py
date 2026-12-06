"""LLM provider that runs Claude Code headless (`claude -p`), so the pipeline can use a Claude model through the user's own
Claude subscription on their own machine, without an API key.

Every call starts one `claude -p` process:

- in an EMPTY temporary working directory, so no project CLAUDE.md, hooks, `.mcp.json` or settings of the folder are loaded
  (`--bare` would skip those too, but bare mode never reads a subscription login, it needs an API key);
- with the prompt of the pipeline as the WHOLE system prompt (`--system-prompt-file`), all built-in tools off, no MCP servers
  (`--strict-mcp-config` and no `--mcp-config`), no slash commands, no saved session;
- the conversation goes in on stdin, the answer comes back as `--output-format json` (its `result` field). No `--json-schema`:
  Claude Code delivers structured output through a tool and every tool is off here. The pipeline's prompts ask for JSON and
  `complete_json` validates the answer (one repair round), as for any provider.

What this provider cannot do: temperature and seed are not settable (runs are not bit-for-bit reproducible; the response cache
still makes a rerun reuse earlier answers), and every call pays the start-up time of a Claude Code process (seconds).
Usage counts against the user's subscription limits. A usage-limit or login error is FATAL: the run stops instead of retrying
for hours.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from cmem.llm.base import FatalLLMError, LLMClient, LLMError, Messages

logger = logging.getLogger(__name__)

Runner = Callable[..., Any]  # subprocess.run-compatible: (args, input=, capture_output=, text=, timeout=, cwd=, env=) -> result

_FATAL_WORDS = ("usage limit", "rate limit reached", "limit reached", "not logged in", "please run /login", "invalid api key",
                "authentication", "oauth", "credit balance", "account on hold", "model not found", "not_found_error")


class ClaudeCodeTimeout(Exception):
    """A `claude -p` call ran out of time (transient: the base client retries it)."""


class ClaudeCliClient(LLMClient):
    provider = "claude_cli"

    def __init__(self, model: str, *, command: str = "claude", timeout_s: float = 180.0, runner: Optional[Runner] = None,
                 **kw: Any) -> None:
        super().__init__(model, **kw)
        self.base_url = command  # the cache key includes base_url; here it names the executable
        self.timeout_s = timeout_s
        self._runner = runner or subprocess.run
        self._command = shutil.which(command) or command  # finds claude.exe / claude.cmd on Windows
        self._workdir = Path(tempfile.mkdtemp(prefix="cmem_claude_"))
        self._warned = False

    def _args(self, system_file: Path) -> list[str]:
        return [self._command, "-p", "--model", self.model, "--output-format", "json",
                "--system-prompt-file", str(system_file),
                "--disallowedTools", "*",  # every tool removed from the model's context
                "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]

    @staticmethod
    def _prompt(messages: Messages) -> tuple[str, str]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [m for m in messages if m["role"] != "system"]
        if len(rest) == 1:
            return system, rest[0]["content"]
        # a repair round (complete_json sends the bad answer back): replay the exchange as text
        lines = [f"[{m['role'].upper()}]\n{m['content']}" for m in rest[:-1]]
        return system, "Earlier in this exchange:\n\n" + "\n\n".join(lines) + "\n\nNow answer this:\n\n" + rest[-1]["content"]

    def _complete(self, messages: Messages, json_mode: bool) -> str:
        if not self._warned and (self.temperature or self.seed is not None):
            logger.info("claude_cli: temperature and seed cannot be set through `claude -p`; they are ignored")
            self._warned = True
        system, prompt = self._prompt(messages)
        system_file = self._workdir / "system_prompt.txt"
        system_file.write_text(system or "You are a helpful assistant.", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE",)}
        try:
            proc = self._runner(self._args(system_file), input=prompt, capture_output=True, text=True,
                                encoding="utf-8", timeout=self.timeout_s, cwd=str(self._workdir), env=env)
        except subprocess.TimeoutExpired as exc:
            raise ClaudeCodeTimeout(f"`claude -p` took longer than {self.timeout_s:.0f}s") from exc
        except FileNotFoundError as exc:
            raise FatalLLMError(f"Claude Code CLI not found ({self._command}). Install it and run `claude` once to log in.") from exc
        return self._parse(proc)

    def _parse(self, proc: Any) -> str:
        out = (proc.stdout or "").strip()
        try:
            body = json.loads(out) if out else {}
        except ValueError:
            body = {}
        text = str(body.get("result") or "") if isinstance(body, dict) else ""
        failed = proc.returncode != 0 or (isinstance(body, dict) and body.get("is_error"))
        if failed or not isinstance(body, dict) or not body:
            detail = (text or out or (proc.stderr or "")).strip()[:500] or f"exit code {proc.returncode}"
            if any(w in detail.lower() for w in _FATAL_WORDS):
                raise FatalLLMError(f"claude -p: {detail}")
            raise LLMError(f"claude -p failed: {detail}")
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        prompt_tokens = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        self.note_usage(prompt_tokens or None, usage.get("output_tokens"))
        return text
