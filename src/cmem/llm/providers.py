"""Concrete LLM providers (Ollama, OpenAI-compatible) and the build_llm() factory."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Mapping, Optional

import httpx

from cmem.config import DEFAULT_BASE_URLS, LLMConfig, Settings, resolve_generator_config, resolve_judge2_config, resolve_judge_config
from cmem.llm.base import FatalLLMError, LLMClient, LLMError, Messages, ResponseCache, TransientHTTPError

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS = {408, 409, 425, 429}


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Retry-After header: delay-seconds or an HTTP date -> seconds to wait (None if absent/unparseable)."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


def _check_status(resp: httpx.Response) -> None:
    """Transient statuses raise TransientHTTPError (retried, honouring Retry-After); other errors raise LLMError."""
    code = resp.status_code
    if code < 400:
        return
    detail = f"HTTP {code} from {resp.request.url}: {resp.text[:500]}"
    body = resp.text[:2000].lower()
    # 429 + insufficient_quota (OpenAI: no credit left) never recovers; a Gemini / Groq 429 does, so it stays a retried transient error
    model_missing = code in (400, 404) and any(w in body for w in ("model_not_found", "model not found", "does not exist", "decommissioned"))
    if code in (401, 402, 403) or (code == 429 and "insufficient_quota" in body) or model_missing:
        raise FatalLLMError(detail)  # credentials / quota / unknown model: retrying cannot help
    if code in _TRANSIENT_STATUS or code >= 500:
        raise TransientHTTPError(code, detail, parse_retry_after(resp.headers.get("Retry-After")))
    raise LLMError(detail)


class OllamaClient(LLMClient):
    provider = "ollama"
    supports_schema = True

    def __init__(
        self, model: str, *, base_url: str = "http://localhost:11434", timeout_s: float = 120.0, **kw: Any
    ) -> None:
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(timeout=timeout_s)

    def _cache_num_ctx(self) -> Optional[int]:
        return self.num_ctx

    def _complete(self, messages: Messages, json_mode: bool) -> str:
        options: dict[str, Any] = {"temperature": self.temperature, "num_predict": self.max_tokens}
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        if self.seed is not None:
            options["seed"] = self.seed
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = self.current_schema() or "json"  # a JSON schema constrains the output; plain "json" only the syntax
        resp = self._http.post(f"{self.base_url}/api/chat", json=payload)
        if resp.status_code == 404:
            raise FatalLLMError(
                f"Ollama returned 404 for model '{self.model}'. "
                f"Pull it first with: ollama pull {self.model}  (response: {resp.text[:200]})"
            )
        _check_status(resp)
        try:
            body = resp.json()
            text = str(body["message"]["content"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError(f"unexpected Ollama response: {resp.text[:300]}") from exc
        count = body.get("prompt_eval_count") if isinstance(body, dict) else None
        self.check_context(messages, count if isinstance(count, int) else None)
        done = body.get("eval_count") if isinstance(body, dict) else None
        self.note_usage(count if isinstance(count, int) else None, done if isinstance(done, int) else None)
        return text


class OpenAICompatClient(LLMClient):
    provider = "openai_compat"
    supports_schema = True

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        timeout_s: float = 120.0,
        send_seed: bool = True,
        **kw: Any,
    ) -> None:
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._http = httpx.Client(timeout=timeout_s)
        # optional request fields this server does not accept: configured up front (send_seed: false) or learned
        # once from a 400/422 (so the failed attempt is not repeated on every call)
        self._unsupported: set[str] = set() if send_seed else {"seed"}

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        return self._http.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)

    def _complete(self, messages: Messages, json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None and "seed" not in self._unsupported:
            payload["seed"] = self.seed
        schema = self.current_schema()
        if json_mode and "response_format" not in self._unsupported:
            if schema is not None and "json_schema" not in self._unsupported:
                payload["response_format"] = {"type": "json_schema", "json_schema": {"name": str(schema.get("title") or "output"), "schema": schema}}
            else:
                payload["response_format"] = {"type": "json_object"}
        resp = self._post(payload)
        if resp.status_code in (400, 422) and payload.get("response_format", {}).get("type") == "json_schema":
            # the server does not take json_schema: fall back to json_object (the pydantic validation of complete_json still applies)
            logger.warning("Server answered %s to response_format json_schema; retrying with json_object", resp.status_code)
            fallback = {**payload, "response_format": {"type": "json_object"}}
            retry = self._post(fallback)
            if retry.status_code < 400:
                self._unsupported.add("json_schema")
            payload, resp = fallback, retry
        # Not every OpenAI-compatible server (e.g. Gemini's) accepts every optional field. On a 400/422 find the culprit
        # by retrying without response_format only, then without seed only, then without both, so a field that works
        # (say JSON mode) is not lost because another one (say seed) was rejected. What had to go is remembered, but only
        # if the stripped request succeeded: a genuinely bad request must not make the client forget a working field.
        if resp.status_code in (400, 422):
            optional = [k for k in ("response_format", "seed") if k in payload]
            subsets = [(k,) for k in optional] + ([tuple(optional)] if len(optional) > 1 else [])
            for subset in subsets:
                logger.warning("Server answered %s; retrying without %s", resp.status_code, ", ".join(subset))
                retry = self._post({k: v for k, v in payload.items() if k not in subset})
                resp = retry  # if nothing works, the error reported is the one of the most stripped-down request
                if retry.status_code < 400:
                    self._unsupported.update(subset)
                    break
        _check_status(resp)
        try:
            body = resp.json()
            usage = body.get("usage") if isinstance(body, dict) else None
            if isinstance(usage, dict):  # OpenAI-compatible servers report tokens in `usage`
                self.note_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
            return str(body["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"unexpected chat/completions response: {resp.text[:300]}") from exc


def build_judge_llm(
    settings: Settings, pipeline_llm: LLMClient, environ: Optional[Mapping[str, str]] = None
) -> LLMClient:
    """The retention judge's client: the pipeline client itself when `judge` overrides nothing (one shared
    cache, one model), otherwise a separate client built from the resolved judge config (temperature 0)."""
    if not settings.judge.is_separate:
        return pipeline_llm
    return build_llm(resolve_judge_config(settings), environ)


def build_judge2_llm(settings: Settings, environ: Optional[Mapping[str, str]] = None) -> Optional[LLMClient]:
    """The second judge model's client, or None when `judge2` configures no model / endpoint (the second pass then re-uses
    the primary judge with swapped inputs)."""
    if not settings.judge2.is_separate:
        return None
    return build_llm(resolve_judge2_config(settings), environ)


GENERATOR_MIN_TOKENS = 3072  # a diagnostic scenario is long; the pipeline limit (512) would truncate the JSON


def build_generator_llm(settings: Settings, environ: Optional[Mapping[str, str]] = None) -> LLMClient:
    """The scenario generator's client, built from `llm` overridden by the `generator` section, with max_tokens
    raised to at least GENERATOR_MIN_TOKENS (a configured larger value is kept)."""
    cfg = resolve_generator_config(settings)
    cfg = cfg.model_copy(update={"max_tokens": max(cfg.max_tokens, GENERATOR_MIN_TOKENS)})
    return build_llm(cfg, environ)


def build_llm(cfg: LLMConfig, environ: Optional[Mapping[str, str]] = None) -> LLMClient:
    """Build the configured client. The API key is read from the env var named in cfg.api_key_env."""
    env = os.environ if environ is None else environ
    cache = ResponseCache(cfg.cache_path) if cfg.cache_enabled else None
    common: dict[str, Any] = dict(
        temperature=cfg.temperature,
        seed=cfg.seed,
        max_tokens=cfg.max_tokens,
        num_ctx=cfg.num_ctx,
        max_retries=cfg.max_retries,
        retry_backoff_s=cfg.retry_backoff_s,
        requests_per_minute=cfg.requests_per_minute,
        tokens_per_minute=cfg.tokens_per_minute,
        cache=cache,
    )
    if cfg.provider == "ollama":
        return OllamaClient(cfg.model, base_url=cfg.base_url, timeout_s=cfg.timeout_s, **common)
    if cfg.provider == "openai_compat":
        # remove all whitespace: a key pasted with a line break or a trailing space is an illegal HTTP header value
        key = "".join((env.get(cfg.api_key_env) or "").split()) or None
        if key is None:
            logger.warning("env var %s is not set; sending requests without an API key", cfg.api_key_env)
        return OpenAICompatClient(
            cfg.model, base_url=cfg.base_url, api_key=key, timeout_s=cfg.timeout_s, send_seed=cfg.send_seed, **common
        )
    if cfg.provider == "claude_cli":
        from cmem.llm.claude_cli import ClaudeCliClient  # Claude Code headless (`claude -p`) on the user's subscription

        command = cfg.base_url if cfg.base_url not in ("", DEFAULT_BASE_URLS["ollama"]) else "claude"
        return ClaudeCliClient(cfg.model, command=command, timeout_s=cfg.timeout_s, **common)
    raise LLMError(f"unknown LLM provider: {cfg.provider}")
