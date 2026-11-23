"""Concrete LLM providers (Ollama, OpenAI-compatible) and the build_llm() factory."""
from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Optional

import httpx

from cmem.config import LLMConfig, Settings, resolve_generator_config, resolve_judge_config
from cmem.llm.base import LLMClient, LLMError, Messages, ResponseCache

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS = {408, 409, 425, 429}


def _check_status(resp: httpx.Response) -> None:
    """Transient statuses raise HTTPStatusError (retried); other errors raise LLMError (not retried)."""
    code = resp.status_code
    if code < 400:
        return
    if code in _TRANSIENT_STATUS or code >= 500:
        resp.raise_for_status()
    raise LLMError(f"HTTP {code} from {resp.request.url}: {resp.text[:500]}")


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(
        self, model: str, *, base_url: str = "http://localhost:11434", timeout_s: float = 120.0, **kw: Any
    ) -> None:
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(timeout=timeout_s)

    def _complete(self, messages: Messages, json_mode: bool) -> str:
        options: dict[str, Any] = {"temperature": self.temperature, "num_predict": self.max_tokens}
        if self.seed is not None:
            options["seed"] = self.seed
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"
        resp = self._http.post(f"{self.base_url}/api/chat", json=payload)
        if resp.status_code == 404:
            raise LLMError(
                f"Ollama returned 404 for model '{self.model}'. "
                f"Pull it first with: ollama pull {self.model}  (response: {resp.text[:200]})"
            )
        _check_status(resp)
        try:
            return str(resp.json()["message"]["content"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError(f"unexpected Ollama response: {resp.text[:300]}") from exc


class OpenAICompatClient(LLMClient):
    provider = "openai_compat"

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        timeout_s: float = 120.0,
        **kw: Any,
    ) -> None:
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._http = httpx.Client(timeout=timeout_s)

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
        if self.seed is not None:
            payload["seed"] = self.seed
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = self._post(payload)
        if json_mode and resp.status_code in (400, 422):
            logger.warning("Server rejected response_format (%s); retrying without it", resp.status_code)
            payload.pop("response_format")
            resp = self._post(payload)
        _check_status(resp)
        try:
            return str(resp.json()["choices"][0]["message"]["content"] or "")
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
        max_retries=cfg.max_retries,
        retry_backoff_s=cfg.retry_backoff_s,
        cache=cache,
    )
    if cfg.provider == "ollama":
        return OllamaClient(cfg.model, base_url=cfg.base_url, timeout_s=cfg.timeout_s, **common)
    if cfg.provider == "openai_compat":
        key = env.get(cfg.api_key_env) or None
        if key is None:
            logger.warning("env var %s is not set; sending requests without an API key", cfg.api_key_env)
        return OpenAICompatClient(
            cfg.model, base_url=cfg.base_url, api_key=key, timeout_s=cfg.timeout_s, **common
        )
    raise LLMError(f"unknown LLM provider: {cfg.provider}")
