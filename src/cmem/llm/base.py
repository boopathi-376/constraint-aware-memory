"""LLM client base: JSON extraction, response cache, retries, validated JSON completion."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

Messages = list[dict[str, str]]
T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Permanent LLM failure (bad request, missing model, ...). Never retried."""


class FatalLLMError(LLMError):
    """A failure no retry or later item can fix: bad / missing credentials (401, 403), exhausted quota or billing (402, insufficient_quota),
    a model the server does not have. An evaluation run stops at the first one instead of recording hundreds of `error` items."""


class TransientHTTPError(Exception):
    """A retryable HTTP failure (429, 5xx, ...). `retry_after` is the server's Retry-After in seconds, if it sent one."""

    def __init__(self, status: int, message: str, retry_after: Optional[float] = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


OVERFLOW_FACTOR = 0.8  # the prompt must have been read as at least this share of chars/4 tokens, or the context overflowed


def estimate_prompt_tokens(messages: "Messages") -> int:
    """A rough token count of a prompt: characters / 4."""
    return sum(len(m.get("content") or "") for m in messages) // 4


MAX_RETRY_AFTER_S = 120.0  # never sleep longer than this on a server's say-so


class LLMOutputError(LLMError):
    """The model answered, but the output was not valid JSON / did not match the schema."""


# --------------------------------------------------------------------------- JSON extraction

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def _scan_for_json(text: str) -> Optional[Any]:
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, (dict, list)):
                return obj
    return None


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in `text`, tolerating ```json fences and surrounding prose."""
    if text is None or not text.strip():
        raise LLMOutputError("empty model output")
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, (dict, list)):
            return obj
    except ValueError:
        pass
    for block in _FENCE_RE.findall(text):
        found = _scan_for_json(block)
        if found is not None:
            return found
    found = _scan_for_json(text)
    if found is not None:
        return found
    raise LLMOutputError(f"no JSON object found in model output: {stripped[:200]!r}")


# --------------------------------------------------------------------------- cache


class ResponseCache:
    """Thread-safe SQLite cache of LLM responses."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, response TEXT NOT NULL)"
            )

    @staticmethod
    def make_key(
        provider: str,
        model: str,
        messages: Messages,
        json_mode: bool,
        temperature: float,
        seed: Optional[int],
        max_tokens: Optional[int] = None,
        base_url: Optional[str] = None,
        num_ctx: Optional[int] = None,
        schema: Optional[dict] = None,
    ) -> str:
        """Everything that can change a response is part of the key: a response cut off at `max_tokens` must not be served to
        a client with a larger budget, the same model name behind another `base_url` is another model, and a response produced
        with a smaller context window (`num_ctx`, Ollama) may have been generated from a truncated prompt. `num_ctx` is only added
        when set, so the keys of clients without one (hosted APIs) are unchanged. The JSON `schema` a call asks the server to enforce is
        part of the request too (added only when there is one: calls without a schema keep their keys)."""
        parts: list[Any] = [provider, model, messages, json_mode, temperature, seed, max_tokens, base_url]
        if num_ctx is not None or schema is not None:
            parts.append(num_ctx)
        if schema is not None:
            parts.append(schema)
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, response: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, response) VALUES (?, ?)", (key, response)
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# --------------------------------------------------------------------------- client


class LLMClient(ABC):
    provider: str = "base"
    base_url: Optional[str] = None  # set by the HTTP clients; part of the cache key
    supports_schema: bool = False  # can the server enforce a JSON schema (Ollama `format`, OpenAI `response_format: json_schema`)?

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = 42,
        max_tokens: int = 512,
        max_retries: int = 3,
        retry_backoff_s: float = 1.0,
        cache: Optional[ResponseCache] = None,
        sleep: Callable[[float], None] = time.sleep,
        requests_per_minute: Optional[float] = None,
        tokens_per_minute: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        num_ctx: Optional[int] = None,
    ) -> None:
        if requests_per_minute is not None and requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive (or None for no limit)")
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.cache = cache
        self._sleep = sleep
        self._clock = clock
        self.requests_per_minute = requests_per_minute
        self._min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        if tokens_per_minute is not None and tokens_per_minute <= 0:
            raise ValueError("tokens_per_minute must be positive (or None for no limit)")
        self.tokens_per_minute = tokens_per_minute
        self._token_window: list[list[float]] = []  # [time, tokens] of the real calls of the last minute (tokens: an estimate until the call reports its usage)
        self._rate_lock = threading.Lock()
        self._next_slot = 0.0
        self._stats_lock = threading.Lock()
        self.stats: dict[str, int] = {
            "calls": 0,
            "cache_hits": 0,
            "retries": 0,
            "failures": 0,
            "fatal_errors": 0,  # FatalLLMError raised (credentials, quota, model not found): a run aborts when this moves
            "unavailable": 0,  # calls that failed after ALL retries on a transient error (rate limit, 5xx, network): the service, not the model, said no
            "repairs": 0,
            "context_overflows": 0,
            "prompt_tokens": 0,  # tokens the server reports for the prompts / the completions of the REAL calls (cache hits cost none)
            "completion_tokens": 0,
            "wall_ms": 0,  # milliseconds spent in successful real calls (without throttling and retry waits)
        }
        self._local = threading.local()  # per thread: did the call in progress overflow the context window?

    def _bump(self, name: str, n: int = 1) -> None:
        with self._stats_lock:
            self.stats[name] += n

    def note_usage(self, prompt_tokens: Optional[int], completion_tokens: Optional[int]) -> None:
        """Called by a provider with the token counts its server reported for the call in progress (None = not reported)."""
        self._local.usage = (int(prompt_tokens or 0), int(completion_tokens or 0))

    COMPLETION_ALLOWANCE = 700  # tokens assumed for the completion of a call before its real usage is known (a reasoning model spends many)

    def _reserve_tokens(self, messages: "Messages") -> Optional[list[float]]:
        """Wait until the last minute's tokens plus this call's estimate fit `tokens_per_minute`, then book the call. Returns the booking so that the real
        usage can replace the estimate (see `_settle_tokens`). A call larger than the whole budget still goes out alone."""
        if not self.tokens_per_minute:
            return None
        need = estimate_prompt_tokens(messages) + min(self.max_tokens, self.COMPLETION_ALLOWANCE)
        while True:
            with self._rate_lock:
                now = self._clock()
                self._token_window = [e for e in self._token_window if now - e[0] < 60.0]
                used = sum(e[1] for e in self._token_window)
                if used + need <= self.tokens_per_minute or not self._token_window:
                    booking = [now, float(need)]
                    self._token_window.append(booking)
                    return booking
                wait = max(60.0 - (now - self._token_window[0][0]), 0.5)
            self._sleep(wait)

    @staticmethod
    def _settle_tokens(booking: Optional[list[float]], usage: tuple[int, int]) -> None:
        if booking is not None and usage[0] + usage[1] > 0:
            booking[1] = float(usage[0] + usage[1])

    def _throttle(self) -> None:
        """Space real provider calls at least 60 / requests_per_minute seconds apart (cache hits never wait).
        Thread-safe: each caller reserves its own time slot, then sleeps outside the lock."""
        if not self._min_interval:
            return
        with self._rate_lock:
            now = self._clock()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._min_interval
        if slot > now:
            self._sleep(slot - now)

    def _cache_num_ctx(self) -> Optional[int]:
        """The context window that belongs in the cache key (only a provider that has one, see OllamaClient)."""
        return None

    def check_context(self, messages: Messages, prompt_tokens: Optional[int]) -> bool:
        """The overflow guard. A server that reports how many prompt tokens it actually read (Ollama: prompt_eval_count) and reads
        fewer than a rough estimate of the prompt (chars / 4 * 0.8) has truncated it: log `context_overflow`, count it in
        stats["context_overflows"] and flag the call so that its response is not cached. Returns True on an overflow."""
        if prompt_tokens is None:
            return False
        estimate = estimate_prompt_tokens(messages) * OVERFLOW_FACTOR
        if prompt_tokens >= estimate:
            return False
        logger.warning("context_overflow: the server read %d prompt tokens but the prompt is about %d (num_ctx=%s); "
                       "the prompt was probably truncated", prompt_tokens, int(estimate / OVERFLOW_FACTOR), self.num_ctx)
        self._bump("context_overflows")
        self._local.overflow = True
        return True

    @abstractmethod
    def _complete(self, messages: Messages, json_mode: bool) -> str:
        """One raw provider call. Raise LLMError for permanent failures, any other exception for transient."""

    def current_schema(self) -> Optional[dict]:
        """The JSON schema of the call in progress on this thread (None: plain JSON mode, or no JSON). Read by the providers."""
        return getattr(self._local, "schema", None)

    def complete(self, messages: Messages, json_mode: bool = False, schema: Optional[dict] = None) -> str:
        """One completion. `schema` (a JSON schema dict, only with json_mode) asks a server that supports it to enforce the structure."""
        schema = schema if (json_mode and self.supports_schema) else None
        key = None
        if self.cache is not None:
            key = ResponseCache.make_key(
                self.provider, self.model, messages, json_mode, self.temperature, self.seed, self.max_tokens, self.base_url,
                self._cache_num_ctx(), schema,
            )
            cached = self.cache.get(key)
            if cached is not None:
                self._bump("cache_hits")
                return cached

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                self._throttle()  # every real attempt, retries included, counts against the rate limit
                booking = self._reserve_tokens(messages)
                self._bump("calls")
                self._local.overflow = False
                self._local.schema = schema
                self._local.usage = (0, 0)
                started = time.monotonic()
                text = self._complete(messages, json_mode)
                self._bump("wall_ms", int(round((time.monotonic() - started) * 1000)))
                self._bump("prompt_tokens", self._local.usage[0])
                self._bump("completion_tokens", self._local.usage[1])
                self._settle_tokens(booking, self._local.usage)
            except LLMError as exc:
                self._bump("failures")
                if isinstance(exc, FatalLLMError):
                    self._bump("fatal_errors")
                raise
            except Exception as exc:  # transient: network, 5xx, 429, ...
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.retry_backoff_s * (2**attempt)
                    delay = max(delay, min(getattr(exc, "retry_after", None) or 0.0, MAX_RETRY_AFTER_S))
                    logger.warning(
                        "LLM call failed (%s: %s); retry %d/%d in %.1fs",
                        type(exc).__name__, exc, attempt + 1, self.max_retries, delay,
                    )
                    self._bump("retries")
                    self._sleep(delay)
                continue
            if self.cache is not None and key is not None and not getattr(self._local, "overflow", False):
                self.cache.put(key, text)  # a response read from a truncated prompt is never reused
            return text

        self._bump("failures")
        self._bump("unavailable")
        raise LLMError(
            f"LLM call failed after {self.max_retries + 1} attempts: {type(last_exc).__name__}: {last_exc}"
        ) from last_exc

    def complete_json(
        self, system: str, user: str, schema: type[T], repair_attempts: int = 1
    ) -> T:
        """Ask for JSON, validate against `schema`; on failure send the error back for correction."""
        messages: Messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_error: Optional[Exception] = None
        # the caller's pydantic model tells a server that can enforce a schema what to produce (the Mem0 baselines never come here: they
        # call `complete(..., json_mode=True)` without a schema, exactly like Mem0)
        extra = {"schema": schema.model_json_schema()} if self.supports_schema else {}
        for attempt in range(repair_attempts + 1):
            text = self.complete(messages, json_mode=True, **extra)
            try:
                return schema.model_validate(extract_json(text))
            except (LLMOutputError, ValidationError) as exc:
                last_error = exc
                if attempt >= repair_attempts:
                    break
                self._bump("repairs")
                logger.info("Invalid JSON from model, requesting repair: %s", exc)
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous reply was invalid: {exc}\n"
                            "Reply again with ONLY corrected JSON that matches the required schema."
                        ),
                    },
                ]
        raise LLMOutputError(f"invalid model output after {repair_attempts + 1} attempt(s): {last_error}")
