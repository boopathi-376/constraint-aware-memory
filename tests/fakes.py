"""Test doubles. No network."""
from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel

from cmem.llm.base import LLMClient, LLMError, Messages, ResponseCache


def _render(item: Any) -> str:
    if isinstance(item, BaseModel):
        return item.model_dump_json()
    if isinstance(item, (dict, list)):
        return json.dumps(item)
    return str(item)


class FakeLLM(LLMClient):
    """Scripted LLM.

    rules: {system-prompt substring: response | [responses]} -- a list is consumed in order
           (the last element repeats). Responses may be str, dict/list/BaseModel (JSON-encoded),
           or an Exception instance (raised).
    queue: responses used, in order, when no rule matches.
    Every call is recorded in `.calls` as {"system", "user", "messages", "json_mode"}.
    """

    provider = "fake"

    def __init__(
        self,
        rules: Optional[dict[str, Any]] = None,
        queue: Optional[list[Any]] = None,
        *,
        cache: Optional[ResponseCache] = None,
        **kw: Any,
    ) -> None:
        kw.setdefault("sleep", lambda _s: None)
        super().__init__("fake-model", cache=cache, **kw)
        self.rules: dict[str, Any] = {
            k: (list(v) if isinstance(v, list) else [v]) for k, v in (rules or {}).items()
        }
        self.queue: list[Any] = list(queue or [])
        self.calls: list[dict[str, Any]] = []

    def _complete(self, messages: Messages, json_mode: bool) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        self.calls.append({"system": system, "user": user, "messages": messages, "json_mode": json_mode})
        item = self._next(system)
        if isinstance(item, Exception):
            raise item
        return _render(item)

    def _next(self, system: str) -> Any:
        for needle, responses in self.rules.items():
            if needle in system:
                return responses.pop(0) if len(responses) > 1 else responses[0]
        if self.queue:
            return self.queue.pop(0)
        raise LLMError("FakeLLM: no scripted response for system prompt: " + system[:80])
