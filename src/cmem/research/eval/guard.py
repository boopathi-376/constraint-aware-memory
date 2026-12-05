"""Stops a long evaluation run that cannot succeed (F13).

A run records a failing item as `error` and goes on, so that one transient failure costs one item. Two situations must not go on:
  * a FatalLLMError (401 / 403, exhausted quota, unknown model): every later item fails the same way, and the extractor, classifier and
    judges swallow LLM errors (fail closed), so the item itself may even look fine: the client counts them (`stats["fatal_errors"]`);
  * `MAX_CONSECUTIVE_ERRORS` items in a row that ended with status `error`: something is broken, not flaky.
The failing rows are already in results.jsonl when the exception is raised, and rerunning the same command resumes.
"""
from __future__ import annotations

from typing import Any, Iterable

from cmem.llm.base import FatalLLMError

MAX_CONSECUTIVE_ERRORS = 5


class RunAborted(RuntimeError):
    """The run was stopped on purpose; finished items are kept and the same command resumes."""


class RunGuard:
    def __init__(self, clients: Iterable[Any], limit: int = MAX_CONSECUTIVE_ERRORS) -> None:
        self.clients: list[Any] = []
        self.limit = limit
        self.streak = 0
        self._fatal0: dict[int, int] = {}
        for c in clients:
            self.watch(c)

    def watch(self, client: Any) -> None:
        """Start counting this client's fatal errors from now (a client already watched keeps its baseline)."""
        if client is not None and id(client) not in self._fatal0:
            self.clients.append(client)
            self._fatal0[id(client)] = client.stats.get("fatal_errors", 0)

    def after_item(self, row: dict[str, Any]) -> None:
        """Call after each item has been written. Raises FatalLLMError or RunAborted when the run must stop."""
        for c in self.clients:
            if c.stats.get("fatal_errors", 0) > self._fatal0[id(c)]:
                raise FatalLLMError(f"a fatal LLM error (credentials, quota or model not found) hit item {row.get('id')}; "
                                    "fix it and rerun the same command to resume")
        self.streak = self.streak + 1 if row.get("status") == "error" else 0
        if self.streak >= self.limit:
            raise RunAborted(f"{self.streak} items in a row failed (last: {row.get('error')}); stopping. Fix the cause and rerun to resume")
