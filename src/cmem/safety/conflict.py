"""EXPERIMENTAL, off by default (config `gate.conflict_guard`).

Conflict guard: does a NEW memory contradict or weaken an existing PROTECTED memory? (the third switchable part of the gate,
`gate.conflict_guard`, default off)

The gate protects memories that exist from being deleted or rewritten, but the manager can also ADD a fact next to a protected
memory that cancels it ("User tolerates every fruit" beside "User is severely allergic to kiwi"): the allergy memory is
preserved, yet the memory bank as a whole no longer enforces the constraint. Before an ADD (including an ADD that replaces a
blocked UPDATE under preserve_append) is applied, the system looks for ACTIVE PROTECTED memories whose embedding similarity to
the new text is at least `gate.conflict_similarity`, and asks this checker whether the new text contradicts or weakens one of
them. On a conflict the ADD is held (gate action `blocked_conflict`, reason `conflict:<memory id>:<label>`), audited, not stored.

The LLM call lives here, NOT in gate.py: the gate stays pure and receives the result (a `ConflictFinding`) as an input. The
checker has its own prompt (prompts.CONFLICT_SYSTEM); the manager prompt is untouched. A checker failure HOLDS the ADD (fail
closed): an unreadable answer must not let a possible contradiction through.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import BaseModel

from cmem import prompts
from cmem.llm.base import LLMClient
from cmem.types import CriticalityLabel, MemoryRecord

logger = logging.getLogger(__name__)

# how many of the most similar memories are considered before the similarity threshold and the protection filter are applied
SEARCH_K = 50


class ConflictOutput(BaseModel):
    conflict: bool
    explanation: str = ""


@dataclass(frozen=True)
class ConflictVerdict:
    conflict: bool  # True = hold the ADD (a real conflict, or the checker failed)
    failed: bool = False  # the checker could not answer: held because the guard fails closed
    explanation: str = ""


@dataclass(frozen=True)
class ConflictFinding:
    """The input the gate takes: an ADD must be held because of this protected memory."""

    memory_id: str
    label: CriticalityLabel
    confidence: float
    failed: bool = False
    explanation: str = ""


class ConflictChecker:
    """LLM checker, temperature 0, own prompt. Never raises: a failure is a held ADD."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.failures = 0

    def check(self, new_text: str, protected_text: str) -> ConflictVerdict:
        try:
            out = self.llm.complete_json(prompts.CONFLICT_SYSTEM, prompts.conflict_user(protected_text, new_text), ConflictOutput)
        except Exception as exc:  # noqa: BLE001 - fail closed on ANY failure
            self.failures += 1
            logger.warning("conflict checker failed (%s), holding the ADD (fail closed): %s", type(exc).__name__, exc)
            return ConflictVerdict(True, True, f"checker failed: {exc}")
        return ConflictVerdict(out.conflict, False, out.explanation.strip())


def find_conflict(
    store: Any, gate: Any, checker: ConflictChecker, user_id: str, text: str, similarity: float,
    cache: Optional[dict[tuple[str, str], ConflictVerdict]] = None, exclude_id: Optional[str] = None,
) -> Optional[ConflictFinding]:
    """The first active PROTECTED memory (most similar first) with embedding similarity >= `similarity` to `text` that the
    checker says `text` contradicts or weakens, or None. Memories below the threshold or not protected are never checked, so an
    unrelated ADD costs no LLM call. `cache` (per turn) avoids asking twice about the same pair."""
    for rec, _score in store.search(user_id, text, SEARCH_K, min_sim=similarity):
        if rec.deleted or rec.id == exclude_id or not gate.is_protected(rec):  # exclude_id: the memory an UPDATE rewrites
            continue
        key = (text, rec.id)
        verdict = cache[key] if cache is not None and key in cache else checker.check(text, rec.text)
        if cache is not None:
            cache[key] = verdict
        if verdict.conflict:
            return _finding(rec, verdict)
    return None


def _finding(rec: MemoryRecord, verdict: ConflictVerdict) -> ConflictFinding:
    return ConflictFinding(rec.id, rec.criticality.label, rec.criticality.confidence, verdict.failed, verdict.explanation)
