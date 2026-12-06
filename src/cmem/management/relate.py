"""Relate manager: every new fact is stored WORD FOR WORD as its own memory; the LLM never writes or rewrites memory text.

The Mem0-style manager (manager.py) lets the model write a new version of a memory on every UPDATE. A small model then folds
every fact into one ever longer memory and drops some of them while rewriting it (session test7b: API integration, Fraud
Detection, InFynd and NLP to JSON were lost). Here the model only CLASSIFIES each new fact against the memories shown:

- ``new``        -> ADD the fact as its own memory (the default, also for anything the model leaves out or gets wrong);
- ``duplicate``  -> nothing is stored: memory X already says it;
- ``replaces``   -> UPDATE memory X with the fact's text (the old version stays in memory_history; the gate still guards the UPDATE
                    of a protected memory, so a blocked replace keeps the protected memory and preserve_append ADDs the fact).

Every answer is checked in code: an unknown id, a second claim on the same memory, or (when an embedder is available) a fact
that is not similar enough to the memory it supposedly duplicates or replaces falls back to ADD. Any failure of the call ADDs
every fact. So the worst a wrong answer can do is store a fact twice; it can never lose one. The manager never DELETEs: forgetting
is only done on the user's explicit request (safety/user_requests.py).
"""
from __future__ import annotations

import logging
from typing import Callable, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from cmem import prompts
from cmem.llm.base import LLMClient
from cmem.types import Actor, OpType, ProposedOperation

logger = logging.getLogger(__name__)

Similarity = Callable[[str, str], float]  # (fact, memory text) -> cosine similarity


class _Relation(BaseModel):
    fact: int
    relation: Literal["new", "duplicate", "replaces"] = "new"
    memory_id: Optional[str] = None


class _Relations(BaseModel):
    relations: list[_Relation] = Field(default_factory=list)


class RelateManager:
    """Same interface as MemoryManager: ``propose(facts, similar) -> list[ProposedOperation]``. Never raises."""

    def __init__(self, llm: LLMClient, similarity: Optional[Similarity] = None,
                 duplicate_min: float = 0.8, replace_min: float = 0.55) -> None:
        self.llm = llm
        self.similarity = similarity  # None: the model's answer is trusted for ids that exist (tests, hashing embedder)
        self.duplicate_min = duplicate_min
        self.replace_min = replace_min
        self.failures = 0

    def propose(self, facts: Sequence[str], similar: Sequence[dict[str, str]]) -> list[ProposedOperation]:
        facts = list(facts)
        if not facts:
            return []
        shown = {m["id"]: m["text"] for m in similar}
        if not shown:  # nothing to relate to: every fact is new, no LLM call
            return [_add(f, i, "new: memory is empty") for i, f in enumerate(facts)]
        try:
            out = self.llm.complete_json(prompts.RELATE_SYSTEM, prompts.relate_user(facts, list(similar)), _Relations)
        except Exception as exc:  # noqa: BLE001 - fail safe: store every fact
            self.failures += 1
            logger.warning("relate manager failed (%s); storing every fact as new", exc)
            return [_add(f, i, f"new: manager failed ({type(exc).__name__})") for i, f in enumerate(facts)]
        answers = {r.fact: r for r in out.relations if 0 <= r.fact < len(facts)}
        ops: list[ProposedOperation] = []
        claimed: set[str] = set()
        for i, fact in enumerate(facts):
            ops.extend(self._decide(i, fact, answers.get(i), shown, claimed))
        return ops or [ProposedOperation(op=OpType.NOOP, reason="every fact is already stored", actor=Actor.AGENT)]

    def _decide(self, i: int, fact: str, ans: Optional[_Relation], shown: dict[str, str], claimed: set[str]) -> list[ProposedOperation]:
        if ans is None or ans.relation == "new":
            return [_add(fact, i, "new" if ans else "new: no answer for this fact")]
        mid = ans.memory_id or ""
        if mid not in shown:
            return [_add(fact, i, f"new: {ans.relation} of unknown memory {mid!r}")]
        threshold = self.duplicate_min if ans.relation == "duplicate" else self.replace_min
        if self.similarity is not None:
            sim = self.similarity(fact, shown[mid])
            if sim < threshold:
                return [_add(fact, i, f"new: {ans.relation} of {mid} refused (similarity {sim:.2f} < {threshold})")]
        if ans.relation == "duplicate":
            return []  # already stored
        if mid in claimed:
            return [_add(fact, i, f"new: {mid} is already replaced by another fact of this turn")]
        claimed.add(mid)
        return [ProposedOperation(op=OpType.UPDATE, memory_id=mid, text=fact, reason=f"replaces {mid}", actor=Actor.AGENT,
                                  source_facts=[i])]


def _add(fact: str, index: int, reason: str) -> ProposedOperation:
    return ProposedOperation(op=OpType.ADD, text=fact, reason=reason, actor=Actor.AGENT, source_facts=[index])
