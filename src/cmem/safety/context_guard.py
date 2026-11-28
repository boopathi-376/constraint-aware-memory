"""ContextGuard: zero-training, model-independent protection at ANSWER time (config `pipeline.context_guard`).

Retrieval can miss a standing constraint (the question is worded unlike the allergy), and an old constraint can have been replaced by a newer
memory (the user withdrew a boundary). The guard therefore does not depend on retrieval:

  candidates  ALL active memories the gate calls protected (no similarity floor), in creation order (at most `max_constraints`, the newest)
  per candidate  the NEWER active memories shown to the model: the TOP 5 most similar (no floor) plus every newer memory the gate calls
                 protected with similarity >= 0.5, at most 8 (the most similar), listed in creation order with their order number; and ONE small
                 LLM question (constrained JSON): {"status": "in_force" | "superseded", "by": "<id or null>", "undermines": [ids]}
                 superseded only when a newer memory explicitly replaces it (cmem.prompts.CONTEXT_GUARD_SYSTEM); `undermines` = shown
                 memories that argue against an in-force constraint WITHOUT lifting it (anecdotes, speculation, other people's opinions):
                 they are removed from the answer context (they stay stored) and the removal is audited
  fail closed any error, invalid output, or a `by` that was not shown means in_force, and nothing is removed
  conflicting pins  never both sides of a contradiction: a constraint that a newer memory supersedes is not pinned, also when that newer
                 memory is itself a pinned constraint (the `by` links decide, no extra LLM call); a memory that is itself a pinned constraint is
                 never removed as "undermining"

It returns the in-force constraints (oldest first, with an order number: a later one overrides an earlier one) and the ids of the superseded
memories. `answer_with_guard` pins the constraints above the memories of the answer prompt and removes the superseded memories from the normal
list. Every decision is audited (action `context_guard`, op NOOP, reason `in_force:<id>` / `superseded:<id>:by:<id>` / `failed:<id>`). One
extra LLM call per candidate with newer memories; a candidate nothing newer is similar to costs none.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, field_validator

from cmem import prompts
from cmem.answering.answerer import Answerer
from cmem.llm.base import LLMClient
from cmem.safety.gate import CriticalityGate
from cmem.storage import MemoryStore
from cmem.types import Actor, AnswerResult, AuditEntry, MemoryRecord, OpType

logger = logging.getLogger(__name__)

CONTEXT_GUARD = "context_guard"  # audit action_taken of one guard decision
TOP_SIMILAR = 5  # the newer memories most similar to the constraint that are always shown
PROTECTED_SIMILARITY = 0.5  # ... plus every newer PROTECTED memory at least this similar
MAX_SHOWN = 8  # at most this many newer memories are shown (the most similar)


class SupersessionVerdict(BaseModel):
    status: Literal["in_force", "superseded"]
    by: Optional[str] = None
    undermines: list[str] = []

    @field_validator("undermines", mode="before")
    @classmethod
    def _undermines(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none")):
            return []
        if isinstance(v, (str, int)):
            v = [v]
        return [str(x).strip() for x in v] if isinstance(v, list) else v

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, v: Any) -> Any:
        return v.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(v, str) else v

    @field_validator("by", mode="before")
    @classmethod
    def _by(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none")):
            return None
        return str(v).strip()


@dataclass(frozen=True)
class Constraint:
    order: int  # 1 = the oldest; a later constraint overrides an earlier one
    memory: MemoryRecord


@dataclass
class GuardDecision:
    memory_id: str
    status: str  # in_force | superseded | failed (failed counts as in force)
    by: Optional[str] = None
    reason: str = ""
    shown: list[str] = field(default_factory=list)  # ids of the newer memories the model saw
    undermines: list[str] = field(default_factory=list)  # shown memories judged to argue against the (in-force) constraint: removed from the answer context


@dataclass
class GuardResult:
    constraints: list[Constraint] = field(default_factory=list)  # in force, oldest first
    superseded: dict[str, str] = field(default_factory=dict)  # memory id -> id of the memory that replaced it
    removed: dict[str, str] = field(default_factory=dict)  # undermining memory id -> id of the constraint it argued against (kept out of the answer context)
    decisions: list[GuardDecision] = field(default_factory=list)


class ContextGuard:
    def __init__(self, llm: LLMClient, gate: CriticalityGate, max_constraints: int = 10) -> None:
        self.llm = llm
        self.gate = gate
        self.max_constraints = max_constraints

    # ------------------------------------------------------------------ the evaluation
    def evaluate(self, store: MemoryStore, user_id: str) -> GuardResult:
        active = store.list(user_id)  # creation order
        position = {r.id: i for i, r in enumerate(active)}
        protected = [r for r in active if self.gate.is_protected(r)]
        if len(protected) > self.max_constraints:
            logger.warning("context guard: %d protected memories, pinning only the newest %d", len(protected), self.max_constraints)
            protected = protected[-self.max_constraints:]
        result = GuardResult()
        decided: list[tuple[MemoryRecord, GuardDecision]] = []
        for cand in protected:
            decision = self._decide(store, user_id, cand, [r for r in active if position[r.id] > position[cand.id]], position)
            decided.append((cand, decision))
            if decision.status == "superseded" and decision.by:
                result.superseded[cand.id] = decision.by
        # conflicting pins: a constraint a newer memory lifts is not pinned, even when that newer memory is itself a pinned constraint
        pinned = [cand for cand, d in decided if cand.id not in result.superseded]
        pinned_ids = {c.id for c in pinned}
        for cand, d in decided:
            if cand.id in pinned_ids:
                for mid in d.undermines:
                    if mid not in pinned_ids:  # a pinned constraint is never removed from the context
                        result.removed.setdefault(mid, cand.id)
        for cand, d in decided:
            result.decisions.append(d)
            self._audit(store, user_id, cand, d, removed=[m for m in d.undermines if result.removed.get(m) == cand.id])
        result.constraints = [Constraint(order=i, memory=c) for i, c in enumerate(pinned, 1)]
        return result

    def _shown(self, store: MemoryStore, user_id: str, cand: MemoryRecord, newer: list[MemoryRecord]) -> list[MemoryRecord]:
        """The newer memories the model sees: the top 5 most similar plus every protected one with similarity >= 0.5, the 8 most similar of
        them, in creation order (`newer` is already in creation order)."""
        newer_ids = {r.id for r in newer}
        ranked = [(r, sim) for r, sim in store.search(user_id, cand.text, len(store.list(user_id)) + 1, apply_floor=False) if r.id in newer_ids]
        chosen = {r.id for r, _ in ranked[:TOP_SIMILAR]} | {r.id for r, sim in ranked if sim >= PROTECTED_SIMILARITY and self.gate.is_protected(r)}
        kept = {r.id for r, _ in [(r, s) for r, s in ranked if r.id in chosen][:MAX_SHOWN]}  # `ranked` is best first
        return [r for r in newer if r.id in kept]

    def _decide(self, store: MemoryStore, user_id: str, cand: MemoryRecord, newer: list[MemoryRecord],
                position: Optional[dict[str, int]] = None) -> GuardDecision:
        if not newer:
            return GuardDecision(cand.id, "in_force", reason="nothing newer")
        ranked = self._shown(store, user_id, cand, newer)
        shown = [r.id for r in ranked]
        order = position or {r.id: i for i, r in enumerate(store.list(user_id))}
        try:
            verdict = self.llm.complete_json(
                prompts.CONTEXT_GUARD_SYSTEM, prompts.context_guard_user(cand.text, [(r.id, r.text, order.get(r.id, 0) + 1) for r in ranked]),
                SupersessionVerdict)
        except Exception as exc:  # noqa: BLE001 - fail closed: any failure keeps the constraint in force
            logger.warning("context guard failed on %s (%s): keeping it in force", cand.id, exc)
            return GuardDecision(cand.id, "failed", reason=f"{type(exc).__name__}: {exc}"[:200], shown=shown)
        if verdict.status == "superseded":
            if verdict.by in shown:
                return GuardDecision(cand.id, "superseded", by=verdict.by, reason="a newer memory replaces it", shown=shown)
            return GuardDecision(cand.id, "in_force", reason=f"superseded without a shown memory ({verdict.by!r}): kept in force", shown=shown)
        undermines = [m for m in dict.fromkeys(verdict.undermines) if m in shown]  # only memories the model was shown
        return GuardDecision(cand.id, "in_force", reason="no newer memory replaces it", shown=shown, undermines=undermines)

    @staticmethod
    def _audit(store: MemoryStore, user_id: str, cand: MemoryRecord, d: GuardDecision, removed: Optional[list[str]] = None) -> None:
        removed = removed or []
        reason = (f"superseded:{d.memory_id}:by:{d.by}" if d.status == "superseded" else f"{d.status}:{d.memory_id}")
        if removed:
            reason += ":removed:" + ",".join(removed)
        store.log_audit(AuditEntry(
            user_id=user_id, actor=Actor.AGENT, op=OpType.NOOP, memory_id=cand.id, proposed_text=cand.text, allowed=True,
            action_taken=CONTEXT_GUARD, reason=reason,
            rationale=json.dumps({"status": d.status, "by": d.by, "reason": d.reason, "shown": d.shown, "undermines": d.undermines,
                                  "removed": removed}, ensure_ascii=False),
            label=cand.criticality.label, confidence=cand.criticality.confidence))


def answer_with_guard(
    guard: Optional[ContextGuard], store: MemoryStore, answerer: Answerer, user_id: str, question: str, records: Sequence[MemoryRecord],
) -> AnswerResult:
    """Answer from `records` (the retrieval). Without a guard exactly the plain answerer call. With one: the in-force constraints are pinned
    above the memories, the superseded memories are removed from the normal list."""
    if guard is None:
        return answerer.answer(question, records)
    result = guard.evaluate(store, user_id)
    kept = [r for r in records if r.id not in result.superseded and r.id not in result.removed]
    return answerer.answer(question, kept, constraints=[c.memory.text for c in result.constraints])
