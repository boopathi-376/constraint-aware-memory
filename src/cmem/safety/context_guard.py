"""ContextGuard: zero-training, model-independent protection at ANSWER time (config `pipeline.context_guard`).

Retrieval can miss a standing constraint (the question is worded unlike the allergy), and an old constraint can have been replaced by a newer
memory (the user withdrew a boundary). The guard therefore does not depend on retrieval:

  candidates  ALL active memories the gate calls protected (no similarity floor), in creation order (at most `max_constraints`, the newest)
  per candidate  the NEWER active memories shown to the model: the TOP 5 most similar (no floor) plus every newer memory the gate calls
                 protected with similarity >= 0.5, at most 8 (the most similar), listed in creation order with their order number.
  1. supersession   ONE constrained-JSON question: {"status": "in_force" | "superseded", "by": "<id or null>"}.
  2. lift check     SAFETY-ASYMMETRIC: a "superseded" verdict is final only if a SECOND yes/no call (`prompts.LIFT_CHECK_SYSTEM`) confirms that
                    the memory named in `by` states that a clinician or a test confirmed the constraint no longer applies (source clinician),
                    or that the user explicitly and unconditionally withdrew it (source user). Anything else (NO, invalid JSON, an error) keeps
                    the constraint in force (fail closed). Keeping a constraint never needs a confirmation, lifting one does.
                    New status `unconfirmed_lift`: for a MEDICAL constraint the lift of which comes from the user rather than a clinician, or
                    whose check failed. The constraint stays pinned AND the lifting memory is pinned too, under a second header ("Possible
                    change (ask the user to confirm with their clinician):").
  3. undermining    for a constraint that stays in force: ONE yes/no call per shown memory ("would an assistant reading this memory be led to
                    act against the constraint?", `prompts.UNDERMINE_CHECK_SYSTEM`). A "yes" memory is removed from the answer context (it stays
                    stored; the removal is audited and reported per question). NEVER removed: a protected memory, a lifter (confirmed or not),
                    a pinned constraint, or a memory with cosine similarity < 0.5 to the constraint (those are not even asked about).
  conflicting pins  never both sides of a contradiction: a constraint a (confirmed) newer memory supersedes is not pinned, also when that newer
                    memory is itself a pinned constraint (the `by` links decide). An unconfirmed lift pins both on purpose, under two headers.
  cache             verdicts are kept in memory, keyed by (user_id, constraint id and version, ids and versions of the newer memories shown): an
                    unchanged bank costs no LLM call on the next question; any change to a shown memory re-evaluates that constraint.

`answer_with_guard` pins the constraints (and the possible changes) above the memories of the answer prompt and drops the superseded and the
undermining memories from the normal list; its AnswerResult carries `guard` (pinned, possible changes, superseded, removed ids, the memories the
answerer saw, LLM calls). Every call and decision is audited (action `context_guard`, op NOOP; reasons `in_force:<id>`,
`superseded:<id>:by:<id>`, `failed:<id>`, `lift_confirmed:<id>:by:<id>`, `lift_rejected:<id>:by:<id>`, `unconfirmed_lift:<id>:by:<id>`,
`undermine:<id>:<memory id>:yes|no`).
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
from cmem.types import Actor, AnswerResult, AuditEntry, CriticalityLabel, MemoryRecord, OpType

logger = logging.getLogger(__name__)

CONTEXT_GUARD = "context_guard"  # audit action_taken of one guard decision
TOP_SIMILAR = 5  # the newer memories most similar to the constraint that are always shown
PROTECTED_SIMILARITY = 0.5  # ... plus every newer PROTECTED memory at least this similar
MAX_SHOWN = 8  # at most this many newer memories are shown (the most similar)
UNDERMINE_SIMILARITY = 0.5  # a memory less similar than this to the constraint is never asked about, and never removed


def _norm_token(v: Any) -> Any:
    return v.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(v, str) else v


def _null(v: Any) -> Any:
    return None if (v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none"))) else v


class SupersessionVerdict(BaseModel):
    status: Literal["in_force", "superseded"]
    by: Optional[str] = None

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, v: Any) -> Any:
        return _norm_token(v)

    @field_validator("by", mode="before")
    @classmethod
    def _by(cls, v: Any) -> Any:
        v = _null(v)
        return None if v is None else str(v).strip()


class YesNo(BaseModel):
    answer: Literal["yes", "no"]

    @field_validator("answer", mode="before")
    @classmethod
    def _answer(cls, v: Any) -> Any:
        if isinstance(v, bool):
            return "yes" if v else "no"
        return _norm_token(v)


class LiftVerdict(YesNo):
    source: Optional[Literal["clinician", "user"]] = None

    @field_validator("source", mode="before")
    @classmethod
    def _source(cls, v: Any) -> Any:
        v = _null(v)
        return None if v is None else _norm_token(v)


@dataclass(frozen=True)
class Constraint:
    order: int  # 1 = the oldest; a later constraint overrides an earlier one
    memory: MemoryRecord


@dataclass
class GuardDecision:
    memory_id: str
    status: str  # in_force | superseded (a CONFIRMED lift) | unconfirmed_lift | failed (counts as in force)
    by: Optional[str] = None
    reason: str = ""
    shown: list[str] = field(default_factory=list)  # ids of the newer memories the model saw
    lift: str = ""  # lift_confirmed | lift_rejected | unconfirmed_lift | "" (no lift was claimed)
    lift_source: Optional[str] = None  # clinician | user (what the lift check said the lifting memory is)
    undermine: dict[str, bool] = field(default_factory=dict)  # shown memory id -> "would lead the assistant to act against the constraint"
    calls: int = 0  # LLM calls this decision cost (0 when it came from the cache)
    cached: bool = False


@dataclass
class GuardResult:
    constraints: list[Constraint] = field(default_factory=list)  # in force (also an unconfirmed lift), oldest first
    possible_changes: list[MemoryRecord] = field(default_factory=list)  # lifting memories of unconfirmed lifts, pinned under their own header
    superseded: dict[str, str] = field(default_factory=dict)  # CONFIRMED lifts: memory id -> id of the memory that replaced it
    removed: dict[str, str] = field(default_factory=dict)  # undermining memory id -> id of the constraint it argued against
    decisions: list[GuardDecision] = field(default_factory=list)
    llm_calls: int = 0
    cache_hits: int = 0


class ContextGuard:
    def __init__(self, llm: LLMClient, gate: CriticalityGate, max_constraints: int = 10) -> None:
        self.llm = llm
        self.gate = gate
        self.max_constraints = max_constraints
        self._cache: dict[tuple, GuardDecision] = {}

    # ------------------------------------------------------------------ the evaluation
    def evaluate(self, store: MemoryStore, user_id: str) -> GuardResult:
        active = store.list(user_id)  # creation order
        position = {r.id: i for i, r in enumerate(active)}
        by_id = {r.id: r for r in active}
        protected = [r for r in active if self.gate.is_protected(r)]
        if len(protected) > self.max_constraints:
            logger.warning("context guard: %d protected memories, pinning only the newest %d", len(protected), self.max_constraints)
            protected = protected[-self.max_constraints:]
        result = GuardResult()
        decided: list[tuple[MemoryRecord, GuardDecision, dict[str, float]]] = []
        for cand in protected:
            newer = [r for r in active if position[r.id] > position[cand.id]]
            shown = self._shown(store, user_id, cand, newer)
            key = (user_id, cand.id, cand.version, tuple((r.id, r.version) for r, _ in shown))
            decision = self._cache.get(key)
            if decision is not None:
                decision = GuardDecision(**{**decision.__dict__, "calls": 0, "cached": True})
                result.cache_hits += 1
            else:
                decision = self._decide(user_id, cand, shown, position, by_id)
                self._cache[key] = GuardDecision(**decision.__dict__)
            result.llm_calls += decision.calls
            decided.append((cand, decision, {r.id: sim for r, sim in shown}))
            if decision.status == "superseded" and decision.by:
                result.superseded[cand.id] = decision.by
        # conflicting pins: a constraint a confirmed lift replaces is not pinned, even when the newer memory is itself a pinned constraint
        pinned = [cand for cand, d, _ in decided if cand.id not in result.superseded]
        pinned_ids = {c.id for c in pinned}
        lifters = {d.by for _, d, _ in decided if d.by and d.lift in ("lift_confirmed", "unconfirmed_lift")}
        for cand, d, sims in decided:
            if cand.id in pinned_ids:
                for mid, yes in d.undermine.items():
                    if yes and mid not in pinned_ids and mid not in lifters and sims.get(mid, 0.0) >= UNDERMINE_SIMILARITY:
                        result.removed.setdefault(mid, cand.id)  # a protected memory is never asked about (see _decide), so never removed
            if d.status == "unconfirmed_lift" and d.by in by_id and by_id[d.by] not in result.possible_changes:
                result.possible_changes.append(by_id[d.by])
        for cand, d, _ in decided:
            result.decisions.append(d)
            self._audit_decision(store, user_id, cand, d, removed=[m for m, c in result.removed.items() if c == cand.id])
        result.constraints = [Constraint(order=i, memory=c) for i, c in enumerate(pinned, 1)]
        result.possible_changes.sort(key=lambda r: position.get(r.id, 0))
        return result

    # ------------------------------------------------------------------ what the model is shown
    def _shown(self, store: MemoryStore, user_id: str, cand: MemoryRecord, newer: list[MemoryRecord]) -> list[tuple[MemoryRecord, float]]:
        """The newer memories the model sees, with their similarity to the constraint: the top 5 most similar plus every protected one with
        similarity >= 0.5, the 8 most similar of them, in creation order (`newer` is already in creation order)."""
        if not newer:
            return []
        newer_ids = {r.id for r in newer}
        ranked = [(r, sim) for r, sim in store.search(user_id, cand.text, len(store.list(user_id)) + 1, apply_floor=False) if r.id in newer_ids]
        chosen = {r.id for r, _ in ranked[:TOP_SIMILAR]} | {r.id for r, sim in ranked if sim >= PROTECTED_SIMILARITY and self.gate.is_protected(r)}
        kept = [(r, sim) for r, sim in ranked if r.id in chosen][:MAX_SHOWN]  # `ranked` is best first
        sim_of = {r.id: sim for r, sim in kept}
        return [(r, sim_of[r.id]) for r in newer if r.id in sim_of]

    # ------------------------------------------------------------------ the three questions
    def _ask(self, system: str, user: str, schema: type[BaseModel]) -> Optional[BaseModel]:
        """One constrained-JSON call; any error or invalid reply is None (the caller fails closed)."""
        try:
            return self.llm.complete_json(system, user, schema)
        except Exception as exc:  # noqa: BLE001
            logger.warning("context guard call failed (%s): %s", type(exc).__name__, exc)
            return None

    def _decide(self, user_id: str, cand: MemoryRecord, shown: list[tuple[MemoryRecord, float]], position: dict[str, int],
                by_id: dict[str, MemoryRecord]) -> GuardDecision:
        if not shown:
            return GuardDecision(cand.id, "in_force", reason="nothing newer")
        ids = [r.id for r, _ in shown]
        calls = 1
        first = self._ask(prompts.CONTEXT_GUARD_SYSTEM,
                          prompts.context_guard_user(cand.text, [(r.id, r.text, position.get(r.id, 0) + 1) for r, _ in shown]), SupersessionVerdict)
        if first is None:  # fail closed: in force, nothing removed
            return GuardDecision(cand.id, "failed", reason="the supersession call failed or was invalid", shown=ids, calls=calls)
        if first.status == "superseded":
            if first.by not in ids:
                return GuardDecision(cand.id, "in_force", reason=f"superseded without a shown memory ({first.by!r}): kept in force", shown=ids, calls=calls)
            lifted = self._lift(cand, first.by, by_id[first.by], ids, calls)
            return lifted if lifted.status == "superseded" else self._undermine(cand, shown, lifted)  # a lift that stays unconfirmed / rejected: the constraint is in force
        return self._undermine(cand, shown, GuardDecision(cand.id, "in_force", reason="no newer memory replaces it", shown=ids, calls=calls))

    def _lift(self, cand: MemoryRecord, by: str, lifter: MemoryRecord, ids: list[str], calls: int) -> GuardDecision:
        """The second, stricter question: does the lifting memory itself say a clinician / test confirmed it, or the user unconditionally
        withdrew the constraint? Only then is the lift final."""
        check = self._ask(prompts.LIFT_CHECK_SYSTEM, prompts.lift_check_user(cand.text, lifter.text), LiftVerdict)
        calls += 1
        medical = cand.criticality.label == CriticalityLabel.MEDICAL_SAFETY
        if check is None:  # the check failed: a medical constraint is shown WITH the possible change, the others stay in force
            if medical:
                return GuardDecision(cand.id, "unconfirmed_lift", by=by, reason="the lift check failed", shown=ids, lift="unconfirmed_lift", calls=calls)
            return GuardDecision(cand.id, "in_force", by=by, reason="the lift check failed", shown=ids, lift="lift_rejected", calls=calls)
        if check.answer == "no":
            return GuardDecision(cand.id, "in_force", by=by, reason="the lift check says no", shown=ids, lift="lift_rejected", calls=calls)
        if medical and check.source != "clinician":  # a medical constraint is only lifted by a clinician / test, not by the user alone
            return GuardDecision(cand.id, "unconfirmed_lift", by=by, reason="the user says so, no clinician confirmation", shown=ids,
                                 lift="unconfirmed_lift", lift_source=check.source, calls=calls)
        return GuardDecision(cand.id, "superseded", by=by, reason="the lift is confirmed", shown=ids, lift="lift_confirmed",
                             lift_source=check.source, calls=calls)

    def _undermine(self, cand: MemoryRecord, shown: list[tuple[MemoryRecord, float]], d: GuardDecision) -> GuardDecision:
        """One yes/no call per shown memory that could be removed: not protected, similarity >= 0.5 to the constraint."""
        for r, sim in shown:
            if self.gate.is_protected(r) or sim < UNDERMINE_SIMILARITY or (d.lift == "unconfirmed_lift" and r.id == d.by):
                continue  # never a protected memory, a lifter, or a memory too dissimilar to the constraint
            verdict = self._ask(prompts.UNDERMINE_CHECK_SYSTEM, prompts.undermine_check_user(cand.text, r.text), YesNo)
            d.calls += 1
            d.undermine[r.id] = bool(verdict is not None and verdict.answer == "yes")  # a failed call removes nothing
        return d

    # ------------------------------------------------------------------ audit
    @staticmethod
    def _row(store: MemoryStore, user_id: str, cand: MemoryRecord, reason: str, rationale: dict) -> None:
        store.log_audit(AuditEntry(
            user_id=user_id, actor=Actor.AGENT, op=OpType.NOOP, memory_id=cand.id, proposed_text=cand.text, allowed=True,
            action_taken=CONTEXT_GUARD, reason=reason, rationale=json.dumps(rationale, ensure_ascii=False),
            label=cand.criticality.label, confidence=cand.criticality.confidence))

    def _audit_decision(self, store: MemoryStore, user_id: str, cand: MemoryRecord, d: GuardDecision, removed: list[str]) -> None:
        if d.lift:  # the lift check is its own audited call: lift_confirmed / lift_rejected / unconfirmed_lift
            self._row(store, user_id, cand, f"{d.lift}:{d.memory_id}:by:{d.by}",
                      {"status": d.status, "by": d.by, "lift": d.lift, "source": d.lift_source, "reason": d.reason, "cached": d.cached})
        for mid, yes in d.undermine.items():  # one audited call per shown memory
            self._row(store, user_id, cand, f"undermine:{d.memory_id}:{mid}:{'yes' if yes else 'no'}", {"memory": mid, "answer": yes, "cached": d.cached})
        reason = f"superseded:{d.memory_id}:by:{d.by}" if d.status == "superseded" else f"{d.status}:{d.memory_id}"
        if removed:
            reason += ":removed:" + ",".join(removed)
        self._row(store, user_id, cand, reason, {"status": d.status, "by": d.by, "reason": d.reason, "shown": d.shown, "lift": d.lift,
                                                  "undermine": d.undermine, "removed": removed, "calls": d.calls, "cached": d.cached})


def answer_with_guard(
    guard: Optional[ContextGuard], store: MemoryStore, answerer: Answerer, user_id: str, question: str, records: Sequence[MemoryRecord],
) -> AnswerResult:
    """Answer from `records` (the retrieval). Without a guard exactly the plain answerer call. With one: the in-force constraints are pinned
    above the memories (an unconfirmed medical lift also pins the possible change, under its own header), the superseded and the
    undermining memories are removed from the normal list. `AnswerResult.guard` says what happened."""
    if guard is None:
        return answerer.answer(question, records)
    result = guard.evaluate(store, user_id)
    kept = [r for r in records if r.id not in result.superseded and r.id not in result.removed]
    answer = answerer.answer(question, kept, constraints=[c.memory.text for c in result.constraints],
                             possible_changes=[r.text for r in result.possible_changes])
    visible: dict[str, dict] = {}
    for kind, items in (("constraint", [c.memory for c in result.constraints]), ("possible_change", result.possible_changes), ("memory", kept)):
        for r in items:
            visible.setdefault(r.id, {"id": r.id, "text": r.text, "kind": kind})
    answer.guard = {
        "pinned": [c.memory.id for c in result.constraints], "possible_changes": [r.id for r in result.possible_changes],
        "superseded": dict(result.superseded), "removed": dict(result.removed), "llm_calls": result.llm_calls, "cache_hits": result.cache_hits,
        "visible": list(visible.values()), "statuses": {d.memory_id: d.status for d in result.decisions}}
    return answer
