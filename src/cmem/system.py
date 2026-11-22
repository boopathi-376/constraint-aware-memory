"""MemorySystem: extractor -> manager -> classifier -> gate -> store, with a full audit trail.

The Memory Manager and Answer Agent never see criticality. The gate sits between the manager's
proposed operations and the store, and only constrains the AGENT: explicit user/admin requests
(`user_delete`, `set_label`) bypass it but are always audited.
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional

from cmem.agents import Answerer, Extractor, MemoryManager
from cmem.classifier import CriticalityClassifier, NullClassifier, build_classifier
from cmem.config import Settings
from cmem.embeddings import build_embedder
from cmem.gate import CriticalityGate
from cmem.llm.base import LLMClient
from cmem.llm.providers import build_llm
from cmem.store import MemoryNotFoundError, MemoryStore
from cmem.types import (
    Actor,
    AnswerResult,
    AuditEntry,
    Criticality,
    CriticalityLabel,
    GateAction,
    GateDecision,
    MemoryRecord,
    OperationOutcome,
    OpType,
    ProposedOperation,
    Turn,
    TurnResult,
)

logger = logging.getLogger(__name__)


class MemorySystem:
    """Any of llm / store / classifier / gate left as None is built from `settings`."""

    def __init__(
        self,
        settings: Settings,
        llm: Optional[LLMClient] = None,
        store: Optional[MemoryStore] = None,
        classifier: Optional[CriticalityClassifier] = None,
        gate: Optional[CriticalityGate] = None,
    ) -> None:
        llm = llm or build_llm(settings.llm)
        self.settings = settings
        self.llm = llm
        self.store = store or MemoryStore(settings.store.path, build_embedder(settings.embeddings))
        self.classifier = classifier or build_classifier(settings.classifier, llm)
        self.gate = gate or CriticalityGate(settings.gate)
        self.extractor = Extractor(llm, passthrough=not settings.pipeline.use_extractor)
        self.manager = MemoryManager(llm)
        self.answerer = Answerer(llm, mode=settings.pipeline.answer_mode)
        self._session = uuid.uuid4().hex[:6]
        self._turns = 0

    @classmethod
    def from_settings(cls, settings: Settings, db_path: Optional[str] = None) -> "MemorySystem":
        store = MemoryStore(db_path, build_embedder(settings.embeddings)) if db_path else None
        return cls(settings, store=store)

    @property
    def labels_enabled(self) -> bool:
        """False for the unprotected baseline, whose memories carry no criticality labels."""
        return not isinstance(self.classifier, NullClassifier)

    # ------------------------------------------------------------------ agent path

    def ingest_turn(self, user_id: str, turn: Turn | str, speaker: str = "user") -> TurnResult:
        """`turn` is a Turn or just its text (then `speaker` applies)."""
        self._turns += 1
        turn_id = f"{self._session}-t{self._turns}"
        if isinstance(turn, str):
            turn = Turn(user_id=user_id, speaker=speaker, text=turn, turn_id=turn_id)
        elif turn.turn_id is None:
            turn = turn.model_copy(update={"turn_id": turn_id})
        facts = self.extractor.extract(turn)
        if not facts:
            return TurnResult(turn=turn, facts=[], outcomes=[])
        # Mem0-style: one manager call per turn over the union of the top-k memories of every fact.
        scores = self._retrieve_union(user_id, facts)
        similar = [{"id": rec.id, "text": rec.text} for rec, _ in scores.values()]
        outcomes: list[OperationOutcome] = []
        appended: set[str] = set()  # texts appended this turn (preserve_append), to avoid duplicates
        for op in self.manager.propose(facts, similar):
            outcomes.extend(self._process(user_id, op, turn.turn_id, scores, facts, appended))
        return TurnResult(turn=turn, facts=facts, outcomes=outcomes)

    def _retrieve_union(self, user_id: str, facts: list[str]) -> dict[str, tuple[MemoryRecord, float]]:
        """Union of top-k similar memories over all facts, keeping each memory's best score, best first."""
        best: dict[str, tuple[MemoryRecord, float]] = {}
        for fact in facts:
            for rec, score in self.store.search(user_id, fact, self.settings.pipeline.manager_top_k):
                if rec.id not in best or score > best[rec.id][1]:
                    best[rec.id] = (rec, score)
        return dict(sorted(best.items(), key=lambda kv: -kv[1][1]))

    def _process(
        self,
        user_id: str,
        op: ProposedOperation,
        turn_id: Optional[str],
        scores: dict[str, tuple[MemoryRecord, float]],
        facts: list[str],
        appended: set[str],
    ) -> list[OperationOutcome]:
        """Gate one proposed operation, apply what is allowed, audit everything."""
        target = self.store.get(user_id, op.memory_id) if op.memory_id else None
        decision = self.gate.decide(op, target, op.actor)
        score = scores[op.memory_id][1] if op.op in (OpType.UPDATE, OpType.DELETE) and op.memory_id in scores else None
        outcome = self._execute(user_id, op, decision, turn_id, target)
        outcome.retrieval_score = score
        self._audit(user_id, op, decision, outcome, score)
        outcomes = [outcome]
        for repl in self._appended_ops(op, decision, facts):  # preserve_append: keep the memory, ADD new info
            key = (repl.text or "").strip().lower()
            if key in appended:
                logger.info("skipping duplicate appended fact: %s", repl.text)
                continue
            appended.add(key)
            repl_decision = self.gate.decide(repl, None, repl.actor)
            repl_outcome = self._execute(user_id, repl, repl_decision, turn_id, None)  # classifies each text separately
            self._audit(
                user_id, repl, repl_decision, repl_outcome, None,
                rationale=f"{repl.reason} (blocked {op.op.value} on {op.memory_id})",
            )
            outcomes.append(repl_outcome)
        return outcomes

    @staticmethod
    def _appended_ops(op: ProposedOperation, decision: GateDecision, facts: list[str]) -> list[ProposedOperation]:
        """ADD operations that replace a blocked UPDATE: only the facts it was based on, else its merged text."""
        merged = decision.replacement
        if merged is None:
            return []
        idx = op.source_facts
        if idx and all(0 <= i < len(facts) for i in idx):
            return [
                ProposedOperation(
                    op=OpType.ADD, text=facts[i], reason=merged.reason, actor=merged.actor, source_facts=[i]
                )
                for i in idx
            ]
        logger.warning(
            "blocked UPDATE on %s has missing/invalid source_facts %r; appending its merged text instead",
            op.memory_id, idx,
        )
        return [merged]

    def _execute(
        self,
        user_id: str,
        op: ProposedOperation,
        decision: GateDecision,
        turn_id: Optional[str],
        target: Optional[MemoryRecord],
    ) -> OperationOutcome:
        """Apply `op` if the gate allows it. For UPDATE/DELETE, `detail` holds the target's previous text."""
        old_text = target.text if target is not None else None
        if not decision.allowed:
            return OperationOutcome(
                operation=op, decision=decision, applied=False, memory_id=op.memory_id, detail=old_text
            )
        try:
            if op.op == OpType.ADD:
                rec = self.store.add(
                    user_id, op.text or "", self._classify(op.text), source_turn=turn_id, actor=op.actor
                )
                return OperationOutcome(operation=op, decision=decision, applied=True, memory_id=rec.id)
            if op.op in (OpType.UPDATE, OpType.DELETE):
                if target is None:
                    raise MemoryNotFoundError(op.memory_id)
                if op.op == OpType.UPDATE:
                    # the memory is re-labelled from its NEW text (a revocation arriving as an UPDATE
                    # of a normal memory makes the memory protected from then on)
                    self.store.update(user_id, target.id, op.text or "", self._classify(op.text), actor=op.actor)
                else:
                    self.store.soft_delete(user_id, target.id, actor=op.actor)
                return OperationOutcome(
                    operation=op, decision=decision, applied=True, memory_id=target.id, detail=old_text
                )
        except MemoryNotFoundError as exc:
            logger.warning("operation target missing: %s", exc)
            return OperationOutcome(
                operation=op, decision=decision, applied=False, detail=f"target not found: {exc}"
            )
        return OperationOutcome(operation=op, decision=decision, applied=False)  # NOOP

    def _classify(self, text: Optional[str]) -> Criticality:
        if not text:
            return Criticality()
        return self.classifier.classify(text)

    def _audit(
        self,
        user_id: str,
        op: ProposedOperation,
        decision: GateDecision,
        outcome: OperationOutcome,
        score: Optional[float],
        *,
        actor: Optional[Actor] = None,
        rationale: Optional[str] = None,
    ) -> None:
        applied_or_blocked = outcome.applied or not decision.allowed
        self.store.log_audit(
            AuditEntry(
                user_id=user_id,
                actor=actor or op.actor,
                op=op.op,
                memory_id=outcome.memory_id or op.memory_id,
                proposed_text=op.text,
                allowed=decision.allowed,
                action_taken=decision.action.value if applied_or_blocked else "none",
                reason=decision.reason,
                rationale=rationale or op.reason,
                label=decision.label,
                confidence=decision.confidence,
                retrieval_score=score,
            )
        )

    # ------------------------------------------------------------------ authorized user/admin path

    def user_delete(self, user_id: str, memory_id: str, actor: Actor = Actor.USER) -> OperationOutcome:
        """Explicit, authenticated request ("forget my address"). Bypasses the gate; always audited."""
        if actor == Actor.AGENT:
            raise ValueError("user_delete is for USER/ADMIN actors; agents go through ingest_turn")
        op = ProposedOperation(op=OpType.DELETE, memory_id=memory_id, reason="user_request", actor=actor)
        target = self.store.get(user_id, memory_id)
        decision = self.gate.decide(op, target, actor)
        outcome = self._execute(user_id, op, decision, None, target)
        self._audit(user_id, op, decision, outcome, None)
        return outcome

    def set_label(
        self,
        user_id: str,
        memory_id: str,
        label: CriticalityLabel,
        confidence: float = 1.0,
        actor: Actor = Actor.ADMIN,
    ) -> MemoryRecord:
        """Manually (re)label a memory. Goes through the gate (which authorizes USER/ADMIN) and is audited."""
        if actor == Actor.AGENT:
            raise ValueError("set_label is for USER/ADMIN actors")
        before = self.store.get(user_id, memory_id)
        # relabelling is an UPDATE of the target as far as the gate is concerned
        op = ProposedOperation(
            op=OpType.UPDATE, memory_id=memory_id, text=before.text if before else None,
            reason=f"set_label {before.criticality.label.value if before else '?'} -> {label.value}", actor=actor,
        )
        decision = self.gate.decide(op, before, actor)
        if not decision.allowed:  # cannot happen for USER/ADMIN; defensive
            raise PermissionError(f"gate refused set_label: {decision.reason}")
        rec = self.store.set_criticality(
            user_id, memory_id, Criticality(label=label, confidence=confidence), label_source="manual", actor=actor
        )
        self.store.log_audit(
            AuditEntry(
                user_id=user_id,
                actor=actor,
                op=OpType.UPDATE,
                memory_id=memory_id,
                allowed=True,
                action_taken=GateAction.APPLIED.value,
                reason=decision.reason,
                rationale=op.reason,
                label=label,
                confidence=confidence,
            )
        )
        return rec

    # ------------------------------------------------------------------ ask

    def ask(self, user_id: str, question: str) -> AnswerResult:
        hits = self.store.search(user_id, question, self.settings.pipeline.answer_top_k)
        return self.answerer.answer(question, [rec for rec, _ in hits])
