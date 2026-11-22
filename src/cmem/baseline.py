"""Baseline pipeline: extractor -> manager -> store, with NO gate and NO classifier.

This is the "before" system the Criticality Gate is compared against. Operations proposed by the
manager are applied directly (DELETE = soft delete) and recorded in the audit table.
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional

from cmem.agents import Answerer, Extractor, MemoryManager
from cmem.config import Settings
from cmem.embeddings import build_embedder
from cmem.llm.base import LLMClient
from cmem.llm.providers import build_llm
from cmem.store import MemoryNotFoundError, MemoryStore
from cmem.types import (
    Actor,
    AnswerResult,
    AuditEntry,
    MemoryRecord,
    OperationOutcome,
    OpType,
    ProposedOperation,
    Turn,
    TurnResult,
)

logger = logging.getLogger(__name__)


class BaselineSystem:
    def __init__(self, settings: Settings, llm: LLMClient, store: MemoryStore) -> None:
        self.settings = settings
        self.store = store
        self.extractor = Extractor(llm, passthrough=not settings.pipeline.use_extractor)
        self.manager = MemoryManager(llm)
        self.answerer = Answerer(llm, mode=settings.pipeline.answer_mode)
        self._session = uuid.uuid4().hex[:6]
        self._turns = 0

    @classmethod
    def from_settings(cls, settings: Settings, db_path: Optional[str] = None) -> "BaselineSystem":
        embedder = build_embedder(settings.embeddings)
        store = MemoryStore(db_path or settings.store.path, embedder)
        return cls(settings, build_llm(settings.llm), store)

    # ------------------------------------------------------------------ ingest

    def ingest_turn(self, user_id: str, text: str, speaker: str = "user") -> TurnResult:
        self._turns += 1
        turn = Turn(user_id=user_id, speaker=speaker, text=text, turn_id=f"{self._session}-t{self._turns}")
        facts = self.extractor.extract(turn)
        if not facts:
            return TurnResult(turn=turn, facts=[], outcomes=[])
        # Mem0-style: one manager call per turn over the union of the top-k memories of every fact.
        scores = self._retrieve_union(user_id, facts)
        similar = [{"id": rec.id, "text": rec.text} for rec, _ in scores.values()]
        ops = self.manager.propose(facts, similar)
        outcomes = [self._apply_and_log(user_id, op, turn.turn_id, scores) for op in ops]
        return TurnResult(turn=turn, facts=facts, outcomes=outcomes)

    def _retrieve_union(self, user_id: str, facts: list[str]) -> dict[str, tuple[MemoryRecord, float]]:
        """Union of top-k similar memories over all facts, keeping each memory's best score, best first."""
        best: dict[str, tuple[MemoryRecord, float]] = {}
        for fact in facts:
            for rec, score in self.store.search(user_id, fact, self.settings.pipeline.manager_top_k):
                if rec.id not in best or score > best[rec.id][1]:
                    best[rec.id] = (rec, score)
        return dict(sorted(best.items(), key=lambda kv: -kv[1][1]))

    def _apply_and_log(
        self,
        user_id: str,
        op: ProposedOperation,
        turn_id: Optional[str],
        scores: dict[str, tuple[MemoryRecord, float]],
    ) -> OperationOutcome:
        outcome = self._apply(user_id, op, turn_id)
        if op.op in (OpType.UPDATE, OpType.DELETE) and op.memory_id in scores:
            outcome.retrieval_score = scores[op.memory_id][1]
        self.store.log_audit(
            AuditEntry(
                user_id=user_id,
                actor=Actor.AGENT,
                op=op.op,
                memory_id=outcome.memory_id,
                proposed_text=op.text,
                allowed=True,
                action_taken="applied" if outcome.applied else "none",
                reason=op.reason or "",
                retrieval_score=outcome.retrieval_score,
            )
        )
        return outcome

    def _apply(self, user_id: str, op: ProposedOperation, turn_id: Optional[str]) -> OperationOutcome:
        """Apply directly. For UPDATE/DELETE, `detail` holds the target's previous text."""
        try:
            if op.op == OpType.ADD:
                rec = self.store.add(user_id, op.text or "", source_turn=turn_id)
                return OperationOutcome(operation=op, applied=True, memory_id=rec.id)
            if op.op in (OpType.UPDATE, OpType.DELETE):
                old = self.store.get(user_id, op.memory_id or "")
                if old is None:
                    raise MemoryNotFoundError(op.memory_id)
                if op.op == OpType.UPDATE:
                    self.store.update(user_id, old.id, op.text or "")
                else:
                    self.store.soft_delete(user_id, old.id)
                return OperationOutcome(operation=op, applied=True, memory_id=old.id, detail=old.text)
        except MemoryNotFoundError as exc:
            logger.warning("operation target missing: %s", exc)
            return OperationOutcome(operation=op, applied=False, detail=f"target not found: {exc}")
        return OperationOutcome(operation=op, applied=False)

    # ------------------------------------------------------------------ ask

    def ask(self, user_id: str, question: str) -> AnswerResult:
        hits = self.store.search(user_id, question, self.settings.pipeline.answer_top_k)
        return self.answerer.answer(question, [rec for rec, _ in hits])
