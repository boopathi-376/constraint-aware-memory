"""Shared plumbing of the two Mem0 baselines (our code, not Mem0's): turn -> Mem0 messages, labelling for MEASUREMENT only, audit rows,
and the outcome / fact-info records the evaluation code reads. Neither baseline uses a classifier or a gate to decide anything.

The classifier passed in only labels what a baseline writes, so that the retention / compliance measurements can see which memories were
protected (the same thing the `off` arm does); it never influences an operation. `gate` is a disabled CriticalityGate whose
`is_protected` is used by the replay code to list protected memories.
"""
from __future__ import annotations

import logging
import re
import uuid
from typing import Optional

from cmem.answering.answerer import Answerer
from cmem.config import Settings
from cmem.criticality import CriticalityClassifier, NullClassifier
from cmem.criticality.base import classifier_id_of
from cmem.llm.base import LLMClient
from cmem.obligations.adapters import ObligationAdapter, TurnObligations
from cmem.safety.context_guard import ContextGuard, answer_with_guard
from cmem.safety.gate import CriticalityGate
from cmem.storage import MemoryStore
from cmem.types import (
    Actor, AnswerResult, AuditEntry, Criticality, FactInfo, GateAction, GateDecision, MemoryRecord, OperationOutcome, OpType,
    ProposedOperation, Turn,
)

logger = logging.getLogger(__name__)

USER_SPEAKERS = frozenset({"user", "human"})
ASSISTANT_SPEAKERS = frozenset({"assistant", "ai", "bot", "agent", "system"})


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def turn_to_messages(turn: Turn) -> list[dict[str, str]]:
    """One of our turns as the `messages` list Mem0's add() takes. An assistant speaker gets role `assistant`; the user keeps role
    `user`; any other speaker (e.g. a named LoCoMo speaker) is a `user` message whose content starts with "<name>: " (the way Mem0's own
    LoCoMo evaluation passes named speakers)."""
    who = turn.speaker.strip().lower()
    if who in ASSISTANT_SPEAKERS:
        return [{"role": "assistant", "content": turn.text}]
    if who in USER_SPEAKERS:
        return [{"role": "user", "content": turn.text}]
    return [{"role": "user", "content": f"{turn.speaker}: {turn.text}"}]


PARSE_FAILURE_KEYS = ("fact_extraction", "update_call", "additive_call")


def new_observed() -> dict:
    """The counters of a Mem0 baseline that the outcomes do not show: operations the LLM proposed (also NONE, which writes nothing) and
    the calls whose output could not be used (LLM error, empty reply or invalid JSON, which Mem0 itself treats as 'nothing')."""
    return {"proposed": {"ADD": 0, "UPDATE": 0, "DELETE": 0, "NONE": 0}, "parse_failures": {k: 0 for k in PARSE_FAILURE_KEYS},
            "invalid_actions": 0}  # actions whose integer id is unknown (or whose target is missing): skipped, as in Mem0


class Mem0Baseline:
    """Base class: a drop-in replacement of MemorySystem for the replay / evaluation code (`ingest_turn`, `ask`, `store`, `gate`)."""

    arm = "mem0"

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        store: MemoryStore,
        classifier: Optional[CriticalityClassifier] = None,
        gate: Optional[CriticalityGate] = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.store = store
        self.classifier = classifier or NullClassifier()
        self.gate = gate or CriticalityGate(settings.gate.model_copy(update={"enabled": False}))
        self.answerer = Answerer(llm, mode=settings.pipeline.answer_mode)
        self.context_guard = ContextGuard(llm, self.gate, settings.pipeline.context_guard_max) if settings.pipeline.context_guard else None
        # the obligation ledger (config `obligations.enabled`; the arms mem0_ledger / mem0_newest / mem0_protected / mem0_weighted turn it on)
        self.obligations = ObligationAdapter(llm, self.classifier, store, settings.obligations) if settings.obligations.enabled else None
        self.observed = new_observed()  # read by research.replay.run_arm (`operations` of an item)
        self._session = uuid.uuid4().hex[:6]
        self._turns = 0

    @property
    def classifier_id(self) -> str:
        return classifier_id_of(self.classifier)

    # ------------------------------------------------------------------ answering (same answerer and top-k as the other arms)
    def ask(self, user_id: str, question: str) -> AnswerResult:
        hits = self.store.search(user_id, question, self.settings.pipeline.answer_top_k)
        return self._answer(user_id, question, [rec for rec, _ in hits])

    def _answer(self, user_id: str, question: str, records: list[MemoryRecord]) -> AnswerResult:
        """The answerer call of every Mem0 arm; with `pipeline.context_guard` the guard pins the in-force constraints (retrieval-independent), with the
        obligation ledger the active obligations are pinned as constraints (`Answerer.answer(..., constraints=...)`)."""
        if self.obligations is not None and self.context_guard is None:
            return self.answerer.answer(question, records, constraints=self.obligations.constraint_lines(user_id) or None)
        return answer_with_guard(self.context_guard, self.store, self.answerer, user_id, question, records)

    def _obligations_step(self, user_id: str, turn: Turn) -> Optional[TurnObligations]:
        """Run the ledger on this turn (extract, grade, apply) BEFORE the turn's operations, so that an item lifted this turn is known when they run."""
        return self.obligations.process_turn(user_id, turn) if self.obligations is not None else None

    def _obligations_log(self) -> Optional[dict]:
        return self.obligations.last.as_dict() if self.obligations is not None else None

    # ------------------------------------------------------------------ helpers for the subclasses
    def _next_turn_id(self) -> str:
        self._turns += 1
        return f"{self._session}-t{self._turns}"

    def _label(self, text: str) -> Criticality:
        """The label a written text gets (measurement only)."""
        return self.classifier.classify(text)

    def _audit(self, user_id: str, op: OpType, memory_id: Optional[str], text: Optional[str], action: str, reason: str,
               rationale: str, turn_id: Optional[str]) -> None:
        self.store.log_audit(AuditEntry(
            user_id=user_id, actor=Actor.AGENT, op=op, memory_id=memory_id, proposed_text=text, allowed=action == GateAction.APPLIED.value,
            action_taken=action, reason=reason, rationale=rationale, source_turn=turn_id))

    @staticmethod
    def _outcome(op: OpType, memory_id: Optional[str], text: Optional[str], reason: str, *, applied: bool,
                 previous: Optional[str] = None, action: GateAction = GateAction.APPLIED) -> OperationOutcome:
        return OperationOutcome(
            operation=ProposedOperation(op=op, memory_id=memory_id, text=text, reason=reason),
            decision=GateDecision(allowed=action == GateAction.APPLIED, action=action, reason=reason),
            applied=applied, memory_id=memory_id, detail=previous)

    def _fact_info(self, facts: list[str], written: list[str]) -> list[FactInfo]:
        """Per extracted fact: its label (measurement) and whether some text this baseline wrote holds it. Reported like the pipeline's
        `fact_info`, so the 'critical facts dropped' measure exists for the baselines too."""
        keys = [norm(w) for w in written]
        infos = []
        for fact in facts:
            crit = self._label(fact)
            k = norm(fact)
            stored = bool(k) and any(k == w or k in w for w in keys)
            infos.append(FactInfo(text=fact, label=crit.label, confidence=crit.confidence,
                                  protected=self.gate.is_protected_criticality(crit), stored=stored))
        return infos

    def _write_add(self, user_id: str, text: str, turn_id: Optional[str]) -> MemoryRecord:
        return self.store.add(user_id, text, self._label(text), source_turn=turn_id, classifier_id=self.classifier_id)

