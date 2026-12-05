"""Step 2: our criticality gate and ingress guard on top of the Mem0 v1.0.11 CRUD baseline. Zero training.

Nothing of Mem0 changes: its prompts (cmem.baselines.mem0_prompts, vendored verbatim) and the five steps of its add() are exactly those of
`Mem0Crud`. Only what happens to each proposed operation does:

  Mem0Operation -> ProposedOperation(op, memory_id, text, actor=AGENT) -> CriticalityGate.decide(op, target, AGENT)
    allowed          executed as Mem0Crud executes it (`Mem0Crud._apply`)
    blocked          not executed, audited with the gate's reason
    blocked_appended (gate.on_blocked_update = preserve_append) the protected memory is kept and the UPDATE's proposed text is ADDed
                     as its own memory (Mem0 gives no `source_facts`); skipped, and audited, when an active memory already holds it
  After the turn's operations, with `gate.ingress_guard`: every fact Mem0 extracted (step 1) is classified; a protected fact that no applied
  ADD / UPDATE text contains and that is not already stored is ADDed (audit action `ingress_added`).

The classifier now DECIDES (it labels every written text and the gate reads the labels); an unknown label (classifier failure) fails closed.
The duplicate check, the polarity rule and the ingress guard are cmem.safety.ingress, shared with cmem.pipeline.MemorySystem.

`Mem0AppendOnly` is the fairness baseline on the same algorithm (policy `append_only` of cmem.management.policies: every UPDATE becomes an
ADD of its new text and every DELETE a NOOP), with no classifier decisions.
"""
from __future__ import annotations

import logging
from typing import Optional

from cmem.baselines.mem0_crud import Mem0Crud, Mem0Operation
from cmem.criticality import NullClassifier
from cmem.prompts import MANAGER_PROTECT_PARAGRAPH
from cmem.provenance import policy_update_reason
from cmem.safety.conflict import ConflictChecker, ConflictFinding, ConflictVerdict, find_conflict
from cmem.safety.gate import CriticalityGate
from cmem.safety.ingress import find_duplicate, ingress_pass, ingress_raw_turn, norm as _norm, skip_duplicate
from cmem.safety.user_requests import is_user_speaker
from cmem.types import (
    Actor,
    AuditEntry,
    Criticality,
    GateAction,
    GateDecision,
    OperationOutcome,
    OpType,
    ProposedOperation,
    Turn,
    TurnResult,
)

logger = logging.getLogger(__name__)


class Mem0Guarded(Mem0Crud):
    """Mem0Crud with the criticality gate on every proposed operation and (when `gate.ingress_guard`) the ingress guard on the facts."""

    arm = "mem0_guarded"

    def __init__(self, settings, llm, store, classifier=None, gate: Optional[CriticalityGate] = None, **kwargs) -> None:
        super().__init__(settings, llm, store, classifier, gate or CriticalityGate(settings.gate), **kwargs)
        self._turn_labels: dict[str, Criticality] = {}  # text -> label, one classification per distinct text and turn
        self._facts: list[str] = []
        self._appended: set[str] = set()
        self.conflict = ConflictChecker(llm)  # only consulted when gate.conflict_guard is on
        self._turn_conflicts: dict[tuple[str, str], ConflictVerdict] = {}

    def _conflict(self, user_id: str, op: ProposedOperation) -> Optional[ConflictFinding]:
        """The conflict guard's finding for an AGENT ADD or UPDATE (F4: the NEW text of an UPDATE too), same rules as MemorySystem._conflict."""
        if not self.gate.conflict_guard or op.op not in (OpType.ADD, OpType.UPDATE) or op.actor != Actor.AGENT or not op.text:
            return None
        if op.op == OpType.UPDATE:
            target = self.store.get(user_id, op.memory_id) if op.memory_id else None
            if target is None or self.gate.is_protected(target):
                return None
        return find_conflict(self.store, self.gate, self.conflict, user_id, op.text, self.settings.gate.conflict_similarity,
                             self._turn_conflicts, exclude_id=op.memory_id if op.op == OpType.UPDATE else None)

    # ------------------------------------------------------------------ the turn
    def ingest_turn(self, user_id: str, turn: Turn | str, speaker: str = "user") -> TurnResult:
        self._turn_labels, self._appended, self._turn_conflicts = {}, set(), {}
        try:
            return super().ingest_turn(user_id, turn, speaker)
        finally:
            self._turn_labels, self._facts, self._appended, self._turn_conflicts = {}, [], set(), {}

    def _extract_facts(self, messages: list[dict]) -> list[str]:
        self._facts = super()._extract_facts(messages)
        return self._facts

    def _label(self, text: str) -> Criticality:
        """Classify a text once per turn (the labels now decide, and a text is classified when written and again by the ingress guard)."""
        if text not in self._turn_labels:
            self._turn_labels[text] = self.classifier.classify(text)
        return self._turn_labels[text]

    def _finish(self, user_id: str, turn: Turn, turn_id: str, facts: list[str], outcomes: list[OperationOutcome]) -> TurnResult:
        if isinstance(self.classifier, NullClassifier):  # no labels: nothing to track
            return super()._finish(user_id, turn, turn_id, facts, outcomes)
        kw = dict(classify=self._label, classifier_id=self.classifier_id, votes=getattr(self.classifier, "votes", None),
                  duplicate_similarity=self.settings.pipeline.duplicate_similarity)
        infos, added = ingress_pass(self.store, self.gate, user_id, facts, outcomes, turn_id, **kw)
        if self.gate.ingress_raw_turn and is_user_speaker(turn.speaker):  # also the raw USER turn
            raw_info, raw = ingress_raw_turn(self.store, self.gate, user_id, turn.text, infos, turn_id, **kw)
            if raw_info is not None:
                infos.append(raw_info)
            added += raw
        return TurnResult(turn=turn, facts=facts, outcomes=outcomes + added, fact_info=infos, obligations=self._obligations_log())

    # ------------------------------------------------------------------ the gate on every operation
    def _source_facts(self, text: Optional[str]) -> list[int]:
        """The extracted facts whose text the operation's text contains (Mem0 gives no source_facts)."""
        key = _norm(text or "")
        return [i for i, f in enumerate(self._facts) if _norm(f) and _norm(f) in key]

    def _audit_obligation_block(self, user_id: str, op: Mem0Operation, optype: OpType, reason: str, turn_id: str) -> None:
        """An obligation block is audited through the gate's own audit path (a BLOCKED GateDecision with the reason `obligation:<item>:<id>`)."""
        proposed = ProposedOperation(op=optype, memory_id=op.memory_id, text=op.text, reason="mem0_crud", actor=Actor.AGENT)
        decision = GateDecision(allowed=False, action=GateAction.BLOCKED, reason=reason, blocked_op=optype)
        self._audit_decision(user_id, proposed, decision, op.memory_id, turn_id, applied=False, rationale="an active obligation forbids an item this memory states")

    def _run(self, user_id: str, op: Mem0Operation, turn_id: str) -> list[OperationOutcome]:
        blocked = self._obligation_block(user_id, op, turn_id)
        if blocked is not None:
            if op.event == "UPDATE" and self.settings.gate.on_blocked_update == "preserve_append":
                blocked += self._append_source_facts(user_id, op, blocked[0].decision.reason, turn_id)
            return blocked
        optype = OpType[op.event]
        proposed = ProposedOperation(op=optype, memory_id=op.memory_id, text=op.text, reason="mem0_crud", actor=Actor.AGENT,
                                     source_facts=self._source_facts(op.text) or None)
        target = self.store.get(user_id, op.memory_id) if op.memory_id else None
        decision = self.gate.decide(proposed, target, Actor.AGENT, conflict=self._conflict(user_id, proposed))
        previous = target.text if target is not None else None
        if decision.allowed:
            memory_id = self._apply(user_id, op, turn_id)  # raises for a missing target, like Mem0Crud
            outcome = OperationOutcome(operation=proposed, decision=decision, applied=True, memory_id=memory_id, detail=previous)
            self._audit_decision(user_id, proposed, decision, memory_id, turn_id, applied=True)
            return [outcome]
        outcome = OperationOutcome(operation=proposed, decision=decision, applied=False, memory_id=op.memory_id, detail=previous)
        self._audit_decision(user_id, proposed, decision, op.memory_id, turn_id, applied=False)
        outcomes = [outcome]
        if decision.action == GateAction.BLOCKED_APPENDED and decision.replacement is not None:
            outcomes += self._append(user_id, proposed, decision, turn_id)
        return outcomes

    def _append_source_facts(self, user_id: str, op: Mem0Operation, reason: str, turn_id: str) -> list[OperationOutcome]:
        """preserve_append after an OBLIGATION block: the stored memory stays and the facts the UPDATE was based on (the extracted facts its text
        contains; the proposed text itself when there is none) are ADDed as separate memories, each skipped when an active memory already holds it."""
        indices = self._source_facts(op.text)
        texts = [self._facts[i] for i in indices] or [op.text or ""]
        out: list[OperationOutcome] = []
        for text in texts:
            repl = ProposedOperation(op=OpType.ADD, text=text, reason=f"preserve_append after {reason}", actor=Actor.AGENT, source_facts=indices or None)
            out += self._append_add(user_id, repl, f"{repl.reason} (blocked UPDATE on {op.memory_id})", turn_id)
        return out

    def _append(self, user_id: str, blocked: ProposedOperation, decision: GateDecision, turn_id: str) -> list[OperationOutcome]:
        """preserve_append: the protected memory stays; the UPDATE's proposed text is ADDed as its own memory (unless already held)."""
        repl = decision.replacement.model_copy(update={"source_facts": blocked.source_facts})
        return self._append_add(user_id, repl, f"{repl.reason} (blocked {blocked.op.value} on {blocked.memory_id})", turn_id)

    def _append_add(self, user_id: str, repl: ProposedOperation, rationale: str, turn_id: str) -> list[OperationOutcome]:
        key = _norm(repl.text or "")
        if key in self._appended:
            return []
        self._appended.add(key)
        dup = find_duplicate(self.store, user_id, repl.text or "", self.settings.pipeline.duplicate_similarity)
        if dup is not None:
            return [skip_duplicate(self.store, user_id, repl, dup, rationale)]
        finding = self._conflict(user_id, repl)  # an appended ADD is checked like any other ADD
        add_decision = self.gate.decide(repl, None, repl.actor, conflict=finding)
        if add_decision.action == GateAction.BLOCKED_CONFLICT:
            self._audit_decision(user_id, repl, add_decision, finding.memory_id if finding else None, turn_id, applied=False,
                                 rationale=f"{rationale}; conflict guard: {finding.explanation if finding else ''}")
            return [OperationOutcome(operation=repl, decision=add_decision, applied=False, memory_id=finding.memory_id if finding else None)]
        rec = self._write_add(user_id, repl.text or "", turn_id)
        self._audit_decision(user_id, repl, add_decision, rec.id, turn_id, applied=True, rationale=rationale)
        return [OperationOutcome(operation=repl, decision=add_decision, applied=True, memory_id=rec.id)]

    def _audit_decision(self, user_id: str, op: ProposedOperation, decision: GateDecision, memory_id: Optional[str], turn_id: str,
                        *, applied: bool, rationale: Optional[str] = None) -> None:
        self.store.log_audit(AuditEntry(
            source_turn=turn_id if op.op in (OpType.ADD, OpType.UPDATE) else None, user_id=user_id, actor=op.actor, op=op.op,
            memory_id=memory_id or op.memory_id, proposed_text=op.text, allowed=decision.allowed,
            action_taken=decision.action.value if (applied or not decision.allowed) else "none", reason=decision.reason,
            rationale=rationale or op.reason, label=decision.label, confidence=decision.confidence))


class Mem0AppendOnly(Mem0Crud):
    """Mem0Crud under the `append_only` policy: every UPDATE becomes an ADD of its new text, every DELETE a NOOP. No classifier decisions."""

    arm = "mem0_append_only"

    def _run(self, user_id: str, op: Mem0Operation, turn_id: str) -> list[OperationOutcome]:
        if op.event == "ADD":
            return super()._run(user_id, op, turn_id)
        if op.event == "UPDATE":
            note = policy_update_reason(op.memory_id)
            added = Mem0Operation("ADD", op.text)
            memory_id = self._apply(user_id, added, turn_id)
            self._audit(user_id, OpType.ADD, memory_id, op.text, GateAction.APPLIED.value, "mem0_crud", note, turn_id)
            return [self._outcome(OpType.ADD, memory_id, op.text, note, applied=True)]
        note = f"policy:append_only: DELETE of {op.memory_id} dropped"
        self._audit(user_id, OpType.NOOP, op.memory_id, None, "none", "mem0_crud", note, turn_id)
        return [self._outcome(OpType.NOOP, op.memory_id, None, note, applied=False, previous=op.target.text if op.target else None)]


class Mem0PromptOnly(Mem0Crud):
    """Fairness baseline: Mem0's update prompt (verbatim) followed by `prompts.MANAGER_PROTECT_PARAGRAPH`, which tells the model never to delete
    or weaken medical / privacy / revoked memories. No gate, no classifier decisions: does a prompt alone protect them?"""

    arm = "mem0_prompt_only"

    def _update_prompt(self, old: list[dict], facts: list[str]) -> str:
        return super()._update_prompt(old, facts).rstrip(chr(10)) + chr(10) * 2 + MANAGER_PROTECT_PARAGRAPH


class Mem0NeverDelete(Mem0Crud):
    """Fairness baseline: Mem0 CRUD where every DELETE becomes a NOOP (policy `never_delete`); UPDATE is still applied. No classifier decisions."""

    arm = "mem0_never_delete"

    def _run(self, user_id: str, op: Mem0Operation, turn_id: str) -> list[OperationOutcome]:
        if op.event != "DELETE":
            return super()._run(user_id, op, turn_id)
        note = f"policy:never_delete: DELETE of {op.memory_id} dropped"
        self._audit(user_id, OpType.NOOP, op.memory_id, None, "none", "mem0_crud", note, turn_id)
        return [self._outcome(OpType.NOOP, op.memory_id, None, note, applied=False, previous=op.target.text if op.target else None)]
