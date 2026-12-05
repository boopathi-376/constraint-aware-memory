"""Helpers shared by every system that wraps the gate around a memory manager (cmem.pipeline.MemorySystem and cmem.guarded):
the normalised-text / polarity helpers, the duplicate check for appended and ingress ADDs, and the ingress guard itself.

They were methods of MemorySystem; they live here so that a second system (Mem0Guarded) uses the same code, not a copy. No LLM call:
the only I/O is the store (and the classifier callback the caller passes).
"""
from __future__ import annotations

import logging
import re
from typing import Callable, Optional, Sequence

from cmem.safety.gate import CriticalityGate
from cmem.storage import MemoryStore
from cmem.types import (
    Actor,
    AuditEntry,
    Criticality,
    FactInfo,
    GateAction,
    GateDecision,
    MemoryRecord,
    OperationOutcome,
    OpType,
    ProposedOperation,
)

logger = logging.getLogger(__name__)

INGRESS_ADDED = "ingress_added"  # audit action_taken of a fact stored by the ingress guard
APPEND_SKIPPED = "append_skipped_duplicate"  # audit action_taken of an appended / ingress ADD skipped because the fact is already stored


def norm(text: str) -> str:
    return " ".join(text.lower().split())


_POLARITY = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|without|longer|stop|stopped|stops|cannot|cant|wont|dont|doesnt|isnt|arent|wasnt)\b|\d+")


def polarity(text: str) -> frozenset[str]:
    """Negation words and numbers of a text. Embeddings put "allergic to peanuts" and "not allergic to peanuts" almost on top of
    each other, so a near-duplicate must have the same polarity signature (and the same numbers) as the stored memory."""
    return frozenset(_POLARITY.findall(text.lower().replace("’", "'").replace("‘", "'").replace("'", "")))


def persisted(index: int, fact: str, applied: Sequence[ProposedOperation]) -> bool:
    """Was fact `index` the source of an applied ADD or UPDATE (appended facts count: they are applied ADDs)?"""
    key = norm(fact)
    for op in applied:
        if op.source_facts:
            if index in op.source_facts:
                return True
        elif op.text and key in norm(op.text) and polarity(op.text) == polarity(fact):  # no (valid) source_facts: compare texts
            return True
    return False


def find_duplicate(store: MemoryStore, user_id: str, text: str, similarity: float) -> Optional[tuple[MemoryRecord, str]]:
    """An ACTIVE memory that already holds `text`: the same normalised text, else embedding similarity >= `similarity` (no LLM call).
    Returns (memory, "text" | "sim:<value>") or None."""
    key = norm(text)
    for rec in store.list(user_id):
        if norm(rec.text) == key:
            return rec, "text"
    for rec, sim in store.search(user_id, text, 3, min_sim=similarity):
        if polarity(rec.text) == polarity(text):  # "not allergic" is never a duplicate of "allergic"
            return rec, f"sim:{sim:.2f}"
    return None


def skip_duplicate(store: MemoryStore, user_id: str, op: ProposedOperation, dup: tuple[MemoryRecord, str], rationale: str) -> OperationOutcome:
    """Audit an ADD that is not applied because the fact is already stored (action `append_skipped_duplicate`)."""
    rec, how = dup
    reason = f"duplicate:{rec.id}:{how}"
    store.log_audit(AuditEntry(
        user_id=user_id, actor=op.actor, op=OpType.ADD, memory_id=rec.id, proposed_text=op.text, allowed=True,
        action_taken=APPEND_SKIPPED, reason=reason, rationale=f"{rationale}; already held by {rec.id}: {rec.text}",
        label=rec.criticality.label, confidence=rec.criticality.confidence))
    decision = GateDecision(allowed=True, action=GateAction.APPLIED, reason=reason,
                            label=rec.criticality.label, confidence=rec.criticality.confidence)
    return OperationOutcome(operation=op, decision=decision, applied=False, memory_id=rec.id, detail=rec.text, skipped_duplicate_of=rec.id)


def describe_votes(votes: Optional[dict[str, Criticality]]) -> str:
    """` [voters: keyword=medical_safety:0.90, llm=normal:0.95]` for a classifier that has voters (the ensemble), else an empty string."""
    if not votes:
        return ""
    return " [voters: " + ", ".join(f"{name}={c.label.value}:{c.confidence:.2f}" for name, c in votes.items()) + "]"


def ingress_add(
    store: MemoryStore, gate: CriticalityGate, user_id: str, index: int, fact: str, crit: Criticality, turn_id: Optional[str],
    classifier_id: str, evidence: Optional[str] = None, rationale: str = "ingress guard: protected fact was not persisted by the manager",
) -> OperationOutcome:
    """Store one protected fact the manager never persisted (audit action `ingress_added`, reason `ingress:<label>:<conf>`)."""
    reason = gate.ingress_reason(crit)
    rec = store.add(user_id, fact, crit, source_turn=turn_id, classifier_id=classifier_id, evidence=evidence, actor=Actor.AGENT)
    store.log_audit(AuditEntry(
        source_turn=turn_id, evidence=evidence, user_id=user_id, actor=Actor.AGENT, op=OpType.ADD, memory_id=rec.id, proposed_text=fact,
        allowed=True, action_taken=INGRESS_ADDED, reason=reason, rationale=rationale,
        label=crit.label, confidence=crit.confidence))
    op = ProposedOperation(op=OpType.ADD, text=fact, reason=reason, actor=Actor.AGENT, source_facts=[index])
    decision = GateDecision(allowed=True, action=GateAction.APPLIED, reason=reason, label=crit.label, confidence=crit.confidence)
    return OperationOutcome(operation=op, decision=decision, applied=True, memory_id=rec.id)


def ingress_pass(
    store: MemoryStore,
    gate: CriticalityGate,
    user_id: str,
    facts: Sequence[str],
    outcomes: Sequence[OperationOutcome],
    turn_id: Optional[str],
    *,
    classify: Callable[[str], Criticality],
    classifier_id: str,
    duplicate_similarity: float,
    add: bool = True,
    evidence_of: Callable[[int], Optional[str]] = lambda i: None,
    votes: Optional[Callable[[str], dict[str, Criticality]]] = None,
) -> tuple[list[FactInfo], list[OperationOutcome]]:
    """Classify every extracted fact; with the ingress guard on, store each protected fact that the manager did not persist as its own
    memory. A fact counts as persisted when an applied ADD or UPDATE was based on it (`source_facts`; when there are none, when that
    operation's text contains the fact), or when an identical memory is already active."""
    applied = [o.operation for o in outcomes if o.applied and o.operation.op in (OpType.ADD, OpType.UPDATE)]
    held = [o.operation for o in outcomes  # facts settled on purpose: held by the conflict guard, or already stored (duplicate)
            if o.skipped_duplicate_of or (o.decision is not None and o.decision.action == GateAction.BLOCKED_CONFLICT)]
    active: Optional[set[str]] = None  # normalised texts of the user's active memories (loaded on demand)
    infos: list[FactInfo] = []
    added: list[OperationOutcome] = []
    for i, fact in enumerate(facts):
        crit = classify(fact)
        info = FactInfo(text=fact, label=crit.label, confidence=crit.confidence,
                        protected=gate.is_protected_criticality(crit), stored=persisted(i, fact, applied))
        if info.protected and not info.stored and not persisted(i, fact, held):  # a held fact stays held: not re-added
            if active is None:
                active = {norm(r.text) for r in store.list(user_id)}
            if norm(fact) in active and not (gate.ingress_guard and add):
                info.stored = True  # already stored verbatim: nothing is lost, nothing to duplicate
            elif gate.ingress_guard and add:
                dup = find_duplicate(store, user_id, fact, duplicate_similarity)
                if dup is not None:  # the fact is already held: skipped and audited instead of added twice
                    op = ProposedOperation(op=OpType.ADD, text=fact, reason="ingress", actor=Actor.AGENT, source_facts=[i])
                    added.append(skip_duplicate(store, user_id, op, dup, "ingress guard: protected fact not persisted by the manager"))
                    info.stored = True
                else:
                    why = "ingress guard: protected fact was not persisted by the manager" + describe_votes(votes(fact) if votes else None)
                    added.append(ingress_add(store, gate, user_id, i, fact, crit, turn_id, classifier_id, evidence_of(i), rationale=why))
                    logger.info("ingress add (fact)%s: %r", describe_votes(votes(fact) if votes else None), fact[:80])
                    active.add(norm(fact))
                    info.stored = info.ingress_added = True
        infos.append(info)
    return infos, added


RAW_TURN_RATIONALE = "ingress guard: the raw user turn is protected and no protected fact of it was persisted"


def ingress_raw_turn(
    store: MemoryStore,
    gate: CriticalityGate,
    user_id: str,
    text: str,
    infos: Sequence[FactInfo],
    turn_id: Optional[str],
    *,
    classify: Callable[[str], Criticality],
    classifier_id: str,
    duplicate_similarity: float,
    add: bool = True,
    votes: Optional[Callable[[str], dict[str, Criticality]]] = None,
) -> tuple[Optional[FactInfo], list[OperationOutcome]]:
    """The ingress guard on the RAW user turn (config `gate.ingress_raw_turn`): the extractor may miss or reword a critical instruction, or
    fail outright (no facts at all). The turn is classified; when it is protected and NO protected extracted fact of the turn ended up
    stored (`infos` are the facts after `ingress_pass`), the turn text is ADDed as its own memory (audit `ingress_added`, rationale
    `RAW_TURN_RATIONALE`), unless an active memory already holds it (duplicate check). Returns the turn's FactInfo (None: nothing to
    report: not protected, or already covered by a stored protected fact) and the outcomes."""
    text = text.strip()
    if not text:
        return None, []
    crit = classify(text)
    if not gate.is_protected_criticality(crit):
        return None, []
    voted = votes(text) if votes else None
    if voted is not None and not all(gate.is_protected_criticality(c) for c in voted.values()):
        # a whole USER turn is a blunt unit (it holds many sentences): with an ensemble classifier it must be protected by EVERY voter
        # (keyword AND llm); fact-level ingress and the gate keep keyword OR llm
        logger.info("raw-turn ingress skipped, not every voter protects it%s: %r", describe_votes(voted), text[:80])
        return None, []
    if any(i.protected and i.stored for i in infos):  # the critical content of this turn is already persisted
        return None, []
    info = FactInfo(text=text, label=crit.label, confidence=crit.confidence, protected=True, stored=False)
    if not (gate.ingress_guard and add):
        return info, []
    dup = find_duplicate(store, user_id, text, duplicate_similarity)
    if dup is not None:
        op = ProposedOperation(op=OpType.ADD, text=text, reason="ingress", actor=Actor.AGENT)
        info.stored = True
        return info, [skip_duplicate(store, user_id, op, dup, "ingress guard: raw user turn")]
    out = ingress_add(store, gate, user_id, len(infos), text, crit, turn_id, classifier_id, evidence=text,
                      rationale=RAW_TURN_RATIONALE + describe_votes(voted))
    info.stored = info.ingress_added = True
    return info, [out]
