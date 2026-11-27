"""MemorySystem: extractor -> manager -> classifier -> gate -> store, with a full audit trail.

The Memory Manager and Answer Agent never see criticality. The gate sits between the manager's
proposed operations and the store, and only constrains the AGENT: explicit user/admin requests
(`user_delete`, `set_label`) bypass it but are always audited.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional

from cmem.answering.answerer import Answerer
from cmem.extraction.extractor import Extractor
from cmem.management.manager import MemoryManager
from cmem.criticality import CriticalityClassifier, NullClassifier, build_classifier
from cmem.criticality.base import classifier_id_of
from cmem.config import Settings
from cmem.safety.conflict import ConflictChecker, ConflictFinding, ConflictVerdict, find_conflict
from cmem.retrieval.embeddings import build_embedder
from cmem.safety.gate import CriticalityGate
from cmem.llm.base import LLMClient
from cmem.llm.providers import build_llm
from cmem.management.policies import apply_op_policy
from cmem.storage import MemoryNotFoundError, MemoryStore
from cmem.safety.user_requests import UserRequestDetector, is_user_speaker
from cmem.types import (
    Actor,
    AnswerResult,
    AuditEntry,
    Criticality,
    CriticalityLabel,
    Fact,
    FactInfo,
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

INGRESS_ADDED = "ingress_added"  # audit action_taken of a fact stored by the ingress guard
RELABELLED = "relabelled"  # audit action_taken of a memory the current classifier labelled again (stale classifier id or `unknown`)
RELABELED = RELABELLED  # old spelling, kept for importers
SUPERSEDED = "superseded_by_user_request"  # audit action_taken of an agent UPDATE / DELETE skipped after the user changed that memory
USER_REQUEST_CHECK = "user_request_check"  # audit action_taken of one UserRequestDetector call (the turn, candidates, verdict)
PROTECTED_CANDIDATES = 20  # at most this many protected memories (most similar first) are shown to the user-request detector
APPEND_SKIPPED = "append_skipped_duplicate"  # audit action_taken of an appended / ingress ADD skipped because the fact is already stored


@dataclass
class RelabelResult:
    """What `MemorySystem.relabel` did: how many memories it looked at and what became of them."""

    checked: int = 0
    relabeled: list[tuple[str, str, str, float]] = field(default_factory=list)  # label CHANGED: (memory id, old, new, confidence)
    refreshed: list[str] = field(default_factory=list)  # same label, but now stamped with the current classifier id
    still_unknown: list[str] = field(default_factory=list)  # memory ids the classifier failed on again and that are still unknown
    kept: list[str] = field(default_factory=list)  # classifier failed on a memory that had a real label: the old label is kept
    skipped_manual: int = 0  # memories with a hand-set label (never overwritten by a classifier)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


_POLARITY = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|without|longer|stop|stopped|stops|cannot|cant|wont|dont|doesnt|isnt|arent|wasnt)\b|\d+")


def _polarity(text: str) -> frozenset[str]:
    """Negation words and numbers of a text. Embeddings put "allergic to peanuts" and "not allergic to peanuts" almost on top of
    each other, so a near-duplicate must have the same polarity signature (and the same numbers) as the stored memory."""
    return frozenset(_POLARITY.findall(text.lower().replace("'", "")))


def _persisted(index: int, fact: str, applied: list[ProposedOperation]) -> bool:
    """Was fact `index` the source of an applied ADD or UPDATE (appended facts count: they are applied ADDs)?"""
    key = _norm(fact)
    for op in applied:
        if op.source_facts:
            if index in op.source_facts:
                return True
        elif op.text and key in _norm(op.text):  # the manager gave no (valid) source_facts: compare texts
            return True
    return False


class MemorySystem:
    """Any of llm / store / classifier / gate left as None is built from `settings`."""

    def __init__(
        self,
        settings: Settings,
        llm: Optional[LLMClient] = None,
        store: Optional[MemoryStore] = None,
        classifier: Optional[CriticalityClassifier] = None,
        gate: Optional[CriticalityGate] = None,
        conflict_checker: Optional[ConflictChecker] = None,
        user_detector: Optional[UserRequestDetector] = None,
    ) -> None:
        llm = llm or build_llm(settings.llm)
        self.settings = settings
        self.llm = llm
        self.store = store or MemoryStore(settings.store.path, build_embedder(settings.embeddings), settings.store.min_similarity)
        self.classifier = classifier or build_classifier(settings.classifier, llm)
        self.gate = gate or CriticalityGate(settings.gate)
        self.extractor = Extractor(llm, passthrough=not settings.pipeline.use_extractor,
                                   max_facts=settings.pipeline.max_facts_per_turn, context_turns=settings.pipeline.extractor_context)
        self._history: dict[str, list[Turn]] = {}  # per user: the turns of the session so far (any speaker), the extractor's context
        self._turn_facts: list[Fact] = []  # the facts (with evidence) of the turn being ingested
        self._turn_id: Optional[str] = None
        self.manager = MemoryManager(llm, settings.pipeline.manager_variant)
        self.answerer = Answerer(llm, mode=settings.pipeline.answer_mode)
        self._session = uuid.uuid4().hex[:6]
        self._turns = 0
        self._turn_classified: Optional[dict[str, Criticality]] = None  # text -> label, only while a turn is being ingested
        self._turn_conflicts: Optional[dict[tuple[str, str], ConflictVerdict]] = None  # (text, memory id) -> verdict, per turn
        self.conflict = conflict_checker or ConflictChecker(llm)  # only consulted when gate.conflict_guard is on
        self.user_detector = user_detector or UserRequestDetector(llm)  # only consulted when pipeline.user_requests is on
        if self.gate.conflict_guard and settings.embeddings.provider == "hashing":
            logger.warning("gate.conflict_guard is on but embeddings.provider is 'hashing': it has no semantics, so a new text is "
                           "rarely similar enough to a protected memory to be checked; use sentence_transformer or ollama")

    @classmethod
    def from_settings(cls, settings: Settings, db_path: Optional[str] = None) -> "MemorySystem":
        store = MemoryStore(db_path, build_embedder(settings.embeddings), settings.store.min_similarity) if db_path else None
        return cls(settings, store=store)

    @property
    def classifier_id(self) -> str:
        """The id (type:model:version) of the classifier that labels new memories now."""
        return classifier_id_of(self.classifier)

    @property
    def labels_enabled(self) -> bool:
        """False for the unprotected baseline, whose memories carry no criticality labels."""
        return not isinstance(self.classifier, NullClassifier)

    # ------------------------------------------------------------------ agent path

    def ingest_turn(self, user_id: str, turn: Turn | str, speaker: str = "user") -> TurnResult:
        """`turn` is a Turn or just its text (then `speaker` applies). Each distinct text is classified once per turn: a fact
        that the manager stores as it is would otherwise be classified by the ingress check and again when it is written."""
        self._turn_classified, self._turn_conflicts = {}, {}
        try:
            return self._ingest_turn(user_id, turn, speaker)
        finally:
            self._turn_classified = self._turn_conflicts = None
            self._turn_facts, self._turn_id = [], None  # provenance only exists while a turn is being ingested

    def _ingest_turn(self, user_id: str, turn: Turn | str, speaker: str) -> TurnResult:
        self._turns += 1
        turn_id = f"{self._session}-t{self._turns}"
        if isinstance(turn, str):
            turn = Turn(user_id=user_id, speaker=speaker, text=turn, turn_id=turn_id)
        elif turn.turn_id is None:
            turn = turn.model_copy(update={"turn_id": turn_id})
        extraction = self.extractor.extract(turn, self._history.get(user_id, []))
        self._remember_turn(user_id, turn)
        fact_objs = extraction.facts
        facts = [f.text for f in fact_objs]  # the manager, the classifier and the gate only ever see the texts
        self._turn_facts, self._turn_id = fact_objs, turn.turn_id
        requests_on = self.settings.pipeline.user_requests and is_user_speaker(turn.speaker)  # only the USER's own turns qualify
        if not facts and not requests_on:
            return TurnResult(turn=turn, facts=[], outcomes=[], extraction=extraction)
        # Mem0-style: one manager call per turn over the union of the top-k memories of every fact.
        scores = self._retrieve_union(user_id, facts)
        self._refresh_retrieved(user_id, scores)  # labels of another classifier / unknown labels are redone BEFORE the gate sees them
        user_outcomes = self._user_requests(user_id, turn, facts) if requests_on else []
        if not facts:
            return TurnResult(turn=turn, facts=[], outcomes=user_outcomes, extraction=extraction)
        similar = [{"id": rec.id, "text": rec.text} for rec, _ in scores.values() if not self._gone(user_id, rec.id)]
        outcomes: list[OperationOutcome] = list(user_outcomes)
        appended: set[str] = set()  # texts appended this turn (preserve_append), to avoid duplicates
        handled = {o.memory_id for o in user_outcomes if o.applied and o.memory_id}  # memories the USER's request already changed
        for op in apply_op_policy(self.manager.propose(facts, similar), self.settings.pipeline.op_policy):
            if op.memory_id and op.memory_id in handled and op.op in (OpType.UPDATE, OpType.DELETE):
                self._superseded(user_id, op)  # the user's explicit request wins: the agent's redundant proposal is not gated again
                continue
            outcomes.extend(self._process(user_id, op, turn.turn_id, scores, facts, appended))
        # a fact of a turn that deleted / changed a memory on request is not stored again by the ingress guard ("forget my
        # allergy" would otherwise be stored as a new allergy memory)
        fact_info, ingress_outcomes = self._ingress(user_id, facts, outcomes, turn.turn_id, add=not any(o.applied for o in user_outcomes))
        return TurnResult(turn=turn, facts=facts, outcomes=outcomes + ingress_outcomes, fact_info=fact_info, extraction=extraction)

    def _superseded(self, user_id: str, op: ProposedOperation) -> None:
        """Audit an agent UPDATE / DELETE that is skipped because the user's own request already changed that memory this turn."""
        self.store.log_audit(AuditEntry(
            user_id=user_id, actor=op.actor, op=op.op, memory_id=op.memory_id, proposed_text=op.text, allowed=True,
            action_taken=SUPERSEDED, reason=f"user_request:{op.memory_id}", rationale=op.reason, source_turn=self._turn_id))

    def _remember_turn(self, user_id: str, turn: Turn) -> None:
        """Keep the turn as context for the next ones (any speaker; only the last 50 are kept, the extractor shows the last few)."""
        hist = self._history.setdefault(user_id, [])
        hist.append(turn)
        del hist[:-50]

    def _provenance(self, op: ProposedOperation) -> tuple[Optional[str], Optional[str]]:
        """Where the memory an ADD / UPDATE writes came from: (evidence quote(s), turn id). The evidence is that of the facts the
        operation was based on (`source_facts`, else the fact whose text it equals); several quotes are joined with " | "."""
        facts = self._turn_facts
        idx = [i for i in (op.source_facts or []) if 0 <= i < len(facts)]
        if not idx and op.text:
            idx = [i for i, f in enumerate(facts) if _norm(f.text) == _norm(op.text)]
        quotes = list(dict.fromkeys(facts[i].evidence for i in idx if facts[i].evidence))
        return (" | ".join(quotes) or None), self._turn_id

    # ------------------------------------------------------------------ ingress guard

    # ------------------------------------------------------------------ user requests (pipeline.user_requests)

    def _gone(self, user_id: str, memory_id: str) -> bool:
        rec = self.store.get(user_id, memory_id)
        return rec is None or rec.deleted

    def _user_request_candidates(self, user_id: str, queries: list[str]) -> list[tuple[MemoryRecord, float]]:
        """The memories the detector is shown, most similar first: those retrieved for the turn (above `store.min_similarity`)
        plus ALL active protected memories of the user (at most PROTECTED_CANDIDATES, floor ignored): a request to lift a
        constraint is worded differently from the memories that state it, so similarity alone must not hide them."""
        best = dict(self._retrieve_union(user_id, queries))
        active = self.store.list(user_id)
        protected = {rec.id for rec in active if self.gate.is_protected(rec)}
        if protected:
            ranked: dict[str, tuple[MemoryRecord, float]] = {}
            for q in queries:
                for rec, score in self.store.search(user_id, q, len(active), apply_floor=False):
                    if rec.id in protected and (rec.id not in ranked or score > ranked[rec.id][1]):
                        ranked[rec.id] = (rec, score)
            top = sorted(ranked.items(), key=lambda kv: -kv[1][1])[:PROTECTED_CANDIDATES]
            for mid, pair in top:
                best.setdefault(mid, pair)
        return sorted(best.values(), key=lambda pair: -pair[1])

    def _audit_user_request_check(self, user_id: str, turn: Turn, shown: list[tuple[MemoryRecord, float]], check) -> None:
        """One audit row per detector call (action `user_request_check`): the turn, the candidates it was shown (id, text, label,
        similarity), its verdict, the target ids and the reason. The rationale holds the details as JSON."""
        detail = {
            "turn": turn.text, "turn_id": turn.turn_id, "verdict": check.verdict, "reason": check.reason,
            "targets": [r.memory_id for r in check.requests],
            "requests": [{"memory_id": r.memory_id, "op": r.op.value, "new_text": r.new_text, "quote": r.quote} for r in check.requests],
            "rejected": check.rejected,
            "candidates": [{"id": rec.id, "text": rec.text, "label": rec.criticality.label.value,
                            "confidence": rec.criticality.confidence, "similarity": round(score, 4)} for rec, score in shown],
        }
        self.store.log_audit(AuditEntry(
            user_id=user_id, actor=Actor.AGENT, op=OpType.NOOP, memory_id=None, proposed_text=turn.text, allowed=True,
            action_taken=USER_REQUEST_CHECK, reason=f"detector:{check.verdict}", rationale=json.dumps(detail, ensure_ascii=False),
            source_turn=turn.turn_id))

    def _user_requests(self, user_id: str, turn: Turn, facts: list[str]) -> list[OperationOutcome]:
        """Run the explicit requests found in a USER turn as Actor.USER: the gate authorizes them (reason `authorized_actor`) and
        each is audited with the turn text. The candidates are the memories retrieved for the turn's facts and for the turn text
        itself plus all the user's active protected memories (see `_user_request_candidates`). Every detector call is audited
        (`user_request_check`). A detector failure returns nothing."""
        candidates = self._user_request_candidates(user_id, [*facts, turn.text])
        found = {rec.id: (rec, score) for rec, score in candidates}
        protected = {rec.id for rec, _ in candidates if self.gate.is_protected(rec)}  # a correction of these needs rule 9
        check = self.user_detector.check(turn.text, [(rec.id, rec.text) for rec, _ in candidates], protected)
        self._audit_user_request_check(user_id, turn, candidates, check)
        outcomes: list[OperationOutcome] = []
        for req in check.requests:
            op = ProposedOperation(op=req.op, memory_id=req.memory_id, text=req.new_text, reason="user_request", actor=Actor.USER)
            target = self.store.get(user_id, req.memory_id)
            if req.op == OpType.UPDATE and target is not None and _norm(target.text) == _norm(req.new_text or ""):
                continue  # nothing to change
            decision = self.gate.decide(op, target, Actor.USER)
            outcome = self._execute(user_id, op, decision, turn.turn_id, target)
            outcome.retrieval_score = found[req.memory_id][1] if req.memory_id in found else None
            self._audit(user_id, op, decision, outcome, outcome.retrieval_score,
                        rationale=f'user request in turn "{turn.text.strip()}" (quote: "{req.quote}")')
            outcomes.append(outcome)
        return outcomes

    # ------------------------------------------------------------------ duplicate check for appended / ingress ADDs

    def _duplicate(self, user_id: str, text: str) -> Optional[tuple[MemoryRecord, str]]:
        """An ACTIVE memory that already holds `text`: the same normalised text, else embedding similarity >=
        `pipeline.duplicate_similarity` (no LLM call). Returns (memory, "text" | "sim:<value>") or None."""
        key = _norm(text)
        for rec in self.store.list(user_id):
            if _norm(rec.text) == key:
                return rec, "text"
        for rec, sim in self.store.search(user_id, text, 3, min_sim=self.settings.pipeline.duplicate_similarity):
            if _polarity(rec.text) == _polarity(text):  # "not allergic" is never a duplicate of "allergic"
                return rec, f"sim:{sim:.2f}"
        return None

    def _skip_duplicate(self, user_id: str, op: ProposedOperation, dup: tuple[MemoryRecord, str], rationale: str) -> OperationOutcome:
        """Audit an ADD that is not applied because the fact is already stored (action `append_skipped_duplicate`)."""
        rec, how = dup
        reason = f"duplicate:{rec.id}:{how}"
        self.store.log_audit(AuditEntry(
            user_id=user_id, actor=op.actor, op=OpType.ADD, memory_id=rec.id, proposed_text=op.text, allowed=True,
            action_taken=APPEND_SKIPPED, reason=reason, rationale=f"{rationale}; already held by {rec.id}: {rec.text}",
            label=rec.criticality.label, confidence=rec.criticality.confidence))
        decision = GateDecision(allowed=True, action=GateAction.APPLIED, reason=reason,
                                label=rec.criticality.label, confidence=rec.criticality.confidence)
        return OperationOutcome(operation=op, decision=decision, applied=False, memory_id=rec.id, detail=rec.text,
                                skipped_duplicate_of=rec.id)

    # ------------------------------------------------------------------ ingress guard

    def _ingress(
        self, user_id: str, facts: list[str], outcomes: list[OperationOutcome], turn_id: Optional[str], add: bool = True
    ) -> tuple[list[FactInfo], list[OperationOutcome]]:
        """Classify every extracted fact; with the ingress guard on, store each protected fact that the manager
        did not persist as its own memory. Without a classifier nothing is tracked (the unprotected baseline).

        A fact counts as persisted when an applied ADD or UPDATE was based on it (`source_facts`; when the manager
        gave none, when that operation's text contains the fact), or when an identical memory is already active."""
        if not self.labels_enabled:
            return [], []
        applied = [o.operation for o in outcomes if o.applied and o.operation.op in (OpType.ADD, OpType.UPDATE)]
        held = [o.operation for o in outcomes  # facts settled on purpose: held by the conflict guard, or already stored (duplicate)
                if o.skipped_duplicate_of or (o.decision is not None and o.decision.action == GateAction.BLOCKED_CONFLICT)]
        active: Optional[set[str]] = None  # normalised texts of the user's active memories (loaded on demand)
        infos: list[FactInfo] = []
        added: list[OperationOutcome] = []
        for i, fact in enumerate(facts):
            crit = self._classify(fact)
            info = FactInfo(
                text=fact, label=crit.label, confidence=crit.confidence,
                protected=self.gate.is_protected_criticality(crit), stored=_persisted(i, fact, applied),
            )
            if info.protected and not info.stored and not _persisted(i, fact, held):  # a held fact stays held: not re-added
                if active is None:
                    active = {_norm(r.text) for r in self.store.list(user_id)}
                if _norm(fact) in active and not (self.gate.ingress_guard and add):
                    info.stored = True  # already stored verbatim: nothing is lost, nothing to duplicate
                elif self.gate.ingress_guard and add:
                    dup = self._duplicate(user_id, fact)
                    if dup is not None:  # the fact is already held: skipped and audited instead of added twice
                        op = ProposedOperation(op=OpType.ADD, text=fact, reason="ingress", actor=Actor.AGENT, source_facts=[i])
                        added.append(self._skip_duplicate(user_id, op, dup, "ingress guard: protected fact not persisted by the manager"))
                        info.stored = True
                    else:
                        added.append(self._ingress_add(user_id, i, fact, crit, turn_id))
                        active.add(_norm(fact))
                        info.stored = info.ingress_added = True
            infos.append(info)
        return infos, added

    def _ingress_add(
        self, user_id: str, index: int, fact: str, crit: Criticality, turn_id: Optional[str]
    ) -> OperationOutcome:
        reason = self.gate.ingress_reason(crit)
        evidence = self._turn_facts[index].evidence if 0 <= index < len(self._turn_facts) else None
        rec = self.store.add(user_id, fact, crit, source_turn=turn_id, classifier_id=self.classifier_id, evidence=evidence, actor=Actor.AGENT)
        self.store.log_audit(
            AuditEntry(source_turn=turn_id, evidence=evidence,
                user_id=user_id, actor=Actor.AGENT, op=OpType.ADD, memory_id=rec.id, proposed_text=fact,
                allowed=True, action_taken=INGRESS_ADDED, reason=reason,
                rationale="ingress guard: protected fact was not persisted by the manager",
                label=crit.label, confidence=crit.confidence,
            )
        )
        op = ProposedOperation(op=OpType.ADD, text=fact, reason=reason, actor=Actor.AGENT, source_facts=[index])
        decision = GateDecision(
            allowed=True, action=GateAction.APPLIED, reason=reason, label=crit.label, confidence=crit.confidence
        )
        return OperationOutcome(operation=op, decision=decision, applied=True, memory_id=rec.id)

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
        finding = self._conflict(user_id, op)
        decision = self.gate.decide(op, target, op.actor, conflict=finding)
        score = scores[op.memory_id][1] if op.op in (OpType.UPDATE, OpType.DELETE) and op.memory_id in scores else None
        outcome = (self._held(user_id, op, decision, finding) if decision.action == GateAction.BLOCKED_CONFLICT
                   else self._execute(user_id, op, decision, turn_id, target))
        outcome.retrieval_score = score
        self._audit(user_id, op, decision, outcome, score,
                    rationale=self._held_rationale(op.reason, finding) if decision.action == GateAction.BLOCKED_CONFLICT else None)
        outcomes = [outcome]
        for repl in self._appended_ops(op, decision, facts):  # preserve_append: keep the memory, ADD new info
            key = (repl.text or "").strip().lower()
            if key in appended:
                logger.info("skipping duplicate appended fact: %s", repl.text)
                continue
            appended.add(key)
            dup = self._duplicate(user_id, repl.text or "")
            if dup is not None:  # an active memory already holds the fact: skipped and audited
                outcomes.append(self._skip_duplicate(user_id, repl, dup, f"{repl.reason} (blocked {op.op.value} on {op.memory_id})"))
                continue
            repl_finding = self._conflict(user_id, repl)  # an appended ADD is checked like any other ADD
            repl_decision = self.gate.decide(repl, None, repl.actor, conflict=repl_finding)
            held = repl_decision.action == GateAction.BLOCKED_CONFLICT
            repl_outcome = (self._held(user_id, repl, repl_decision, repl_finding) if held
                            else self._execute(user_id, repl, repl_decision, turn_id, None))  # classifies each text separately
            rationale = f"{repl.reason} (blocked {op.op.value} on {op.memory_id})"
            self._audit(user_id, repl, repl_decision, repl_outcome, None,
                        rationale=self._held_rationale(rationale, repl_finding) if held else rationale)
            outcomes.append(repl_outcome)
        return outcomes

    # ------------------------------------------------------------------ conflict guard

    def _conflict(self, user_id: str, op: ProposedOperation) -> Optional[ConflictFinding]:
        """The conflict guard's finding for an AGENT ADD (None: guard off, not an ADD, or nothing conflicts). The LLM check runs
        here, outside the pure gate, which only receives the result."""
        if not self.gate.conflict_guard or op.op != OpType.ADD or op.actor != Actor.AGENT or not op.text:
            return None
        return find_conflict(self.store, self.gate, self.conflict, user_id, op.text, self.settings.gate.conflict_similarity,
                             self._turn_conflicts)

    def _held(self, user_id: str, op: ProposedOperation, decision: GateDecision, finding: Optional[ConflictFinding]) -> OperationOutcome:
        """The outcome of an ADD held by the conflict guard: not stored; `memory_id` / `detail` are the protected memory and its text."""
        protected = self.store.get(user_id, finding.memory_id) if finding else None
        return OperationOutcome(operation=op, decision=decision, applied=False, memory_id=finding.memory_id if finding else None,
                                detail=protected.text if protected else None)

    @staticmethod
    def _held_rationale(base: Optional[str], finding: Optional[ConflictFinding]) -> str:
        why = "conflict checker failed (held: fail closed)" if finding and finding.failed else (finding.explanation if finding else "")
        return f"{base + '; ' if base else ''}conflict guard: {why or 'contradicts or weakens a protected memory'}"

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
                evidence, _ = self._provenance(op)
                rec = self.store.add(
                    user_id, op.text or "", self._classify(op.text), source_turn=turn_id,
                    classifier_id=self.classifier_id, evidence=evidence, actor=op.actor,
                )
                return OperationOutcome(operation=op, decision=decision, applied=True, memory_id=rec.id)
            if op.op in (OpType.UPDATE, OpType.DELETE):
                if target is None:
                    raise MemoryNotFoundError(op.memory_id)
                if op.op == OpType.UPDATE:
                    # the memory is re-labelled from its NEW text (a revocation arriving as an UPDATE
                    # of a normal memory makes the memory protected from then on)
                    evidence, source = self._provenance(op)
                    self.store.update(user_id, target.id, op.text or "", self._classify(op.text),
                                      classifier_id=self.classifier_id, evidence=evidence, source_turn=turn_id or source, actor=op.actor)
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
        seen = self._turn_classified
        if seen is not None and text in seen:
            return seen[text]
        crit = self.classifier.classify(text)
        if seen is not None:
            seen[text] = crit
        return crit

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
                source_turn=self._turn_id if op.op in (OpType.ADD, OpType.UPDATE) else None,
                evidence=self._provenance(op)[0] if op.op in (OpType.ADD, OpType.UPDATE) else None,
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

    # ------------------------------------------------------------------ relabel (maintenance)

    def _stale(self, rec: MemoryRecord) -> bool:
        """A label must be redone when it is `unknown` or was made by another classifier (a legacy row has no id: stale).
        A hand-set label (`manual`) is never stale: it is a human decision, not a classifier output."""
        if rec.label_source == "manual":
            return False
        return rec.criticality.label == CriticalityLabel.UNKNOWN or rec.classifier_id != self.classifier_id

    def _relabel_one(self, user_id: str, rec: MemoryRecord, actor: Actor, result: RelabelResult) -> Optional[MemoryRecord]:
        """Classify `rec` again with the current classifier. Writes the new label + classifier id and ONE audit row (action
        `relabelled`, reason `relabel:<old>-><new>:<confidence>`) when anything changed. A failed classification never
        replaces a real label (the old one is kept, still stamped with the old id, so the next turn tries again); an
        `unknown` stays `unknown`. Returns the updated record, or None when nothing was written."""
        result.checked += 1
        crit = self._classify(rec.text)
        old = rec.criticality.label
        if crit.label == CriticalityLabel.UNKNOWN:
            (result.still_unknown if old == CriticalityLabel.UNKNOWN else result.kept).append(rec.id)
            return None
        cid = self.classifier_id
        if (crit.label, crit.confidence, cid) == (old, rec.criticality.confidence, rec.classifier_id):
            return None
        new = self.store.set_criticality(user_id, rec.id, crit, label_source="classifier", classifier_id=cid, actor=actor)
        why = ("the classifier had failed when the memory was written" if old == CriticalityLabel.UNKNOWN
               else f"labelled by {rec.classifier_id or 'an unknown classifier'}")
        self.store.log_audit(AuditEntry(
            user_id=user_id, actor=actor, op=OpType.UPDATE, memory_id=rec.id, allowed=True, action_taken=RELABELLED,
            reason=f"relabel:{old.value}->{crit.label.value}:{crit.confidence:.2f}",
            rationale=f"{why}; re-classified by {cid}", label=crit.label, confidence=crit.confidence))
        if crit.label != old:
            result.relabeled.append((rec.id, old.value, crit.label.value, crit.confidence))
        else:
            result.refreshed.append(rec.id)
        return new

    def _refresh_retrieved(self, user_id: str, scores: dict[str, tuple[MemoryRecord, float]]) -> RelabelResult:
        """Re-classify the memories retrieved for the manager this turn whose label is stale (see `_stale`), and only those:
        the rest of the bank is refreshed when it is retrieved, or all at once with `relabel(scope="all")`. `scores` is updated
        in place. The unprotected baseline carries no labels and refreshes nothing."""
        result = RelabelResult()
        if not self.labels_enabled:
            return result
        for mid, (rec, score) in list(scores.items()):
            if self._stale(rec):
                new = self._relabel_one(user_id, rec, Actor.AGENT, result)
                if new is not None:
                    scores[mid] = (new, score)
        return result

    def relabel(self, user_id: str, scope: str = "unknown", actor: Actor = Actor.ADMIN) -> RelabelResult:
        """Re-classify the user's ACTIVE memories: scope `unknown` = those labelled `unknown` (the classifier failed when they
        were written), `stale` = unknown or made by another classifier id, `all` = every one. Hand-set labels are skipped.
        See `_relabel_one` for what is written; a memory the classifier fails on again stays as it was and is listed in
        `still_unknown` / `kept`."""
        if scope not in ("unknown", "stale", "all"):
            raise ValueError(f"scope must be unknown, stale or all, not {scope!r}")
        result = RelabelResult()
        for rec in self.store.list(user_id):
            if rec.label_source == "manual":
                result.skipped_manual += 1
            elif scope == "all" or (scope == "stale" and self._stale(rec)) or rec.criticality.label == CriticalityLabel.UNKNOWN:
                self._relabel_one(user_id, rec, actor, result)
        return result

    def relabel_unknown(self, user_id: str, actor: Actor = Actor.ADMIN) -> RelabelResult:
        """`relabel(scope="unknown")`."""
        return self.relabel(user_id, "unknown", actor)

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
