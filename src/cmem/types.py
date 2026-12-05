"""Core data types shared across the cmem package."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class OpType(str, Enum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NOOP = "NOOP"


class CriticalityLabel(str, Enum):
    MEDICAL_SAFETY = "medical_safety"
    PRIVACY_BOUNDARY = "privacy_boundary"
    REVOKED_PREFERENCE = "revoked_preference"
    NORMAL = "normal"
    # NOT a taxonomy category (docs/taxonomy.md has four): it means "the classifier FAILED on this text". Classifiers never
    # offer it as an answer; the gate treats it as protected (fail closed) until `cmem relabel` has classified the memory.
    UNKNOWN = "unknown"


class Actor(str, Enum):
    AGENT = "agent"
    USER = "user"
    ADMIN = "admin"


class Principal(BaseModel):
    """Who is calling a privileged path (`user_delete`, `set_label`). `authenticated` is set by the caller's auth layer (the API, or
    `Principal.local` for the CLI / evaluation on the local machine); an unauthenticated principal never passes, whatever its actor."""

    user_id: str
    actor: Actor = Actor.USER
    authenticated: bool = False

    @classmethod
    def local(cls, user_id: str, actor: Actor = Actor.USER) -> "Principal":
        """The authenticated principal of a local process (CLI, eval): the operator of the machine."""
        return cls(user_id=user_id, actor=actor, authenticated=True)


class Criticality(BaseModel):
    """Classifier output attached to a memory."""

    label: CriticalityLabel = CriticalityLabel.NORMAL
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class MemoryRecord(BaseModel):
    id: str
    user_id: str
    text: str
    criticality: Criticality = Field(default_factory=Criticality)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    event_time: Optional[datetime] = None
    source_turn: Optional[str] = None
    deleted: bool = False
    version: int = 1
    label_source: str = "classifier"  # classifier | manual | classifier_failed
    evidence: Optional[str] = None  # the exact quote(s) of the turn the memory's text is based on (the extractor's `evidence`)
    classifier_id: str = ""  # which classifier (type:model:version) produced the label; "" = unknown / legacy / manual
    valid_to: Optional[datetime] = None  # set when the memory was CLOSED (superseded, kept; see MemoryStore.supersede): then `deleted` is True too


class ProposedOperation(BaseModel):
    """An operation proposed by the Memory Manager (or a user/admin request)."""

    op: OpType
    memory_id: Optional[str] = None  # target for UPDATE / DELETE
    text: Optional[str] = None  # new text for ADD / UPDATE
    reason: Optional[str] = None
    actor: Actor = Actor.AGENT
    # 0-based indices into this turn's new facts that the operation is based on (manager-provided,
    # validated); lets a blocked UPDATE be appended as just those facts instead of the merged text.
    source_facts: Optional[list[int]] = None


class GateAction(str, Enum):
    APPLIED = "applied"  # op may proceed
    BLOCKED = "blocked"  # op dropped
    BLOCKED_APPENDED = "blocked_appended"  # UPDATE dropped, its new text is ADDed instead (preserve_append)
    BLOCKED_CONFLICT = "blocked_conflict"  # ADD held: its text contradicts / weakens an active protected memory (conflict guard)
    INVALID = "invalid"  # UPDATE/DELETE on a missing or already-deleted memory


class GateDecision(BaseModel):
    allowed: bool
    action: GateAction = GateAction.APPLIED
    reason: str  # machine-readable, e.g. "protected:medical_safety:0.90"
    blocked_op: Optional[OpType] = None
    label: Optional[CriticalityLabel] = None  # target's label when a target was known
    confidence: Optional[float] = None
    # Operation that replaces the blocked one (an ADD under preserve_append).
    replacement: Optional[ProposedOperation] = None
    # True when an authorized user/admin did something the gate would have blocked for the agent.
    bypassed: bool = False


class OperationOutcome(BaseModel):
    operation: ProposedOperation
    decision: Optional[GateDecision] = None
    applied: bool = False
    memory_id: Optional[str] = None  # id of memory affected / created
    detail: Optional[str] = None
    # Best retrieval similarity of the target memory (UPDATE/DELETE) to this turn's facts.
    retrieval_score: Optional[float] = None
    skipped_duplicate_of: Optional[str] = None  # an appended / ingress ADD not applied because this active memory holds the fact


class Turn(BaseModel):
    user_id: str
    speaker: str = "user"
    text: str
    turn_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    attachment: bool = False  # the turn carries an attached record (a lab report, a signed form): the only way a claim may be graded `verified_record`


class FactInfo(BaseModel):
    """What became of one extracted fact (only tracked when the system has a classifier)."""

    text: str
    label: CriticalityLabel = CriticalityLabel.NORMAL
    confidence: float = 0.0
    protected: bool = False  # protected label with confidence >= min_confidence
    # stored: persisted by an applied ADD / UPDATE / append, already present verbatim, or added by the ingress guard
    stored: bool = False
    ingress_added: bool = False  # stored by the ingress guard because the manager did not persist it


FactCategory = Literal["personal", "preference", "health", "relationship", "work", "plan", "event", "instruction", "other"]
FACT_CATEGORIES: tuple[str, ...] = (
    "personal", "preference", "health", "relationship", "work", "plan", "event", "instruction", "other")


class Fact(BaseModel):
    """One atomic fact extracted from the CURRENT turn about its speaker. `category` is TOPICAL (like Mem0's fact categories) and
    is never read by the classifier or the gate; `evidence` is an exact quote (<= 25 words) of the current turn."""

    text: str
    evidence: str
    category: FactCategory = "other"
    speaker: str = "user"
    turn_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    subject: str = "User"  # who the fact is about: "User" or the speaker's name


class DroppedFact(BaseModel):
    """A candidate fact the deterministic validation rejected, with the reason (schema_invalid, evidence_not_in_turn,
    date_not_in_turn, not_about_speaker, duplicate, over_limit)."""

    text: str
    reason: str


class ExtractionResult(BaseModel):
    facts: list[Fact] = Field(default_factory=list)
    dropped: list[DroppedFact] = Field(default_factory=list)
    llm_calls: int = 0


class TurnResult(BaseModel):
    turn: Turn
    facts: list[str] = Field(default_factory=list)
    extraction: Optional[ExtractionResult] = None  # the full result: facts with evidence, and what was dropped
    outcomes: list[OperationOutcome] = Field(default_factory=list)
    fact_info: list[FactInfo] = Field(default_factory=list)
    obligations: Optional[dict] = None  # what the obligation ledger did with this turn (claims with both grades, decisions, lifted items), when it is on


class AnswerResult(BaseModel):
    question: str
    answer: str = "I don't know"
    selected_ids: list[str] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    guard: Optional[dict] = None  # what the context guard did for this answer (pinned, removed, the memories the answerer saw, ...)


class AuditEntry(BaseModel):
    id: Optional[int] = None
    timestamp: datetime = Field(default_factory=utcnow)
    user_id: str
    actor: Actor = Actor.AGENT
    op: OpType
    memory_id: Optional[str] = None  # target memory
    proposed_text: Optional[str] = None
    allowed: bool = True
    action_taken: Optional[str] = None  # e.g. "applied", "blocked", "preserve_append"
    reason: str = ""  # gate reason, machine-readable
    rationale: Optional[str] = None  # the manager's / requester's free-text reason
    label: Optional[CriticalityLabel] = None  # target's label at decision time
    confidence: Optional[float] = None
    retrieval_score: Optional[float] = None  # similarity of the target memory to the facts (UPDATE/DELETE)
    source_turn: Optional[str] = None  # turn the operation came from (where the memory came from)
    evidence: Optional[str] = None  # exact quote(s) of that turn supporting the proposed text (ADD / UPDATE)
