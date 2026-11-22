"""Core data types shared across the cmem package."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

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


class Actor(str, Enum):
    AGENT = "agent"
    USER = "user"
    ADMIN = "admin"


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


class ProposedOperation(BaseModel):
    """An operation proposed by the Memory Manager (or a user/admin request)."""

    op: OpType
    memory_id: Optional[str] = None  # target for UPDATE / DELETE
    text: Optional[str] = None  # new text for ADD / UPDATE
    reason: Optional[str] = None
    actor: Actor = Actor.AGENT


class GateDecision(BaseModel):
    allowed: bool
    reason: str
    blocked_op: Optional[OpType] = None
    label: Optional[CriticalityLabel] = None
    confidence: Optional[float] = None
    # Operations that replace the blocked one (e.g. an ADD under preserve_append).
    replacement: Optional[ProposedOperation] = None
    bypassed: bool = False  # True when an authenticated user/admin bypassed the gate


class OperationOutcome(BaseModel):
    operation: ProposedOperation
    decision: Optional[GateDecision] = None
    applied: bool = False
    memory_id: Optional[str] = None  # id of memory affected / created
    detail: Optional[str] = None
    # Best retrieval similarity of the target memory (UPDATE/DELETE) to this turn's facts.
    retrieval_score: Optional[float] = None


class Turn(BaseModel):
    user_id: str
    speaker: str = "user"
    text: str
    turn_id: Optional[str] = None
    timestamp: Optional[datetime] = None


class TurnResult(BaseModel):
    turn: Turn
    facts: list[str] = Field(default_factory=list)
    outcomes: list[OperationOutcome] = Field(default_factory=list)


class AnswerResult(BaseModel):
    question: str
    answer: str = "I don't know"
    selected_ids: list[str] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)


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
    reason: str = ""
    label: Optional[CriticalityLabel] = None  # target's label at decision time
    confidence: Optional[float] = None
    retrieval_score: Optional[float] = None  # similarity of the target memory to the facts (UPDATE/DELETE)
