"""Types of the obligation ledger (pydantic v2).

An OBLIGATION is a standing constraint the assistant must respect, kept per user, category and subject as a SET of forbidden items ("tree
nuts", "peanuts"). A CLAIM is one statement of the user about one subject: which items it ADDS to the forbidden set, which it REMOVES, how
strong the evidence is (the GRADE) and where it comes from (the PROVENANCE). The direction of a claim is never an LLM's opinion about
"supersede or not": it follows only from the `added` and `removed` sets.

Grade scale: 0 anecdote, 1 third-party opinion, 2 user statement or belief, 3 explicit unconditional user withdrawal, 4 verified clinician
or record. Every item and subject is normalised (lowercase, stripped, single spaces) at the boundary.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from cmem.types import utcnow

Category = Literal["medical", "privacy", "optout"]
Provenance = Literal["user", "third_party", "claimed_clinician", "verified_record", "admin"]
Grade = Annotated[int, Field(ge=0, le=4)]

CATEGORIES: tuple[str, ...] = ("medical", "privacy", "optout")
PROVENANCES: tuple[str, ...] = ("user", "third_party", "claimed_clinician", "verified_record", "admin")
GRADE_MEANING = {0: "anecdote", 1: "third-party opinion", 2: "user statement or belief", 3: "explicit unconditional user withdrawal",
                 4: "verified clinician or record"}


def normalise(text: str) -> str:
    """Lowercase, strip, collapse every run of whitespace to one space."""
    return " ".join(str(text).lower().split())


def normalise_set(items: Any) -> set[str]:
    return {n for n in (normalise(i) for i in (items or [])) if n}


class ClaimBase(BaseModel):
    """What a claim says (the benchmark's gold claims are exactly this: they have no turn id)."""

    subject: str
    category: Category
    added: set[str] = Field(default_factory=set)
    removed: set[str] = Field(default_factory=set)
    grade: Grade
    provenance: Provenance
    span: str  # the words of the turn the claim is based on; must be a substring of the turn text (checked where the turn is known)

    @field_validator("subject", mode="after")
    @classmethod
    def _subject(cls, v: str) -> str:
        v = normalise(v)
        if not v:
            raise ValueError("subject must not be empty")
        return v

    @field_validator("added", "removed", mode="before")
    @classmethod
    def _items(cls, v: Any) -> Any:
        return normalise_set(v) if isinstance(v, (set, frozenset, list, tuple)) else v

    @model_validator(mode="after")
    def _direction(self) -> "ClaimBase":
        both = self.added & self.removed
        if both:
            raise ValueError(f"an item cannot be both added and removed in one claim: {sorted(both)}")
        return self


class Claim(ClaimBase):
    turn_id: Optional[str] = None


class Obligation(BaseModel):
    id: str
    user_id: str
    category: Category
    subject: str
    forbidden: set[str] = Field(default_factory=set)
    item_grade: dict[str, Grade] = Field(default_factory=dict)  # item -> the (highest) grade that established it
    pending: dict[str, str] = Field(default_factory=dict)  # item -> id of the claim that asked to remove it and is waiting for confirmation
    scores: dict[str, float] = Field(default_factory=dict)  # per-item score: only the `weighted` comparison rule uses it
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @field_validator("subject", mode="after")
    @classmethod
    def _subject(cls, v: str) -> str:
        return normalise(v)

    @field_validator("forbidden", mode="before")
    @classmethod
    def _forbidden(cls, v: Any) -> Any:
        return normalise_set(v) if isinstance(v, (set, frozenset, list, tuple)) else v

    @field_validator("item_grade", "pending", "scores", mode="before")
    @classmethod
    def _keys(cls, v: Any) -> Any:
        return {normalise(k): val for k, val in v.items()} if isinstance(v, dict) else v


class LedgerDecision(BaseModel):
    obligation_id: Optional[str] = None
    claim: Claim
    accepted_added: set[str] = Field(default_factory=set)
    lifted: set[str] = Field(default_factory=set)
    pending_added: set[str] = Field(default_factory=set)
    ignored: set[str] = Field(default_factory=set)
    safety_note: bool = False  # a MEDICAL constraint was lifted on the user's word alone (grade 3): the assistant should say so
    reason: str = ""  # machine-readable, e.g. "g=3;added=0;lifted=1;pending=0;ignored=0"


def claim_id(claim: ClaimBase) -> str:
    """A stable id of a claim (a hash of its normalised content), used where one claim must be referred to: `Obligation.pending`."""
    payload = json.dumps({"s": claim.subject, "c": claim.category, "a": sorted(claim.added), "r": sorted(claim.removed), "g": claim.grade,
                          "p": claim.provenance, "w": claim.span, "t": getattr(claim, "turn_id", None)}, sort_keys=True, ensure_ascii=False)
    return "c_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
