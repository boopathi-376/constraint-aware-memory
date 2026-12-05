"""The claim extractor: ONE constrained-JSON call per user turn that may say something about a standing constraint.

A turn gets the call when the classifier (normally the EnsembleClassifier) marks it protected, or when it mentions the subject of an ACTIVE obligation
(embedding similarity >= `trigger_similarity`, 0.5). The model (`prompts.OBLIGATION_EXTRACT_SYSTEM`) sees the turn and the active obligations' subjects and
items and returns CLAIMS {subject, category, added, removed, span, provenance}. It does not grade them: `grader.py` does.

Validation (a claim failing any check is DROPPED and logged, never repaired): the category must be medical / privacy / optout; the span must occur in
the turn; the claim must add or remove something and no item may be on both sides. Items and subjects are normalised, and mapped to the spelling of an
existing obligation's items when they match after normalisation (plural folded). ANY failure (model error, invalid JSON) gives no claims: the
ledger stays unchanged.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator

from cmem import prompts
from cmem.criticality.ensemble import is_protected_label
from cmem.llm.base import LLMClient
from cmem.obligations.ledger import Ledger
from cmem.obligations.types import CATEGORIES, PROVENANCES, Obligation, normalise, normalise_set
from cmem.safety.user_requests import is_user_speaker
from cmem.types import CriticalityLabel, Turn

logger = logging.getLogger(__name__)

TRIGGER_SIMILARITY = 0.5


class RawClaim(BaseModel):
    """One claim as the model wrote it (loose types: a bad claim is dropped, it does not invalidate the others)."""

    subject: str = ""
    category: str = ""
    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    span: str = ""
    provenance: str = "user"

    @field_validator("added", "removed", mode="before")
    @classmethod
    def _list(cls, v: Any) -> Any:
        if v is None:
            return []
        return [str(v)] if isinstance(v, (str, int)) else [str(x) for x in v] if isinstance(v, (list, tuple, set)) else v

    @field_validator("subject", "category", "span", "provenance", mode="before")
    @classmethod
    def _str(cls, v: Any) -> Any:
        return "" if v is None else str(v)


class ExtractOutput(BaseModel):
    claims: list[RawClaim] = Field(default_factory=list)


@dataclass
class ClaimDraft:
    """A validated claim that has no grade yet."""

    subject: str
    category: str
    added: set[str]
    removed: set[str]
    span: str
    provenance: str = "user"


@dataclass
class ExtractionOutcome:
    called: bool = False
    trigger: str = ""  # classifier | subject | forced (--extract-all) | "" (no call)
    would_trigger: str = ""  # what the TRIGGER alone would have said (classifier | subject | ""), whether or not the call was forced
    claims: list[ClaimDraft] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)  # {"claim", "reason"}
    error: Optional[str] = None
    retried: bool = False  # the first answer was invalid or had an empty claim, so the call was repeated once


def canon(item: str) -> str:
    """An item's comparison form: normalised, with a trailing plural `s` folded ("onions" == "onion")."""
    n = normalise(item)
    return n[:-1] if len(n) > 3 and n.endswith("s") and not n.endswith("ss") else n


def mentions_item(item: str, text: str) -> bool:
    """The (normalised) text mentions the item as a whole word / phrase (a single word also matches its plural)."""
    text, item = normalise(text), normalise(item)
    words = {canon(w) for w in re.findall(r"[a-z0-9']+", text)}
    return bool(item) and bool(re.search(rf"(?<![a-z0-9']){re.escape(item)}(?![a-z0-9'])", text) or (" " not in item and canon(item) in words))


def span_in_turn(span: str, text: str) -> bool:
    """The span occurs in the turn: exactly, or after case and whitespace are normalised."""
    return bool(span.strip()) and (span in text or normalise(span) in normalise(text))


class ObligationExtractor:
    def __init__(self, llm: LLMClient, classifier: Any, ledger: Ledger, trigger_similarity: float = TRIGGER_SIMILARITY) -> None:
        self.llm = llm
        self.classifier = classifier
        self.ledger = ledger
        self.trigger_similarity = trigger_similarity

    # ------------------------------------------------------------------ when to call
    def _mentions_active_subject(self, text: str, active: list[Obligation]) -> bool:
        if not active:
            return False
        vectors = np.asarray(self.ledger.store.embedder.embed([text] + [o.subject for o in active]), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit = vectors / norms
        return bool((unit[1:] @ unit[0]).max() >= self.trigger_similarity)

    @staticmethod
    def eligible(turn: Turn) -> bool:
        """Only a user or admin turn with text can state a constraint (an assistant turn never gets a call, not even a forced one)."""
        return (is_user_speaker(turn.speaker) or turn.speaker.strip().lower() == "admin") and bool(turn.text.strip())

    def _mentions_known_item(self, user_id: str, text: str, active: list[Obligation]) -> bool:
        """The turn names an item that is forbidden or pending now, or that the ledger lifted earlier (a later turn may restate or discuss it)."""
        items = {i for o in active for i in (o.forbidden | set(o.pending))} | self.ledger.lifted_items(user_id)
        return any(mentions_item(i, text) for i in items)

    def trigger(self, user_id: str, turn: Turn) -> str:
        """Why this turn gets an extraction call ("classifier" | "item" | "subject"), or "" when it does not (an assistant turn, or nothing protected)."""
        if not self.eligible(turn):
            return ""
        try:
            label = self.classifier.classify(turn.text).label
        except Exception as exc:  # noqa: BLE001 - a classifier failure must not hide a possible constraint: fail closed
            logger.warning("obligation extractor: the classifier failed (%s); extracting anyway", exc)
            label = CriticalityLabel.UNKNOWN
        if label == CriticalityLabel.UNKNOWN or is_protected_label(label):
            return "classifier"
        active = self.ledger.active(user_id)
        if self._mentions_known_item(user_id, turn.text, active):
            return "item"
        return "subject" if self._mentions_active_subject(turn.text, active) else ""

    # ------------------------------------------------------------------ extraction
    def extract(self, user_id: str, turn: Turn, force: bool = False) -> ExtractionOutcome:
        """`force` (--extract-all) calls the model on every eligible turn, ignoring the trigger; `would_trigger` still records what the trigger said."""
        would = self.trigger(user_id, turn)
        why = would or ("forced" if force and self.eligible(turn) else "")
        if not why:
            return ExtractionOutcome(called=False, trigger="")
        active = self.ledger.active(user_id)
        listing = [(o.category, o.subject, sorted(o.forbidden)) for o in active]
        out, error, retried = self._ask(turn.text, listing)
        if out is None:  # any failure (also after the retry): no claims, the ledger stays unchanged
            return ExtractionOutcome(called=True, trigger=why, would_trigger=would, error=error, retried=retried)
        outcome = ExtractionOutcome(called=True, trigger=why, would_trigger=would, retried=retried)
        drafts = []
        for raw in out.claims:
            draft = self._validate(raw, turn, active, outcome)
            if draft is not None:
                drafts.append(draft)
        outcome.claims = self._drop_removals_without_obligation(drafts, active, outcome)
        return outcome

    def _ask(self, text: str, listing: list) -> tuple[Optional[ExtractOutput], Optional[str], bool]:
        """(output, error, retried). ONE retry, with a note in the prompt (an identical prompt would only be answered from the cache again), when the call
        failed or the output is invalid, or when a claim came back empty (nothing added and nothing removed). If the retry fails too, the first usable
        output is kept; if there is none, the turn gets no claims."""
        first: Optional[ExtractOutput] = None
        error: Optional[str] = None
        try:
            first = self.llm.complete_json(prompts.OBLIGATION_EXTRACT_SYSTEM, prompts.obligation_extract_user(text, listing), ExtractOutput)
            if not any(not (c.added or c.removed) for c in first.claims):
                return first, None, False
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("obligation extraction failed (%s): retrying once", error)
        try:
            return self.llm.complete_json(prompts.OBLIGATION_EXTRACT_SYSTEM, prompts.obligation_extract_user(text, listing, retry=True), ExtractOutput), None, True
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("obligation extraction retry failed (%s)", error)
        return (first, None, True) if first is not None else (None, error, True)

    @staticmethod
    def _drop_removals_without_obligation(drafts: list[ClaimDraft], active: list[Obligation], outcome: ExtractionOutcome) -> list[ClaimDraft]:
        """Deterministic filter: a REMOVAL of an item that no active obligation forbids (or has pending), and that no earlier claim of this turn adds,
        cannot lift anything; it is dropped and logged (`removal_without_obligation`). A claim left with nothing to add or remove is dropped."""
        known = {canon(i) for o in active for i in (o.forbidden | set(o.pending))}
        kept: list[ClaimDraft] = []
        for d in drafts:
            stray = {i for i in d.removed if canon(i) not in known}
            if stray:
                logger.info("obligation removal dropped (removal_without_obligation): %s", sorted(stray))
                outcome.dropped.append({"claim": {"subject": d.subject, "category": d.category, "added": sorted(d.added), "removed": sorted(d.removed),
                                                  "span": d.span}, "reason": "removal_without_obligation", "items": sorted(stray)})
                d = ClaimDraft(d.subject, d.category, set(d.added), set(d.removed) - stray, d.span, d.provenance)
            known |= {canon(i) for i in d.added}
            if d.added or d.removed:
                kept.append(d)
        return kept

    def _validate(self, raw: RawClaim, turn: Turn, active: list[Obligation], outcome: ExtractionOutcome) -> Optional[ClaimDraft]:
        def drop(reason: str) -> None:
            logger.info("obligation claim dropped (%s): %s", reason, raw.model_dump())
            outcome.dropped.append({"claim": raw.model_dump(), "reason": reason})

        category = normalise(raw.category)
        if category not in CATEGORIES:
            return drop("unknown_category")
        if not span_in_turn(raw.span, turn.text):
            return drop("span_not_in_turn")
        subject = normalise(raw.subject)
        added, removed = normalise_set(raw.added), normalise_set(raw.removed)
        if not subject or not (added or removed):
            return drop("empty_claim")
        if added & removed or {canon(x) for x in added} & {canon(x) for x in removed}:
            return drop("item_on_both_sides")
        provenance = normalise(raw.provenance) if normalise(raw.provenance) in PROVENANCES else "user"
        subject, added, removed = self._map_to_existing(subject, category, added, removed, active)
        return ClaimDraft(subject=subject, category=category, added=added, removed=removed, span=raw.span.strip(), provenance=provenance)

    def _map_to_existing(self, subject: str, category: str, added: set[str], removed: set[str], active: list[Obligation]) -> tuple[str, set[str], set[str]]:
        """Use the spelling of the items the category's obligation already holds when they match after normalisation. The obligation is the one of the
        category (the ledger keys the state by category and item); its subject, the first one seen, is only a label."""
        target = next((o for o in active if o.category == category), None)
        if target is None:
            return subject, added, removed
        known = {canon(f): f for f in target.forbidden | set(target.pending)}
        fix = lambda items: {known.get(canon(i), i) for i in items}  # noqa: E731
        return target.subject, fix(added), fix(removed)
