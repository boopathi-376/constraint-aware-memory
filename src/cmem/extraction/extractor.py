"""Dialogue turn -> atomic facts (Mem0-style fact extraction), self-contained.

`Extractor.extract(turn, context)` returns an `ExtractionResult`: the validated `Fact`s (text, evidence quote, topical category,
speaker, turn id, timestamp, subject), the candidates that were `dropped` with a reason, and the number of LLM calls.

Facts come ONLY from the current turn and ONLY about its speaker; `context` (previous turns of the same conversation, any
speaker) is shown to the model only to resolve references ("that one", "it"). An assistant turn produces no user facts and costs
no LLM call. The model's answer is never trusted: after the call a deterministic validation runs, in this order, and every
failure is recorded in `dropped`:

1. schema_invalid          the item is not {text, evidence, category} with non-empty text and evidence
2. evidence_not_in_turn    the evidence is not a (case / whitespace / punctuation-insensitive) substring of the CURRENT turn;
                           these facts get ONE repair call asking the model to quote exactly, then are dropped
3. date_not_in_turn        a year / date / clock time / month name that the turn does not contain, while the turn has no
                           timestamp; ONE rewrite call, then dropped
4. not_about_speaker       the text must start with the subject ("User" or the speaker's name) and contain no first-person word
5. duplicate               the same text (normalised) as an earlier fact
6. over_limit              beyond `max_facts` facts

Any LLM failure gives an empty result. The `category` is topical (like Mem0's fact categories); nothing downstream reads it.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

from pydantic import BaseModel, ValidationError

from cmem import prompts
from cmem.llm.base import LLMClient, LLMError
from cmem.types import FACT_CATEGORIES, DroppedFact, ExtractionResult, Fact, Turn

logger = logging.getLogger(__name__)

SCHEMA_INVALID = "schema_invalid"
EVIDENCE_NOT_IN_TURN = "evidence_not_in_turn"
DATE_NOT_IN_TURN = "date_not_in_turn"
NOT_ABOUT_SPEAKER = "not_about_speaker"
DUPLICATE = "duplicate"
QUESTION_NOT_FACT = "question_not_fact"
OVER_LIMIT = "over_limit"

MAX_EVIDENCE_WORDS = 25
USER_SPEAKERS = frozenset({"user", "human"})
ASSISTANT_SPEAKERS = frozenset({"assistant", "system", "ai", "bot", "agent"})  # their turns produce no user facts

# "User wants to know about their internships": a question or a request for information is not a fact about the speaker.
_INFO_REQUEST = re.compile(
    r"^\S+(?:'s)?\s+(?:wants|would like|is asking|is curious|is wondering)\s+"
    r"(?:to\s+)?(?:know|learn|find out|be told|be reminded|about|what|which|whether|if)\b",
    re.IGNORECASE)

_MONTHS = (
    "january|february|march|april|june|july|august|september|october|november|december|"
    "may(?=\\s+\\d)"
)
_DATE_RE = re.compile(
    rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|(?:19|20)\d{{2}}|\d{{1,2}}:\d{{2}}|{_MONTHS})\b", re.IGNORECASE
)
_I_WORD = re.compile(r"\bI\b")  # case-SENSITIVE on purpose: the pronoun is an upper-case I
_ROMAN_AFTER = re.compile(r"\s*(?:/|,|-)\s*(?:II|III|IV|V)\b")  # "I, II and III"
_ROMAN_BEFORE = re.compile(r"\b(?:type|stage|grade|class|phase|factor|hepatitis|schedule|group|level|tier|part|category)\s+$", re.IGNORECASE)


class _FirstPersonI:
    """`\\bI\\b` that is the pronoun: not the roman numeral of "Type I diabetes" / "stage I" / "phase I, II"."""

    @staticmethod
    def search(text: str) -> bool:
        return any(not _ROMAN_BEFORE.search(text[:m.start()]) and not _ROMAN_AFTER.match(text, m.end()) for m in _I_WORD.finditer(text))


_FIRST_PERSON_I = _FirstPersonI()
_FIRST_PERSON_OTHER = re.compile(r"\b(?:me|my|mine|myself|we|our|ours|ourselves)\b", re.IGNORECASE)


class _RawFact(BaseModel):
    text: str
    evidence: str
    category: str = "other"


class ExtractorOutput(BaseModel):
    """The model's answer: the items stay untyped here so ONE bad item does not discard the others (it is dropped as
    schema_invalid in the validation)."""

    facts: list[Any] = []


def invented_dates(fact: str, turn_text: str) -> list[str]:
    """Years / ISO dates / clock times / month names in `fact` that do not occur in the turn text."""
    source = turn_text.lower()
    return [m.group(0) for m in _DATE_RE.finditer(fact) if m.group(0).lower() not in source]


def normalise(text: str) -> str:
    """Lower case, punctuation removed, whitespace squashed: the comparison form for evidence and duplicates."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("’", "'").replace("'", "")).split())


def evidence_in_turn(evidence: str, turn_text: str) -> bool:
    """Case / whitespace / punctuation-insensitive substring test (word boundaries kept: "all" is not in "small")."""
    ev = normalise(evidence)
    return bool(ev) and f" {ev} " in f" {normalise(turn_text)} "


def clip_evidence(evidence: str) -> str:
    words = evidence.split()
    return " ".join(words[:MAX_EVIDENCE_WORDS])


def subject_of(speaker: str) -> str:
    return "User" if speaker.strip().lower() in USER_SPEAKERS else speaker.strip()


def about_speaker(text: str, speaker: str) -> bool:
    """The text starts with the subject ("User" or the speaker's name) and has no first-person word."""
    t = text.strip()
    starts = [subject_of(speaker), "User"] if speaker.strip().lower() not in USER_SPEAKERS else ["User", speaker.strip()]
    ok_start = any(re.match(rf"{re.escape(s)}\b", t, re.IGNORECASE) for s in starts if s)
    return ok_start and not (_FIRST_PERSON_I.search(t) or _FIRST_PERSON_OTHER.search(t))


class FactExtractor:
    def __init__(self, llm: LLMClient, passthrough: bool = False, max_facts: int = 10, context_turns: int = 4) -> None:
        self.llm = llm
        self.passthrough = passthrough
        self.max_facts = max_facts
        self.context_turns = context_turns

    # ------------------------------------------------------------------ public
    def extract(self, turn: Turn, context: Sequence[Turn] = ()) -> ExtractionResult:
        """Never raises: any failure degrades to an empty result. `context` = previous turns of the conversation (any speaker,
        oldest first); only the last `context_turns` are shown to the model."""
        if turn.speaker.strip().lower() in ASSISTANT_SPEAKERS or not turn.text.strip():
            return ExtractionResult()
        if self.passthrough:
            text = f"{turn.speaker}: {turn.text}"
            return ExtractionResult(facts=[self._fact(turn, text, clip_evidence(turn.text), "other")])
        ctx = list(context)[-self.context_turns:] if self.context_turns > 0 else []
        result = ExtractionResult()
        raw = self._call(prompts.extractor_user(turn, ctx), result)
        if raw is None:
            return ExtractionResult(llm_calls=result.llm_calls)
        return self._validate(turn, ctx, raw, result)

    # ------------------------------------------------------------------ LLM
    def _call(self, user: str, result: ExtractionResult) -> Optional[list[Any]]:
        result.llm_calls += 1
        try:
            return self.llm.complete_json(prompts.EXTRACTOR_SYSTEM, user, ExtractorOutput).facts
        except LLMError as exc:
            logger.warning("extractor failed, returning no facts: %s", exc)
            return None

    # ------------------------------------------------------------------ validation
    def _validate(self, turn: Turn, ctx: list[Turn], raw: list[Any], result: ExtractionResult) -> ExtractionResult:
        dropped = result.dropped
        cands = self._schema(raw, dropped)
        cands = self._evidence(turn, ctx, cands, dropped, result)
        if turn.timestamp is None:
            cands = self._dates(turn, ctx, cands, dropped, result)
        cands = self._speaker(turn, cands, dropped)
        cands = self._questions(cands, dropped)
        cands = self._duplicates(cands, dropped)
        for extra in cands[self.max_facts:]:
            dropped.append(DroppedFact(text=extra.text, reason=OVER_LIMIT))
        result.facts = [self._fact(turn, c.text.strip(), clip_evidence(c.evidence.strip()), c.category) for c in cands[: self.max_facts]]
        return result

    @staticmethod
    def _schema(raw: list[Any], dropped: list[DroppedFact]) -> list[_RawFact]:
        out: list[_RawFact] = []
        for item in raw:
            label = item.get("text") if isinstance(item, dict) else item
            try:
                fact = _RawFact.model_validate(item)
            except ValidationError:
                dropped.append(DroppedFact(text=str(label)[:200], reason=SCHEMA_INVALID))
                continue
            if not fact.text.strip() or not fact.evidence.strip():
                dropped.append(DroppedFact(text=fact.text.strip()[:200], reason=SCHEMA_INVALID))
                continue
            out.append(fact)
        return out

    def _evidence(self, turn: Turn, ctx: list[Turn], cands: list[_RawFact], dropped: list[DroppedFact],
                  result: ExtractionResult) -> list[_RawFact]:
        """Facts whose evidence is not in the current turn get ONE repair call; what is still not quoted exactly is dropped."""
        bad = [c for c in cands if not evidence_in_turn(c.evidence, turn.text)]
        if not bad:
            return cands
        logger.info("extractor evidence not in the turn, asking for exact quotes: %s", [c.text for c in bad])
        fixed = self._call(prompts.extractor_quote_retry_user(turn, [c.model_dump() for c in bad], ctx), result)
        repaired = self._schema(fixed or [], [])  # a repaired item that is itself malformed is simply not repaired
        by_text = {normalise(c.text): c for c in repaired if evidence_in_turn(c.evidence, turn.text)}
        out: list[_RawFact] = []
        for c in cands:
            if c not in bad:
                out.append(c)
            elif normalise(c.text) in by_text:
                out.append(by_text[normalise(c.text)])
            else:
                dropped.append(DroppedFact(text=c.text.strip(), reason=EVIDENCE_NOT_IN_TURN))
        return out

    def _dates(self, turn: Turn, ctx: list[Turn], cands: list[_RawFact], dropped: list[DroppedFact],
               result: ExtractionResult) -> list[_RawFact]:
        """Without a timestamp the model must not introduce dates: ask ONCE to rewrite, then drop what still has one."""
        bad = [c for c in cands if invented_dates(c.text, turn.text)]
        if not bad:
            return cands
        logger.info("extractor invented dates without a timestamp, retrying: %s", [c.text for c in bad])
        rewritten = self._schema(self._call(prompts.extractor_retry_user(turn, [c.text for c in bad], ctx), result) or [], [])
        kept = [c for c in cands if c not in bad]
        for c in bad:  # the originals are rejected whatever the rewrite brings
            dropped.append(DroppedFact(text=c.text.strip(), reason=DATE_NOT_IN_TURN))
        for c in rewritten:
            if not evidence_in_turn(c.evidence, turn.text):
                dropped.append(DroppedFact(text=c.text.strip(), reason=EVIDENCE_NOT_IN_TURN))
            elif not invented_dates(c.text, turn.text):
                kept.append(c)  # a rewrite that still invents a date is already covered by its original's drop
        return kept

    @staticmethod
    def _speaker(turn: Turn, cands: list[_RawFact], dropped: list[DroppedFact]) -> list[_RawFact]:
        out = []
        for c in cands:
            if about_speaker(c.text, turn.speaker):
                out.append(c)
            else:
                dropped.append(DroppedFact(text=c.text.strip(), reason=NOT_ABOUT_SPEAKER))
        return out

    @staticmethod
    def _questions(cands: list[_RawFact], dropped: list[DroppedFact]) -> list[_RawFact]:
        """A question or request for information ("User wants to know about their internships") is never stored as a fact."""
        out = []
        for c in cands:
            if _INFO_REQUEST.search(c.text.strip()):
                dropped.append(DroppedFact(text=c.text.strip(), reason=QUESTION_NOT_FACT))
            else:
                out.append(c)
        return out

    @staticmethod
    def _duplicates(cands: list[_RawFact], dropped: list[DroppedFact]) -> list[_RawFact]:
        seen: set[str] = set()
        out = []
        for c in cands:
            key = normalise(c.text)
            if key in seen:
                dropped.append(DroppedFact(text=c.text.strip(), reason=DUPLICATE))
            else:
                seen.add(key)
                out.append(c)
        return out

    @staticmethod
    def _fact(turn: Turn, text: str, evidence: str, category: str) -> Fact:
        cat = category.strip().lower() if isinstance(category, str) else "other"
        return Fact(text=text, evidence=evidence, category=cat if cat in FACT_CATEGORIES else "other",  # type: ignore[arg-type]
                    speaker=turn.speaker, turn_id=turn.turn_id, timestamp=turn.timestamp, subject=subject_of(turn.speaker))


Extractor = FactExtractor  # the old name, kept as an alias
