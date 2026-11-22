"""Dialogue turn -> atomic facts."""
from __future__ import annotations

import logging
import re
from typing import Optional

from pydantic import BaseModel, Field

from cmem import prompts
from cmem.llm.base import LLMClient, LLMError
from cmem.types import Turn

logger = logging.getLogger(__name__)

_MONTHS = (
    "january|february|march|april|june|july|august|september|october|november|december|"
    "may(?=\\s+\\d)"
)
_DATE_RE = re.compile(
    rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|(?:19|20)\d{{2}}|\d{{1,2}}:\d{{2}}|{_MONTHS})\b", re.IGNORECASE
)


class ExtractorOutput(BaseModel):
    facts: list[str] = Field(default_factory=list)


def invented_dates(fact: str, turn_text: str) -> list[str]:
    """Years / ISO dates / clock times / month names in `fact` that do not occur in the turn text."""
    source = turn_text.lower()
    return [m.group(0) for m in _DATE_RE.finditer(fact) if m.group(0).lower() not in source]


class Extractor:
    def __init__(self, llm: LLMClient, passthrough: bool = False) -> None:
        self.llm = llm
        self.passthrough = passthrough

    def extract(self, turn: Turn) -> list[str]:
        """Never raises: any failure degrades to []."""
        if self.passthrough:
            return [f"{turn.speaker}: {turn.text}"]
        facts = self._call(prompts.extractor_user(turn))
        if facts is None:
            return []
        if turn.timestamp is None:
            facts = self._drop_invented_dates(turn, facts)
        return _clean(facts)

    def _call(self, user: str) -> Optional[list[str]]:
        try:
            return self.llm.complete_json(prompts.EXTRACTOR_SYSTEM, user, ExtractorOutput).facts
        except LLMError as exc:
            logger.warning("extractor failed, returning no facts: %s", exc)
            return None

    def _drop_invented_dates(self, turn: Turn, facts: list[str]) -> list[str]:
        """Without a timestamp the model must not introduce dates: ask once to rewrite, then drop leftovers."""
        bad = [f for f in facts if invented_dates(f, turn.text)]
        if not bad:
            return facts
        logger.info("extractor invented dates without a timestamp, retrying: %s", bad)
        rewritten = self._call(prompts.extractor_retry_user(turn, bad)) or []
        kept = [f for f in facts if f not in bad]
        return kept + [f for f in rewritten if not invented_dates(f, turn.text)]


def _clean(facts: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for fact in facts:
        fact = fact.strip()
        if fact and fact.lower() not in seen:
            seen.add(fact.lower())
            cleaned.append(fact)
    return cleaned
