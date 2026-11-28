"""EnsembleClassifier: keyword OR llm. A text is protected if EITHER voter labels it protected, so the safety path no longer depends on
one model: the keyword rules (docs/taxonomy.md only) catch the wordings a weak LLM misses, the LLM catches the wordings the rules lack.

Rules, in order:
  * the label is the MOST severe protected label of the voters that fired (medical > privacy > revoked); the confidence is the MAXIMUM of
    their confidences;
  * neither voter protects: `normal`, unless the LLM FAILED (it said `unknown`): then the text stays `unknown` (fail closed), because the
    keyword rules cannot clear a text the LLM could not read;
  * which voter fired (`keyword`, `llm`, `both`, `none`) is logged for every label, kept in `last_voter` and counted in `voters`.
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

from cmem.criticality.base import SEVERITY_ORDER, BaseClassifier, classifier_id_of, fallback_criticality, make_classifier_id, version_hash
from cmem.types import Criticality, CriticalityLabel

logger = logging.getLogger(__name__)

PROTECTED = frozenset(SEVERITY_ORDER[:-1])  # medical_safety, privacy_boundary, revoked_preference


def is_protected_label(label: CriticalityLabel) -> bool:
    return label in PROTECTED


class EnsembleClassifier(BaseClassifier):
    def __init__(self, keyword: BaseClassifier, llm: BaseClassifier) -> None:
        self.keyword = keyword
        self.llm = llm
        self.voters: Counter[str] = Counter()  # how often each voter decided: keyword | llm | both | none
        self.last_voter: Optional[str] = None
        self._votes: dict[str, dict[str, Criticality]] = {}  # text -> {"keyword": ..., "llm": ...}; a text the LLM failed on is not kept

    @property
    def classifier_id(self) -> str:
        llm_id = classifier_id_of(self.llm)
        model = llm_id.split(":")[1] if ":" in llm_id else "unversioned"
        return make_classifier_id("ensemble", model, version_hash(classifier_id_of(self.keyword), llm_id))

    @property
    def failures(self) -> int:  # type: ignore[override]
        """The LLM voter's failures (the keyword rules cannot fail)."""
        return int(getattr(self.llm, "failures", 0))

    def votes(self, text: str) -> dict[str, Criticality]:
        """What each voter says about `text` (one LLM call per distinct text: later calls, e.g. the raw-turn ingress check after the
        classification of the same turn, read the memo). A text the LLM failed on is not memoised, so a later call tries again."""
        if text in self._votes:
            return self._votes[text]
        votes = {"keyword": self.keyword.classify(text), "llm": self.llm.classify(text)}
        if votes["llm"].label != CriticalityLabel.UNKNOWN:
            if len(self._votes) >= 2048:
                self._votes.clear()
            self._votes[text] = votes
        return votes

    def classify_with_voter(self, text: str) -> tuple[Criticality, str]:
        if not text or not text.strip():
            return fallback_criticality(), "none"
        v = self.votes(text)
        k, l = v["keyword"], v["llm"]
        fired = [c for c in (k, l) if is_protected_label(c.label)]
        if not fired:
            if l.label == CriticalityLabel.UNKNOWN:  # the LLM failed: fail closed, the rules cannot clear it
                return l, "none"
            return Criticality(label=CriticalityLabel.NORMAL, confidence=max(k.confidence, l.confidence)), "none"
        label = next(lab for lab in SEVERITY_ORDER if any(c.label == lab for c in fired))
        voter = "both" if len(fired) == 2 else ("keyword" if is_protected_label(k.label) else "llm")
        return Criticality(label=label, confidence=max(c.confidence for c in fired)), voter

    def classify(self, text: str) -> Criticality:
        crit, voter = self.classify_with_voter(text)
        self.voters[voter] += 1
        self.last_voter = voter
        logger.info("ensemble label %s:%.2f voter=%s text=%r", crit.label.value, crit.confidence, voter, text[:80])
        return crit
