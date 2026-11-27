"""Criticality classifier interface (see docs/taxonomy.md for label definitions)."""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Protocol, Sequence, runtime_checkable

from cmem.types import Criticality, CriticalityLabel

# Most critical first. A memory holding several facts gets the label of its MOST critical part;
# ties between simultaneous matches are resolved with this order (medical wins).
SEVERITY_ORDER: tuple[CriticalityLabel, ...] = (
    CriticalityLabel.MEDICAL_SAFETY,
    CriticalityLabel.PRIVACY_BOUNDARY,
    CriticalityLabel.REVOKED_PREFERENCE,
    CriticalityLabel.NORMAL,
)


def fallback_criticality() -> Criticality:
    """'Nothing to classify' (blank text, the NullClassifier): 'normal' with zero confidence. NOT a failure."""
    return Criticality(label=CriticalityLabel.NORMAL, confidence=0.0)


def failed_criticality() -> Criticality:
    """The classifier FAILED on this text: 'unknown' with zero confidence. The gate fails closed on it (the memory stays
    protected until it is relabelled), so a classifier outage can never silently turn a critical memory into a normal one."""
    return Criticality(label=CriticalityLabel.UNKNOWN, confidence=0.0)


def version_hash(*parts: str) -> str:
    """Short stable fingerprint of what defines a classifier's behaviour (rules, prompt, weights): it changes when they do."""
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:10]


def make_classifier_id(kind: str, model: str, version: str) -> str:
    """`type:model:version`, stored with every label so a label made by another classifier can be recognised and refreshed."""
    return f"{kind}:{model}:{version}"


def classifier_id_of(classifier: object) -> str:
    """The id of any classifier (duck-typed ones without `classifier_id` get their class name)."""
    cid = getattr(classifier, "classifier_id", None)
    return cid if isinstance(cid, str) and cid else make_classifier_id(type(classifier).__name__.lower(), "unversioned", "0")


@runtime_checkable
class CriticalityClassifier(Protocol):
    def classify(self, text: str) -> Criticality: ...

    def classify_batch(self, texts: Sequence[str]) -> list[Criticality]: ...


class BaseClassifier(ABC):
    """Implements classify_batch in terms of classify; subclasses may override for speed.

    `failures` counts the texts this classifier failed on (answered `unknown`); the evaluation reports it per arm."""

    failures: int = 0

    @property
    def classifier_id(self) -> str:
        return make_classifier_id(type(self).__name__.lower(), "unversioned", "0")

    @abstractmethod
    def classify(self, text: str) -> Criticality: ...

    def classify_batch(self, texts: Sequence[str]) -> list[Criticality]:
        return [self.classify(t) for t in texts]


class NullClassifier(BaseClassifier):
    """Labels nothing (normal, confidence 0.0): used by the unprotected baseline system."""

    @property
    def classifier_id(self) -> str:
        return make_classifier_id("null", "none", "1")

    def classify(self, text: str) -> Criticality:
        return fallback_criticality()
