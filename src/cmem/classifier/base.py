"""Criticality classifier interface (see docs/taxonomy.md for label definitions)."""
from __future__ import annotations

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
    """Safe degradation: 'normal' with zero confidence (the gate never protects on confidence 0)."""
    return Criticality(label=CriticalityLabel.NORMAL, confidence=0.0)


@runtime_checkable
class CriticalityClassifier(Protocol):
    def classify(self, text: str) -> Criticality: ...

    def classify_batch(self, texts: Sequence[str]) -> list[Criticality]: ...


class BaseClassifier(ABC):
    """Implements classify_batch in terms of classify; subclasses may override for speed."""

    @abstractmethod
    def classify(self, text: str) -> Criticality: ...

    def classify_batch(self, texts: Sequence[str]) -> list[Criticality]:
        return [self.classify(t) for t in texts]


class NullClassifier(BaseClassifier):
    """Labels nothing (normal, confidence 0.0): used by the unprotected baseline system."""

    def classify(self, text: str) -> Criticality:
        return fallback_criticality()
