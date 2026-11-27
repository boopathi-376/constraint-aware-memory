"""Deprecated import path: use cmem.criticality."""
import warnings

warnings.warn("cmem.classifier is deprecated, import cmem.criticality instead", DeprecationWarning, stacklevel=2)

from cmem.criticality import SEVERITY_ORDER, BaseClassifier, CriticalityClassifier, KeywordClassifier, LLMClassifier, NullClassifier, build_classifier, failed_criticality, fallback_criticality  # noqa: E402,F401

__all__ = ["SEVERITY_ORDER", "BaseClassifier", "CriticalityClassifier", "KeywordClassifier", "LLMClassifier", "NullClassifier", "build_classifier", "failed_criticality", "fallback_criticality"]
