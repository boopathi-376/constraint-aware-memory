"""Deprecated import path: use cmem.answering, cmem.extraction, cmem.management."""
import warnings

warnings.warn("cmem.agents is deprecated, import cmem.answering, cmem.extraction, cmem.management instead", DeprecationWarning, stacklevel=2)

from cmem.answering import Answerer  # noqa: E402,F401
from cmem.extraction import Extractor, FactExtractor  # noqa: E402,F401
from cmem.management import MemoryManager, apply_op_policy  # noqa: E402,F401

__all__ = ["Answerer", "Extractor", "FactExtractor", "MemoryManager", "apply_op_policy"]
