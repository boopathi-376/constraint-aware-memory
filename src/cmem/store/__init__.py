"""Deprecated import path: use cmem.storage."""
import warnings

warnings.warn("cmem.store is deprecated, import cmem.storage instead", DeprecationWarning, stacklevel=2)

from cmem.storage import MemoryStore, MemoryNotFoundError  # noqa: E402,F401

__all__ = ["MemoryStore", "MemoryNotFoundError"]
