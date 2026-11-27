"""Public facade of the memory pipeline. For now `Memory` is `MemorySystem` (extractor -> manager -> classifier -> gate -> store)."""
from cmem.pipeline import MemorySystem

Memory = MemorySystem

__all__ = ["Memory", "MemorySystem"]
