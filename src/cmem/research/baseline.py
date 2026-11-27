"""Baseline pipeline: the Mem0-style system with NO classifier and NO gate.

This is the "before" system the Criticality Gate is compared against: the same extractor, manager and
store as `MemorySystem`, but every operation the manager proposes is applied directly (DELETE = soft
delete) and recorded in the audit table.
"""
from __future__ import annotations

from typing import Optional

from cmem.criticality import NullClassifier
from cmem.config import Settings
from cmem.retrieval.embeddings import build_embedder
from cmem.safety.gate import CriticalityGate
from cmem.llm.base import LLMClient
from cmem.llm.providers import build_llm
from cmem.storage import MemoryStore
from cmem.pipeline import MemorySystem


class BaselineSystem(MemorySystem):
    def __init__(self, settings: Settings, llm: LLMClient, store: MemoryStore) -> None:
        gate = CriticalityGate(settings.gate.model_copy(update={"enabled": False, "ingress_guard": False}))
        super().__init__(settings, llm, store, classifier=NullClassifier(), gate=gate)

    @classmethod
    def from_settings(cls, settings: Settings, db_path: Optional[str] = None) -> "BaselineSystem":  # type: ignore[override]
        store = MemoryStore(db_path or settings.store.path, build_embedder(settings.embeddings), settings.store.min_similarity)
        return cls(settings, build_llm(settings.llm), store)
