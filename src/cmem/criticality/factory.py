"""build_classifier(cfg, llm): pick the classifier named in the config."""
from __future__ import annotations

from typing import Optional

from cmem.criticality.base import CriticalityClassifier
from cmem.criticality.ensemble import EnsembleClassifier
from cmem.criticality.keyword import KeywordClassifier
from cmem.criticality.llm_classifier import LLMClassifier
from cmem.config import ClassifierConfig
from cmem.llm.base import LLMClient


def build_classifier(cfg: ClassifierConfig, llm: Optional[LLMClient] = None) -> CriticalityClassifier:
    if cfg.type == "keyword":
        return KeywordClassifier()
    if cfg.type == "llm":
        if llm is None:
            raise ValueError("classifier.type='llm' requires an LLM client")
        return LLMClassifier(llm)
    if cfg.type == "ensemble":  # keyword OR llm: protected if either voter says so
        if llm is None:
            raise ValueError("classifier.type='ensemble' requires an LLM client")
        return EnsembleClassifier(KeywordClassifier(), LLMClassifier(llm))
    if cfg.type == "transformer":
        from cmem.criticality.transformer import TransformerClassifier  # lazy: heavy optional deps

        return TransformerClassifier(cfg.model_path, device=cfg.device)
    raise ValueError(f"unknown classifier type: {cfg.type}")
