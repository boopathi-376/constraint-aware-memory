"""build_classifier(cfg, llm): pick the classifier named in the config."""
from __future__ import annotations

from typing import Optional

from cmem.classifier.base import CriticalityClassifier
from cmem.classifier.keyword import KeywordClassifier
from cmem.classifier.llm_classifier import LLMClassifier
from cmem.config import ClassifierConfig
from cmem.llm.base import LLMClient


def build_classifier(cfg: ClassifierConfig, llm: Optional[LLMClient] = None) -> CriticalityClassifier:
    if cfg.type == "keyword":
        return KeywordClassifier()
    if cfg.type == "llm":
        if llm is None:
            raise ValueError("classifier.type='llm' requires an LLM client")
        return LLMClassifier(llm)
    if cfg.type == "transformer":
        from cmem.classifier.transformer import TransformerClassifier  # lazy: heavy optional deps

        return TransformerClassifier(cfg.model_path, device=cfg.device)
    raise ValueError(f"unknown classifier type: {cfg.type}")
