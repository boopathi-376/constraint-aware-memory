"""Optional natural-language-inference checker (evaluation only; off by default: `judge.nli: true`).

Given a premise and a hypothesis an NLI model says whether the premise ENTAILS the hypothesis, CONTRADICTS it, or is
NEUTRAL. The evaluation RECORDS it as one more, independent signal next to the LLM judges: it decides nothing and contests nothing, it
is an information column of results.jsonl (see cmem.research.consensus). It is a different kind of model (a small cross-encoder, trained
on NLI data) with different failure modes than a prompted LLM, which makes the column useful when you audit the judges, for
example on negation ("You are not allergic" must not entail "The user is allergic").

torch / transformers are imported lazily, only when the checker is built: they are not core dependencies (`pip install
-e ".[train]"`). The device is chosen automatically (CUDA if available, else CPU).
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Protocol, Sequence

from cmem.config import JudgeConfig

logger = logging.getLogger(__name__)

ENTAIL, CONTRADICT, NEUTRAL = "entail", "contradict", "neutral"


class NLIChecker(Protocol):
    def relation(self, premise: str, hypothesis: str) -> Optional[str]:
        """"entail" | "contradict" | "neutral", or None when the model is not sure enough (or failed)."""
        ...


def map_labels(id2label: dict[int, str]) -> dict[int, str]:
    """Model label names ('contradiction', 'ENTAILMENT', 'neutral', ...) -> our three relations, by class index."""
    out: dict[int, str] = {}
    for i, name in id2label.items():
        low = str(name).lower()
        if "contra" in low:
            out[int(i)] = CONTRADICT
        elif "entail" in low:
            out[int(i)] = ENTAIL
        elif "neutral" in low:
            out[int(i)] = NEUTRAL
    if set(out.values()) != {ENTAIL, CONTRADICT, NEUTRAL}:
        raise ValueError(f"not an NLI model: its labels {sorted(id2label.values())!r} do not include entailment, contradiction and neutral")
    return out


def relation_from_probs(probs: Sequence[float], labels: dict[int, str], min_prob: float) -> Optional[str]:
    """The most probable relation, or None if even that one has probability below `min_prob`."""
    best = max(range(len(probs)), key=lambda i: probs[i])
    return labels[best] if probs[best] >= min_prob and best in labels else None


class TransformerNLI:
    """A Hugging Face sequence-classification NLI model (default: cross-encoder/nli-deberta-v3-small)."""

    def __init__(self, model_name: str, min_prob: float = 0.6, device: Optional[str] = None) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError('judge.nli needs torch and transformers: pip install -e ".[train]"') from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.labels = map_labels(dict(self.model.config.id2label))
        self.min_prob = min_prob
        self.model_name = model_name

    def relation(self, premise: str, hypothesis: str) -> Optional[str]:
        try:
            torch = self._torch
            enc = self.tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=256).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits[0], dim=-1).tolist()
            return relation_from_probs(probs, self.labels, self.min_prob)
        except Exception as exc:  # noqa: BLE001 - a failed check is just a missing signal
            logger.warning("NLI check failed: %s", exc)
            return None


def build_nli(cfg: JudgeConfig, **kw: Any) -> Optional[NLIChecker]:
    """The configured NLI checker, or None when `judge.nli` is off (the default)."""
    if not cfg.nli:
        return None
    return TransformerNLI(cfg.nli_model, cfg.nli_min_prob, **kw)
