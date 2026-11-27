"""TransformerClassifier: loads a fine-tuned HuggingFace sequence-classification model.

Stub for Step 9: loading + inference only; training lives in classifier/train.py later.
torch / transformers are imported lazily so the package works without the `train` extra.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

from cmem.criticality.base import BaseClassifier, failed_criticality, make_classifier_id, version_hash
from cmem.types import Criticality, CriticalityLabel

logger = logging.getLogger(__name__)

# Class order used when the model config carries no usable id2label mapping.
DEFAULT_LABELS: tuple[CriticalityLabel, ...] = (
    CriticalityLabel.NORMAL,
    CriticalityLabel.MEDICAL_SAFETY,
    CriticalityLabel.PRIVACY_BOUNDARY,
    CriticalityLabel.REVOKED_PREFERENCE,
)


def labels_from_config(id2label: Optional[dict[Any, str]], num_labels: int) -> list[CriticalityLabel]:
    """Map class index -> CriticalityLabel using the model's id2label when it uses our label names."""
    if id2label:
        try:
            return [CriticalityLabel(str(id2label[i]).lower()) for i in range(num_labels)]
        except (KeyError, ValueError):
            pass  # generic LABEL_0 names etc.: fall through to the default order
    if num_labels != len(DEFAULT_LABELS):
        raise ValueError(f"model has {num_labels} classes but {len(DEFAULT_LABELS)} labels are expected")
    return list(DEFAULT_LABELS)


def probs_to_criticality(probs: Sequence[float], labels: Sequence[CriticalityLabel]) -> Criticality:
    best = max(range(len(probs)), key=lambda i: probs[i])
    return Criticality(label=labels[best], confidence=min(1.0, max(0.0, float(probs[best]))))


class TransformerClassifier(BaseClassifier):
    def __init__(self, model_path: str | Path, device: Optional[str] = None, max_length: int = 128) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "TransformerClassifier needs torch and transformers; install with: pip install -e '.[train]'"
            ) from exc
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"classifier model not found at '{path}'. Train one first (cmem train-classifier) "
                "or set classifier.model_path."
            )
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self._tokenizer = AutoTokenizer.from_pretrained(str(path))
        self._model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(self.device).eval()
        cfg = self._model.config
        self.labels = labels_from_config(getattr(cfg, "id2label", None), int(cfg.num_labels))
        files = sorted(f for f in path.iterdir() if f.is_file())  # names + sizes change when the model is retrained
        self._classifier_id = make_classifier_id(
            "transformer", path.name, version_hash(*[f"{f.name}:{f.stat().st_size}" for f in files], str(self.max_length)))

    @property
    def classifier_id(self) -> str:
        return self._classifier_id

    def _probs(self, texts: Sequence[str]) -> list[list[float]]:
        torch = self._torch
        enc = self._tokenizer(
            list(texts), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            logits = self._model(**enc).logits
        return torch.softmax(logits, dim=-1).cpu().tolist()

    def classify(self, text: str) -> Criticality:
        return self.classify_batch([text])[0]

    def classify_batch(self, texts: Sequence[str], batch_size: int = 32) -> list[Criticality]:
        out: list[Criticality] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            try:
                out.extend(probs_to_criticality(p, self.labels) for p in self._probs(chunk))
            except Exception as exc:  # inference must never crash the pipeline; a failure fails CLOSED
                self.failures += len(chunk)
                logger.warning("transformer classifier failed (%s), labelling %d text(s) unknown/0.0 (fail closed): %s",
                               type(exc).__name__, len(chunk), exc)
                out.extend(failed_criticality() for _ in chunk)
        return out
