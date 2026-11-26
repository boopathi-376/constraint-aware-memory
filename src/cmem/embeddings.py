"""Embedders: all return float32, L2-normalised arrays of shape (n, dim)."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Any, Optional, Protocol, runtime_checkable

import httpx
import numpy as np

from cmem.config import EmbeddingsConfig

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@runtime_checkable
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


@lru_cache(maxsize=65536)
def _feature_hash(feature: str) -> int:
    # hashlib (not hash()) so results are identical across processes and platforms.
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big")


def hashing_features(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


class HashingEmbedder:
    """Dependency-free bag of lowercase unigrams + bigrams via signed feature hashing."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in hashing_features(text):
                h = _feature_hash(feat)
                sign = 1.0 if (h >> 63) & 1 else -1.0
                out[row, h % self._dim] += sign
        return _normalise(out)


class SentenceTransformerEmbedder:
    def __init__(self, model: str, device: Optional[str] = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError(
                "sentence-transformers is not installed; run: pip install -e '.[embed]'"
            ) from exc
        self._model = SentenceTransformer(model, device=device)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return _normalise(vecs)


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        dim: Optional[int] = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._dim = dim
        self._http = httpx.Client(timeout=timeout_s)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed(["dimension probe"]).shape[1])
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = self._http.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": texts})
        if resp.status_code == 404:
            raise RuntimeError(f"Ollama model '{self.model}' not found; run: ollama pull {self.model}")
        resp.raise_for_status()
        data: Any = resp.json()
        mat = np.asarray(data["embeddings"], dtype=np.float32)
        if self._dim is None:
            self._dim = int(mat.shape[1])
        return _normalise(mat)


HASHING_WARNING = (
    "embeddings.provider is 'hashing': a lexical bag-of-words embedder with no semantics. Retrieval then returns unrelated "
    "memories (similarity 0.06 was seen) and misses paraphrases, which distorts the manager's decisions in EVERY arm (it can "
    "inflate baseline failures) and makes the conflict guard and the duplicate check nearly blind. Use configs/eval.yaml "
    "(ollama nomic-embed-text) or provider sentence_transformer for reported runs."
)


def describe_embeddings(cfg: EmbeddingsConfig) -> dict[str, object]:
    """What run.json and the reports print about the embedder: provider, model and (hashing only) dimension."""
    if cfg.provider == "hashing":
        return {"provider": "hashing", "model": "hashing unigram+bigram (lexical)", "dim": cfg.dim, "semantic": False}
    return {"provider": cfg.provider, "model": cfg.model, "dim": None, "semantic": True}


def build_embedder(cfg: EmbeddingsConfig) -> Embedder:
    if cfg.provider == "hashing":
        return HashingEmbedder(cfg.dim)
    if cfg.provider == "sentence_transformer":
        return SentenceTransformerEmbedder(cfg.model, device=cfg.device)
    if cfg.provider == "ollama":
        return OllamaEmbedder(cfg.model, base_url=cfg.base_url)
    raise ValueError(f"unknown embeddings provider: {cfg.provider}")
