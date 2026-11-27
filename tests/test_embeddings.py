import os
import subprocess
import sys

import httpx
import numpy as np

from cmem.config import EmbeddingsConfig
from cmem.retrieval.embeddings import Embedder, HashingEmbedder, OllamaEmbedder, build_embedder


def test_hashing_shape_dtype_norm():
    e = HashingEmbedder(512)
    v = e.embed(["I am allergic to penicillin", "likes tea", ""])
    assert v.shape == (3, 512) and v.dtype == np.float32 and e.dim == 512
    assert np.allclose(np.linalg.norm(v[:2], axis=1), 1.0, atol=1e-5)
    assert not v[2].any()  # empty text -> zero vector, no NaN
    assert e.embed([]).shape == (0, 512)


def test_hashing_similarity_and_case_insensitivity():
    e = HashingEmbedder(512)
    a, b, c = e.embed(["Allergic to PENICILLIN", "allergic to penicillin", "favorite colour is blue"])
    assert float(a @ b) > 0.999
    assert float(a @ c) < 0.3


def test_hashing_deterministic_across_processes():
    code = (
        "from cmem.retrieval.embeddings import HashingEmbedder;"
        "print(repr(HashingEmbedder(64).embed(['hello world foo'])[0][:8].tolist()))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outs) == 1


def test_protocol_and_build():
    e = build_embedder(EmbeddingsConfig())
    assert isinstance(e, HashingEmbedder) and isinstance(e, Embedder) and e.dim == 512


def test_ollama_embedder_mock():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/api/embed"
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0, 0.0]] * 2})

    e = OllamaEmbedder("nomic-embed-text")
    e._http = httpx.Client(transport=httpx.MockTransport(handler))
    v = e.embed(["a", "b"])
    assert v.shape == (2, 3) and np.allclose(v[0], [0.6, 0.8, 0.0])
    assert e.dim == 3
