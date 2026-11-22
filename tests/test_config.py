from pathlib import Path

import pytest
from pydantic import ValidationError

from cmem.config import Settings, load_settings

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_defaults_without_yaml():
    s = load_settings(environ={})
    assert s.llm.provider == "ollama"
    assert s.llm.model == "qwen2.5:3b"
    assert s.embeddings.provider == "hashing" and s.embeddings.dim == 512
    assert s.gate.min_confidence == 0.5


def test_default_yaml_matches_code_defaults():
    assert load_settings(DEFAULT_YAML, environ={}) == Settings()


def test_default_yaml_values():
    s = load_settings(DEFAULT_YAML, environ={})
    assert s.store.path == "data/cmem.sqlite"
    assert s.pipeline.manager_top_k == 5 and s.pipeline.answer_top_k == 30
    assert s.classifier.type == "keyword"
    assert s.gate.enabled is True
    assert s.gate.protected_labels == ["medical_safety", "privacy_boundary", "revoked_preference"]
    assert s.gate.guarded_ops == ["DELETE", "UPDATE"]
    assert s.gate.on_blocked_update == "block"


def test_precedence_yaml_env_overrides(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("llm:\n  model: from-yaml\n  seed: 1\n  max_tokens: 100\n", encoding="utf-8")
    env = {"CMEM__LLM__MODEL": "from-env", "CMEM__LLM__SEED": "2"}

    s = load_settings(cfg, environ={})
    assert (s.llm.model, s.llm.seed, s.llm.max_tokens) == ("from-yaml", 1, 100)

    s = load_settings(cfg, environ=env)
    assert (s.llm.model, s.llm.seed, s.llm.max_tokens) == ("from-env", 2, 100)

    s = load_settings(cfg, overrides={"llm": {"model": "from-override"}}, environ=env)
    assert (s.llm.model, s.llm.seed) == ("from-override", 2)


def test_env_values_parsed_as_yaml_scalars():
    env = {
        "CMEM__GATE__ENABLED": "false",
        "CMEM__PIPELINE__MANAGER_TOP_K": "7",
        "CMEM__GATE__MIN_CONFIDENCE": "0.75",
        "CMEM__API__AUTH_TOKEN": "null",
        "CMEM__GATE__PROTECTED_LABELS": "[medical_safety, privacy_boundary]",
        "CMEM__GATE__ON_BLOCKED_UPDATE": "preserve_append",
    }
    s = load_settings(environ=env)
    assert s.gate.enabled is False
    assert s.pipeline.manager_top_k == 7
    assert s.gate.min_confidence == 0.75
    assert s.api.auth_token is None
    assert s.gate.protected_labels == ["medical_safety", "privacy_boundary"]
    assert s.gate.on_blocked_update == "preserve_append"


def test_unrelated_env_ignored():
    s = load_settings(environ={"PATH": "x", "CMEMX": "y", "OTHER__LLM__MODEL": "z"})
    assert s.llm.model == "qwen2.5:3b"


def test_reads_os_environ_by_default(monkeypatch):
    monkeypatch.setenv("CMEM__LLM__MODEL", "env-model")
    assert load_settings().llm.model == "env-model"


def test_invalid_values_rejected():
    with pytest.raises(ValidationError):
        load_settings(environ={"CMEM__GATE__ON_BLOCKED_UPDATE": "nope"})
    with pytest.raises(ValidationError):
        load_settings(environ={"CMEM__GATE__BOGUS": "1"})
