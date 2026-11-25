"""The judge on Groq (gpt-oss-120b) through configs/groq_judge.yaml: config only, nothing hardcoded in the code."""
from pathlib import Path

import pytest
import yaml

from cmem.config import Settings, load_settings, resolve_judge_config
from cmem.llm import build_judge_llm, build_llm
from cmem.llm.providers import OllamaClient, OpenAICompatClient

ROOT = Path(__file__).resolve().parents[1]
GROQ = ROOT / "configs" / "groq_judge.yaml"
KEY = "GROQ_API_KEY"


def settings(**kw):
    return load_settings(GROQ, overrides=kw or None)


def test_the_config_points_the_judge_at_groq_and_leaves_the_pipeline_alone():
    s = settings()
    j = s.judge
    assert (j.provider, j.model, j.base_url, j.api_key_env) == (
        "openai_compat", "openai/gpt-oss-120b", "https://api.groq.com/openai/v1", KEY)
    assert j.is_separate and not s.generator.is_separate
    assert (s.llm.provider, s.llm.model, s.llm.requests_per_minute) == ("ollama", "qwen2.5:3b", None)  # the pipeline: untouched
    assert "key" not in yaml.safe_load(GROQ.read_text(encoding="utf-8"))["judge"]  # only the env-var NAME is in the file


def test_the_judge_gets_its_own_throttle_token_budget_and_retries():
    cfg = resolve_judge_config(settings())
    assert cfg.temperature == 0.0 and cfg.requests_per_minute == 20 and cfg.max_tokens == 2048
    assert cfg.max_retries == 6 and cfg.retry_backoff_s == 5.0 and cfg.timeout_s == 120.0
    assert cfg.base_url == "https://api.groq.com/openai/v1" and cfg.api_key_env == KEY


def test_the_judge_client_is_a_separate_openai_compatible_client_with_the_key_from_the_environment():
    s = settings(llm={"cache_enabled": False})
    pipeline = build_llm(s.llm)
    judge = build_judge_llm(s, pipeline, {KEY: "gsk-test"})
    assert isinstance(pipeline, OllamaClient) and isinstance(judge, OpenAICompatClient) and judge is not pipeline
    assert (judge.model, judge.base_url, judge._api_key, judge.max_tokens, judge.temperature) == (
        "openai/gpt-oss-120b", "https://api.groq.com/openai/v1", "gsk-test", 2048, 0.0)
    assert judge.requests_per_minute == 20 and pipeline.requests_per_minute is None  # the throttle is the judge's only


def test_a_missing_key_warns_instead_of_failing_the_build(caplog):
    s = settings(llm={"cache_enabled": False})
    with caplog.at_level("WARNING"):
        judge = build_judge_llm(s, build_llm(s.llm), {})
    assert judge._api_key is None and any(KEY in r.message for r in caplog.records)


def test_a_role_on_another_endpoint_does_not_inherit_the_pipelines_throttle():
    gemini_pipeline = Settings(llm={"provider": "openai_compat", "base_url": "https://gemini.example/v1", "requests_per_minute": 5,
                                    "send_seed": False},
                               judge={"provider": "openai_compat", "base_url": "https://api.groq.com/openai/v1", "model": "m"})
    assert resolve_judge_config(gemini_pipeline).requests_per_minute is None  # a different endpoint: no inherited limit
    same_endpoint = Settings(llm={"provider": "openai_compat", "base_url": "https://gemini.example/v1", "requests_per_minute": 5},
                             judge={"model": "stronger"})
    assert resolve_judge_config(same_endpoint).requests_per_minute == 5  # same endpoint: the limit applies to the judge too
    explicit = Settings(llm={"requests_per_minute": 5}, judge={"base_url": "https://x/v1", "provider": "openai_compat",
                                                               "requests_per_minute": 12})
    assert resolve_judge_config(explicit).requests_per_minute == 12
    assert resolve_judge_config(gemini_pipeline).send_seed is False  # fields without a role value are still inherited


def test_request_settings_alone_do_not_create_a_separate_judge():
    s = Settings(judge={"requests_per_minute": 3, "max_tokens": 4096})
    assert not s.judge.is_separate  # no model / endpoint change: the judge stays the pipeline client
    llm = build_llm(s.llm.model_copy(update={"cache_enabled": False}))
    assert build_judge_llm(s, llm) is llm
    assert resolve_judge_config(s).max_tokens == 4096  # (and the values would apply if the judge were separate)


def test_the_judge_model_flag_still_swaps_only_the_model():
    s = settings(judge={"model": "openai/gpt-oss-20b"})
    cfg = resolve_judge_config(s)
    assert cfg.model == "openai/gpt-oss-20b" and cfg.base_url == "https://api.groq.com/openai/v1" and cfg.requests_per_minute == 20


def test_default_yaml_still_matches_the_code_defaults_for_the_new_fields():
    base = load_settings(ROOT / "configs" / "default.yaml")
    assert base.judge.requests_per_minute is None and base.judge.max_tokens is None and not base.judge.is_separate


def test_the_smoke_script_can_test_the_judge_role(monkeypatch, capsys):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("smoke_llm", ROOT / "scripts" / "smoke_llm.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.setattr(sys, "argv", ["smoke_llm.py", "--config", str(GROQ), "--role", "judge"])
    assert smoke.main() == 2  # no key set: a clear message, no request
    err = capsys.readouterr().err
    assert "judge config" in err and KEY in err and "api.groq.com" in err
    monkeypatch.setattr(sys, "argv", ["smoke_llm.py", "--config", str(GROQ), "--role", "bogus"])
    with pytest.raises(SystemExit):
        smoke.main()


def test_an_eval_with_the_groq_config_builds_a_separate_judge_client(tmp_path, monkeypatch):
    """`cmem eval --config configs/groq_judge.yaml`: the pipeline stays the fake, the judge client is the Groq one."""
    from echo_llm import EchoLLM
    from typer.testing import CliRunner

    from cmem import cli

    built = []
    monkeypatch.setattr(cli, "_make_llm", lambda s: EchoLLM())
    real_judge = cli._make_judge_llm

    def judge(s, pipeline):
        j = real_judge(s, pipeline)
        built.append((type(j).__name__, j.model, j.requests_per_minute))
        # (not used for real: the test has no key and no network, so the fake answers the judge calls)
        return EchoLLM()

    monkeypatch.setattr(cli, "_make_judge_llm", judge)
    monkeypatch.setenv(KEY, "gsk-test")
    res = CliRunner().invoke(cli.app, ["eval", "--data", str(ROOT / "data" / "diagnostic" / "seed.jsonl"), "--arms", "off", "--limit", "1",
                                       "--config", str(GROQ), "--out", str(tmp_path / "o")])
    assert res.exit_code == 0, res.output
    assert built and built[0] == ("OpenAICompatClient", "openai/gpt-oss-120b", 20)


def test_whitespace_inside_a_pasted_api_key_is_removed():
    s = settings(llm={"cache_enabled": False})
    for pasted in ("\ngsk-abc123", "gsk-abc123\n", " gsk-abc \n123 \r\n"):
        judge = build_judge_llm(s, build_llm(s.llm), {KEY: pasted})
        assert judge._api_key == "gsk-abc123", repr(pasted)
    assert build_judge_llm(s, build_llm(s.llm), {KEY: " \n "})._api_key is None
