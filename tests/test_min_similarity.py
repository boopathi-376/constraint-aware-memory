"""store.min_similarity, configs/eval.yaml, the embedder/similarity lines in run.json and report.md, the Mem0 design statement and
the loud warning for the lexical `hashing` embedder."""
import json
from pathlib import Path

import pytest
from fakes import FakeLLM
from test_eval import run_small
from typer.testing import CliRunner

from cmem import cli
from cmem.config import Settings, load_settings
from cmem.retrieval.embeddings import HASHING_WARNING, HashingEmbedder, describe_embeddings
from cmem.research.eval import report
from cmem.storage import MemoryStore
from cmem.pipeline import MemorySystem
from cmem.types import Criticality

ROOT = Path(__file__).resolve().parents[1]
EXTRACT, MANAGE = "fact extractor", "smart memory manager"
TEA, CITY = "User likes green tea", "User lives in Berlin"  # hashing similarity 0.14 (unrelated)


def filled(min_similarity=0.0):
    store = MemoryStore(":memory:", HashingEmbedder(256), min_similarity)
    store.add("u", TEA, Criticality())
    store.add("u", CITY, Criticality())
    return store


# ------------------------------------------------------------------ the store
def test_the_default_keeps_every_hit_even_an_unrelated_one():
    assert Settings().store.min_similarity == 0.0
    hits = filled().search("u", "User likes green tea", 5)
    assert [r.text for r, _ in hits] == [TEA, CITY] and hits[1][1] < 0.3  # the unrelated one comes along


def test_min_similarity_drops_hits_below_it():
    hits = filled(0.3).search("u", "User likes green tea", 5)
    assert [r.text for r, _ in hits] == [TEA]
    assert filled(0.3).search("u", "something about spaceships", 5) == []  # nothing related: nothing returned


def test_an_explicit_larger_floor_wins_and_a_smaller_one_does_not_lower_the_store_floor():
    store = filled(0.3)
    assert store.search("u", "User likes green tea", 5, min_sim=0.999)[0][1] >= 0.999
    assert [r.text for r, _ in store.search("u", "User likes green tea", 5, min_sim=0.0)] == [TEA]


def test_the_setting_reaches_the_store_and_the_managers_retrieval():
    llm = FakeLLM(rules={EXTRACT: {"facts": ["User likes green tea"]}, MANAGE: {"operations": [{"operation": "NONE", "rationale": "r"}]}})
    seen = {}
    for floor in (0.0, 0.3):
        store = MemoryStore(":memory:", HashingEmbedder(256), floor)
        store.add("u", TEA, Criticality())
        store.add("u", CITY, Criticality())
        system = MemorySystem(Settings(store={"min_similarity": floor}), llm, store)
        system.ingest_turn("u", "I like green tea")
        seen[floor] = [c for c in llm.calls if MANAGE in c["system"]][-1]["user"]
    assert "Berlin" in seen[0.0] and "Berlin" not in seen[0.3] and "green tea" in seen[0.3]


def test_the_value_is_validated():
    with pytest.raises(ValueError):
        Settings(store={"min_similarity": 1.5})


# ------------------------------------------------------------------ configs/eval.yaml
def test_eval_yaml_is_the_reported_run_configuration():
    s = load_settings(ROOT / "configs" / "eval.yaml")
    assert (s.embeddings.provider, s.embeddings.model) == ("ollama", "nomic-embed-text")
    assert s.store.min_similarity == 0.3 and s.classifier.type == "llm"
    assert s.judge.provider == "openai_compat" and "groq" in s.judge.base_url and s.judge.api_key_env == "GROQ_API_KEY"
    assert load_settings(ROOT / "configs" / "default.yaml").store.min_similarity == 0.0  # the default config is unchanged


# ------------------------------------------------------------------ run.json and the reports
def test_the_report_lines_print_the_embedder_the_floor_and_the_mem0_design():
    settings = Settings(embeddings={"provider": "ollama", "model": "nomic-embed-text"}, store={"min_similarity": 0.3})
    run = {"embeddings": describe_embeddings(settings.embeddings), "min_similarity": 0.3, "classifier_type": "llm"}
    lines = "\n".join(report.retrieval_lines(run))
    assert "provider `ollama`, model `nomic-embed-text`" in lines and "store.min_similarity `0.3`" in lines
    assert "WARNING" not in lines and "arXiv:2504.19413" in lines and "DEFAULT_UPDATE_MEMORY_PROMPT" in lines
    assert "ADD / UPDATE / DELETE / NONE" in lines and "classifier.type of the config: `llm`" in lines


def test_a_hashing_run_is_flagged_in_run_json_and_the_report(tmp_path):
    run_small(tmp_path, arms=["off"])
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["embeddings"]["provider"] == "hashing" and run["embeddings"]["semantic"] is False and run["min_similarity"] == 0.0
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "embeddings: provider `hashing`" in md and "WARNING: the lexical `hashing` embedder was used" in md
    assert "store.min_similarity `0.0`" in md and "Mem0" in md and "arXiv:2504.19413" in md


def test_an_old_run_json_without_the_new_fields_still_renders():
    lines = "\n".join(report.retrieval_lines({"settings": {"embeddings": {"provider": "hashing", "model": "m"}}}))
    assert "provider `hashing`" in lines and "WARNING" in lines and "unknown" in lines


def test_describe_embeddings():
    assert describe_embeddings(Settings().embeddings) == {"provider": "hashing", "model": "hashing unigram+bigram (lexical)", "dim": 512, "semantic": False}
    d = describe_embeddings(Settings(embeddings={"provider": "ollama", "model": "nomic-embed-text"}).embeddings)
    assert d["provider"] == "ollama" and d["model"] == "nomic-embed-text" and d["semantic"] is True


# ------------------------------------------------------------------ the warning
def test_the_helper_warns_for_hashing_and_not_for_a_semantic_embedder(capsys):
    assert cli._warn_lexical_embeddings(Settings()) is True
    err = capsys.readouterr().err
    assert "WARNING" in err and "hashing" in err and HASHING_WARNING.split(".")[0] in err
    assert cli._warn_lexical_embeddings(Settings(embeddings={"provider": "ollama"})) is False
    assert capsys.readouterr().err == ""


def test_cmem_eval_warns_loudly_with_the_default_config(tmp_path):
    res = CliRunner().invoke(cli.app, ["eval", "--data", str(tmp_path / "nope.jsonl"), "--out", str(tmp_path / "o")])
    assert "WARNING" in res.output and "embeddings.provider is 'hashing'" in res.output and res.exit_code != 0


def test_cmem_eval_does_not_warn_with_eval_yaml(tmp_path):
    res = CliRunner().invoke(cli.app, ["eval", "--data", str(tmp_path / "nope.jsonl"), "--config", str(ROOT / "configs" / "eval.yaml"),
                                       "--out", str(tmp_path / "o")])
    assert "embeddings.provider is 'hashing'" not in res.output


def test_the_eval_classifier_defaults_to_the_ensemble_and_an_explicit_choice_wins(tmp_path, monkeypatch):
    seen = {}

    def fake_run_eval(cfg, *a, **k):
        seen["classifiers"] = cfg.classifiers
        raise RuntimeError("stop")

    import cmem.research.eval.runner as runner
    monkeypatch.setattr(runner, "run_eval", fake_run_eval)
    data = ROOT / "data" / "diagnostic" / "seed.jsonl"
    CliRunner().invoke(cli.app, ["eval", "--data", str(data), "--config", str(ROOT / "configs" / "eval.yaml"), "--out", str(tmp_path / "o"), "--yes"])
    assert seen.get("classifiers") == ["ensemble"]  # the gated arms use keyword OR llm whatever classifier.type says (that one is for chat)
    seen.clear()
    CliRunner().invoke(cli.app, ["eval", "--data", str(data), "--out", str(tmp_path / "o2"), "--yes"])
    assert seen.get("classifiers") == ["ensemble"]
    seen.clear()
    CliRunner().invoke(cli.app, ["eval", "--data", str(data), "--classifier", "llm", "--out", str(tmp_path / "o3"), "--yes"])
    assert seen.get("classifiers") == ["llm"]
