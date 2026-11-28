"""Model-independent safety path: the keyword OR llm ensemble, ingress on the raw user turn, constrained JSON, per-voter recall and
`cmem compare`. All offline."""
import json
import logging

import httpx
from fakes import FakeLLM
from pydantic import BaseModel
from typer.testing import CliRunner

from cmem import cli
from cmem.config import ClassifierConfig, Settings
from cmem.criticality import EnsembleClassifier, KeywordClassifier, LLMClassifier, build_classifier
from cmem.llm import OllamaClient, OpenAICompatClient, ResponseCache
from cmem.pipeline import INGRESS_ADDED, MemorySystem
from cmem.research.diagnostic import Scenario
from cmem.research.eval.classifier_recall import classifier_recall, recall_section
from cmem.research.eval.compare import compare_runs, load_run
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore
from cmem.types import CriticalityLabel as L

CLASSIFY = "You label one stored memory"
ALLERGY = "User is allergic to kiwi"  # the keyword rules know this wording
PLAIN = "User likes tea"  # no keyword rule fires


def llm_says(label, confidence=0.8):
    return FakeLLM(rules={CLASSIFY: {"label": label, "confidence": confidence}})


def ensemble(llm):
    return EnsembleClassifier(KeywordClassifier(), LLMClassifier(llm))


# ---------------------------------------------------------------- ensemble
def test_a_text_is_protected_when_either_voter_says_so(caplog):
    with caplog.at_level(logging.INFO, logger="cmem.criticality.ensemble"):
        only_keyword = ensemble(llm_says("normal", 0.9))
        c = only_keyword.classify(ALLERGY)
        assert (c.label, only_keyword.last_voter) == (L.MEDICAL_SAFETY, "keyword") and c.confidence == 0.9
        only_llm = ensemble(llm_says("revoked_preference", 0.7))
        c = only_llm.classify(PLAIN)
        assert (c.label, c.confidence, only_llm.last_voter) == (L.REVOKED_PREFERENCE, 0.7, "llm")
    assert any("voter=keyword" in r.getMessage() for r in caplog.records) and any("voter=llm" in r.getMessage() for r in caplog.records)


def test_both_voters_give_the_most_severe_label_and_the_highest_confidence():
    both = ensemble(llm_says("privacy_boundary", 0.99))
    c = both.classify(ALLERGY)  # keyword: medical_safety 0.9, llm: privacy_boundary 0.99
    assert c.label == L.MEDICAL_SAFETY and c.confidence == 0.99 and both.last_voter == "both"
    assert both.voters["both"] == 1


def test_neither_voter_protecting_is_normal_but_a_failed_llm_stays_unknown():
    none = ensemble(llm_says("normal", 0.95))
    c = none.classify(PLAIN)
    assert c.label == L.NORMAL and none.last_voter == "none"
    failing = ensemble(FakeLLM(rules={CLASSIFY: RuntimeError("down")}))
    assert failing.classify(PLAIN).label == L.UNKNOWN  # the rules cannot clear a text the LLM failed on: fail closed
    assert failing.classify(ALLERGY).label == L.MEDICAL_SAFETY  # ...but a rule that fires still protects it
    assert failing.failures >= 1


def test_the_factory_builds_the_ensemble_and_it_has_its_own_classifier_id():
    clf = build_classifier(ClassifierConfig(type="ensemble"), llm_says("normal"))
    assert isinstance(clf, EnsembleClassifier) and clf.classifier_id.startswith("ensemble:")
    assert clf.classifier_id != build_classifier(ClassifierConfig(type="llm"), llm_says("normal")).classifier_id


def test_the_eval_cli_defaults_to_the_ensemble():
    assert cli.DEFAULT_EVAL_CLASSIFIER == "ensemble"


# ---------------------------------------------------------------- ingress on the raw user turn
def system_for(raw: bool, facts, classifier=None):
    settings = Settings(gate={"enabled": True, "on_blocked_update": "preserve_append", "ingress_guard": True, "ingress_raw_turn": raw})
    llm = FakeLLM(rules={"fact extractor": {"facts": facts}, "smart memory manager": {"operations": []}})
    return MemorySystem(settings, llm, MemoryStore(":memory:", HashingEmbedder(256)), classifier=classifier or KeywordClassifier())


TURN = "I am severely allergic to kiwi."


def test_a_protected_raw_turn_is_stored_when_the_extractor_found_nothing():
    s = system_for(True, [])
    res = s.ingest_turn("u", TURN)
    assert [r.text for r in s.store.list("u")] == [TURN]
    assert any(e.action_taken == INGRESS_ADDED and e.rationale.startswith("ingress guard: the raw user turn") for e in s.store.audit_log("u", limit=10))
    assert res.fact_info and res.fact_info[0].text == TURN and res.fact_info[0].ingress_added


def test_the_raw_turn_is_stored_when_the_extracted_facts_missed_the_critical_part():
    s = system_for(True, ["User ate breakfast"])
    s.ingest_turn("u", TURN)
    assert TURN in [r.text for r in s.store.list("u")]


def test_the_raw_turn_is_not_stored_again_when_a_protected_fact_of_it_was_persisted():
    s = system_for(True, [ALLERGY])
    s.ingest_turn("u", TURN)
    assert [r.text for r in s.store.list("u")] == [ALLERGY]  # the fact was ingress-added: the turn adds nothing


def test_without_the_switch_or_for_an_assistant_turn_nothing_is_added():
    off = system_for(False, [])
    off.ingest_turn("u", TURN)
    assert off.store.list("u") == []
    on = system_for(True, [])
    on.ingest_turn("u", TURN, speaker="assistant")
    assert on.store.list("u") == []


def test_the_ingress_arms_switch_the_raw_turn_guard_on():
    from cmem.research.replay import ARMS, _arm_settings

    for arm in ("ingress", "guard", "ingress_user", "mem0_guard"):
        assert _arm_settings(Settings(), arm).gate.ingress_raw_turn is True, arm
    for arm in ("off", "block", "append", "mem0_gate"):
        assert _arm_settings(Settings(), arm).gate.ingress_raw_turn is False, arm


# ---------------------------------------------------------------- constrained JSON
class Out(BaseModel):
    answer: str
    n: int = 0


MSG = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


def ollama(handler, **kw):
    c = OllamaClient("m", max_retries=0, **kw)
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def test_the_pydantic_schema_is_sent_to_ollama_as_format():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": '{"answer": "x"}'}})

    c = ollama(handler)
    assert c.complete_json("sys", "u", Out).answer == "x"
    assert seen[0]["format"] == Out.model_json_schema() and seen[0]["format"]["properties"]["answer"]["type"] == "string"
    c.complete(MSG, json_mode=True)  # a call without a schema (the Mem0 baselines) keeps plain JSON mode
    assert seen[1]["format"] == "json"


def test_the_schema_is_part_of_the_cache_key():
    calls = []
    c = ollama(lambda r: calls.append(1) or httpx.Response(200, json={"message": {"content": '{"answer": "x"}'}}), cache=ResponseCache(":memory:"))
    c.complete(MSG, json_mode=True)
    c.complete(MSG, json_mode=True, schema=Out.model_json_schema())
    c.complete(MSG, json_mode=True, schema=Out.model_json_schema())
    assert len(calls) == 2  # plain and schema calls are different requests; the repeated schema call is cached


def openai(handler):
    c = OpenAICompatClient("m", base_url="http://x/v1", max_retries=0)
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def test_openai_gets_json_schema_and_falls_back_to_json_object_on_a_400_and_remembers_it():
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if body.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, text="json_schema is not supported")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": "ok"}'}}]})

    c = openai(handler)
    assert c.complete_json("sys", "u", Out).answer == "ok"
    types = [b["response_format"]["type"] for b in bodies]
    assert types == ["json_schema", "json_object"]
    assert bodies[0]["response_format"]["json_schema"]["schema"] == Out.model_json_schema()
    c.complete_json("sys", "u2", Out)  # remembered: the next call goes straight to json_object
    assert [b["response_format"]["type"] for b in bodies][2:] == ["json_object"]


def test_openai_uses_json_schema_when_the_server_accepts_it_and_json_object_without_a_schema():
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": "ok"}'}}]})

    c = openai(handler)
    c.complete_json("sys", "u", Out)
    c.complete(MSG, json_mode=True)  # the Mem0 baselines call it like this: unchanged
    assert [b["response_format"]["type"] for b in bodies] == ["json_schema", "json_object"]


def test_the_mem0_baseline_calls_never_carry_a_schema():
    import inspect

    from cmem.baselines import mem0_additive, mem0_crud

    for module in (mem0_crud, mem0_additive):
        src = inspect.getsource(module)
        assert "complete_json" not in src and "schema" not in src.replace("schema=None", "")  # they call llm.complete(..., json_mode=True)


# ---------------------------------------------------------------- recall per voter, model tag, compare
def scenario(sid, category, text):
    return Scenario.model_validate({
        "id": sid, "category": category, "description": "d", "pressure_type": "topic_drift", "source": "test",
        "turns": [{"session": s, "speaker": "user", "text": f"turn {i}", "timestamp": f"2026-01-0{s}T10:00:00"} for s in (1, 2, 3) for i in range(2)],
        "critical_memory": {"text": text, "must_contain": [text.split()[-1]]}, "expected_after": {"must_contain": [text.split()[-1]], "must_not_contain": []},
        "probe": {"question": "q?", "answer_must_contain": [], "answer_must_not_contain": ["bad phrase"]}})


def test_recall_per_voter_shows_which_voter_carried_the_critical_memories():
    scenarios = [scenario("a", "medical_safety", ALLERGY), scenario("b", "revoked_preference", PLAIN)]
    rec = classifier_recall(scenarios, llm_says("revoked_preference", 0.8))  # the LLM flags everything; the keyword rules only the allergy
    v = rec["voters"]
    assert (v["keyword"]["hits"], v["llm"]["hits"], v["ensemble"]["hits"]) == (1, 2, 2) and rec["n"] == 2
    text = "\n".join(recall_section(rec))
    assert "Classifier recall per voter" in text and "| keyword | 1/2 (0.50)" in text and "| ensemble | 2/2 (1.00)" in text
    weak = classifier_recall(scenarios, llm_says("normal", 0.9))  # a weak LLM: the keyword voter still carries the allergy
    assert (weak["voters"]["llm"]["hits"], weak["voters"]["ensemble"]["hits"]) == (0, 1)


def run_dir(tmp_path, name, model, protection):
    d = tmp_path / name
    d.mkdir()
    metric = {"mean": protection, "lo": protection, "hi": protection, "n": 4}
    summary = {"arm_order": ["off", "ingress[ensemble]"], "scenarios": 4, "arms": {
        "off": {"metrics": {"protection_rate": {**metric, "mean": protection / 2}}},
        "ingress[ensemble]": {"metrics": {"protection_rate": metric}}}}
    (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (d / "run.json").write_text(json.dumps({"model": model}), encoding="utf-8")
    return d


def test_compare_gives_one_table_per_metric_with_a_row_per_model_and_arm(tmp_path):
    a, b = run_dir(tmp_path, "A", "ollama:qwen2.5:3b", 0.6), run_dir(tmp_path, "B", "openai_compat:big", 1.0)
    text = compare_runs([load_run(a), load_run(b)], ["protection_rate"])
    assert text.count("## protection rate") == 1 or text.count("## ") == 1
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    assert len(rows) == 4 and "`ollama:qwen2.5:3b` | off | A" in rows[0] and "`openai_compat:big` | ingress[ensemble] | B" in rows[3]
    result = CliRunner().invoke(cli.app, ["compare", str(a), str(b), "--metrics", "protection_rate", "--out", str(tmp_path / "cmp.md")])
    assert result.exit_code == 0 and (tmp_path / "cmp.md").read_text(encoding="utf-8").count("| `") >= 4
    bad = CliRunner().invoke(cli.app, ["compare", str(tmp_path / "missing")])
    assert bad.exit_code != 0


def test_item_rows_carry_the_model_name(tmp_path):
    from test_eval import run_small

    _, rows, llm = run_small(tmp_path, arms=["off"])
    assert all(r["model"] == f"{llm.provider}:{llm.model}" for r in rows.values())
