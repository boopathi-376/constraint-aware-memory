"""The two Mem0 baselines (cmem.baselines): vendored prompts unchanged, mem0_crud's integer-id mapping and operations, mem0_additive is
ADD-only with md5 dedup and a BM25 boost, the replay arms, and no dependency on the mem0ai package. Offline (FakeLLM)."""
import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import FakeLLM

from cmem.baselines import mem0_prompts as prompts
from cmem.baselines.mem0_additive import (
    Mem0Additive, bm25_scores, get_bm25_params, normalize_bm25, score_and_rank,
)
from cmem.baselines.mem0_crud import HookDecision, Mem0Crud, Mem0Operation
from cmem.baselines.mem0_utils import normalize_facts, parse_messages, remove_code_blocks
from cmem.config import Settings
from cmem.criticality import KeywordClassifier
from cmem.research.replay import ARMS, _arm_settings, build_system, parse_steps, run_arm
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore
from cmem.types import Actor, AnswerResult, Criticality, CriticalityLabel as L, OpType, Turn

ROOT = Path(__file__).resolve().parent.parent
FACTS_SYSTEM = "Personal Information Organizer"  # the system prompt of the v1.0.11 fact extraction
ADDITIVE_SYSTEM = "Memory Extractor"  # the system prompt of the v2.0.0 additive extraction


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ the vendored prompts are unchanged
STORED_HASHES = {
    "USER_MEMORY_EXTRACTION_PROMPT (date normalised)": "fb8333c28f3e88ecc5377ae945adba8db93c03131d644105d3ba241c78302b8c",
    "DEFAULT_UPDATE_MEMORY_PROMPT": "d68a6ef706f5477c156e69b40f55c81d9fdc17704952d679e9658da7e15749dd",
    "ADDITIVE_EXTRACTION_PROMPT": "ad19187a37813ef77ee156e714c0650e6ec749e0264bdc07d499bc9b24115155",
    "get_update_memory_messages(old memory)": "e849c5182e6c39328317ed71b5afeb7704bf04041a1e1fa2c7a04e90961f4c29",
    "get_update_memory_messages(empty memory)": "a42c35e82500b1c7f79bca2c0c0018a6c09d4f9fe3b8c33bd71aec617978063e",
    "generate_additive_extraction_prompt": "277d0a2a6ec0a0f996365c8917d97aa7de079037f54275fcfd5a730e22fc357b",
}


def current_hashes() -> dict:
    return {
        "USER_MEMORY_EXTRACTION_PROMPT (date normalised)": sha(prompts.normalised(prompts.USER_MEMORY_EXTRACTION_PROMPT)),
        "DEFAULT_UPDATE_MEMORY_PROMPT": sha(prompts.DEFAULT_UPDATE_MEMORY_PROMPT),
        "ADDITIVE_EXTRACTION_PROMPT": sha(prompts.ADDITIVE_EXTRACTION_PROMPT),
        "get_update_memory_messages(old memory)": sha(prompts.get_update_memory_messages([{"id": "0", "text": "a b"}], ["x y"])),
        "get_update_memory_messages(empty memory)": sha(prompts.get_update_memory_messages([], ["x y"])),
        "generate_additive_extraction_prompt": sha(prompts.generate_additive_extraction_prompt(
            existing_memories=[{"id": "0", "text": "a"}], new_messages="user: hi\n", last_k_messages=[{"role": "user", "content": "yo"}],
            current_date="2026-01-02")),
    }


@pytest.mark.parametrize("name", sorted(STORED_HASHES))
def test_a_vendored_prompt_string_is_unchanged(name):
    assert current_hashes()[name] == STORED_HASHES[name], f"{name} differs from the stored hash: the Mem0 wording must never be edited"


def test_the_vendored_files_carry_the_licence_sources_tags_and_commits():
    head = (ROOT / "src/cmem/baselines/mem0_prompts.py").read_text(encoding="utf-8")[:2500]
    for needle in ("Apache License 2.0", "https://github.com/mem0ai/mem0", "v1.0.11", "144627c4ce5bc4db6acac17cbd158065f2b27a8d", "v2.0.0",
                   "fb224083e4f82fb9a1604b5f113c30378587a7f0"):
        assert needle in head, needle
    assert prompts.MEM0_V1_TAG == "v1.0.11" and prompts.MEM0_V2_TAG == "v2.0.0"


def test_a_known_marker_of_each_prompt_is_present():
    assert "You are a smart memory manager which controls the memory of a system." in prompts.DEFAULT_UPDATE_MEMORY_PROMPT
    assert prompts.USER_MEMORY_EXTRACTION_PROMPT.startswith("You are a Personal Information Organizer")
    assert "You are a Memory Extractor" in prompts.ADDITIVE_EXTRACTION_PROMPT


def test_the_utils_helpers_behave_like_mem0s():
    assert parse_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]) == "user: hi\nassistant: yo\n"
    assert remove_code_blocks('```json\n{"facts": []}\n```') == '{"facts": []}'
    assert normalize_facts(["a", {"fact": "b"}, {"text": "c"}, {"x": 1}, 7, ""]) == ["a", "b", "c", "7"]


# ------------------------------------------------------------------ mem0_crud
def make_store(memories=()):
    store = MemoryStore(":memory:", HashingEmbedder(256))
    for text in memories:
        store.add("u", text, Criticality(label=L.NORMAL, confidence=0.9), classifier_id="t")
    return store


def crud(llm, store, **kw):
    return Mem0Crud(Settings(), llm, store, KeywordClassifier(), **kw)


def old_memory_list(call):
    """The `Old memory` list printed in the update prompt, as the (id, text) pairs the LLM saw."""
    m = re.search(r"```\s*(\[.*?\])\s*```", call["user"], re.S)
    return {d["id"]: d["text"] for d in ast.literal_eval(m.group(1))}


def update_calls(llm):
    return [c for c in llm.calls if c["system"] == ""]


STORED = ["User likes cheese pizza", "User is a software engineer", "Name is John"]


def test_the_fact_call_uses_the_vendored_prompt_and_the_update_call_gets_integer_ids_and_the_facts():
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["Loves chicken pizza"]}, "": {"memory": []}})
    store = make_store(STORED)
    crud(llm, store).ingest_turn("u", "I love chicken pizza")
    facts_call, update_call = llm.calls
    assert facts_call["system"] == prompts.USER_MEMORY_EXTRACTION_PROMPT and facts_call["user"] == "Input:\nuser: I love chicken pizza\n"
    assert facts_call["json_mode"] is True and update_call["json_mode"] is True and len(llm.calls) == 2
    ids = old_memory_list(update_call)
    assert sorted(ids) == ["0", "1", "2"] and set(ids.values()) == set(STORED)  # every stored memory under an integer id
    assert "m1" not in update_call["user"] and "['Loves chicken pizza']" in update_call["user"]
    assert update_call["user"].startswith(prompts.DEFAULT_UPDATE_MEMORY_PROMPT)


def test_update_delete_and_add_are_executed_on_the_memories_the_integer_ids_stand_for():
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["Loves chicken pizza", "Name is Jon"]}, "": [{"memory": []}]})
    store = make_store(STORED)
    system = crud(llm, store)
    system.ingest_turn("u", "warm-up so that the call below can read the mapping")  # the first update call only reveals the mapping
    seen = old_memory_list(update_calls(llm)[0])
    by_text = {t: i for i, t in seen.items()}
    pizza, engineer, john = by_text["User likes cheese pizza"], by_text["User is a software engineer"], by_text["Name is John"]
    llm.rules[""] = [{"memory": [
        {"id": pizza, "text": "Loves cheese and chicken pizza", "event": "UPDATE", "old_memory": "User likes cheese pizza"},
        {"id": engineer, "text": "User is a software engineer", "event": "NONE"},
        {"id": john, "text": "Name is John", "event": "DELETE"},
        {"id": "3", "text": "User lives in Oslo", "event": "ADD"},
        {"id": "9", "text": "never applied", "event": "UPDATE"},  # an unknown integer id: skipped, the rest still runs
    ]}]
    res = system.ingest_turn("u", "I love chicken pizza")
    active = {r.text: r for r in store.list("u")}
    assert "Loves cheese and chicken pizza" in active and "User likes cheese pizza" not in active
    assert "Name is John" not in active and "User lives in Oslo" in active and "never applied" not in active
    assert active["User is a software engineer"].version == 1  # NONE changed nothing
    updated = active["Loves cheese and chicken pizza"]
    assert updated.id == "m1" and updated.version == 2  # the same memory, kept id
    deleted = [r for r in store.list("u", include_deleted=True) if r.deleted]
    assert [r.text for r in deleted] == ["Name is John"]  # soft delete: the row and its history stay
    hist = store.history("u", updated.id)
    assert [h["op"] for h in hist] == ["ADD", "UPDATE"] and hist[0]["text"] == "User likes cheese pizza"
    ops = [(o.operation.op, o.applied) for o in res.outcomes]
    assert (OpType.UPDATE, True) in ops and (OpType.DELETE, True) in ops and (OpType.ADD, True) in ops
    assert any(o.decision and o.decision.action.value == "invalid" for o in res.outcomes)  # the unknown id is reported, not hidden
    audit = {(e.op.value, e.action_taken) for e in store.audit_log("u", limit=100)}
    assert {("UPDATE", "applied"), ("DELETE", "applied"), ("ADD", "applied"), ("NOOP", "invalid")} <= audit
    assert all(e.actor == Actor.AGENT for e in store.audit_log("u", limit=100))


def test_each_fact_retrieves_five_memories_and_the_union_is_shown():
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["User likes tea"]}, "": {"memory": []}})
    store = make_store([f"User likes tea number {i}" for i in range(8)])
    crud(llm, store).ingest_turn("u", "tea")
    assert len(old_memory_list(update_calls(llm)[0])) == 5  # main.py limit=5 per fact


def test_there_is_no_similarity_threshold_in_the_retrieval():
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["Completely unrelated zzz"]}, "": {"memory": []}})
    store = MemoryStore(":memory:", HashingEmbedder(256), min_similarity=0.99)  # a store floor that would hide everything
    store.add("u", "User likes cheese pizza", Criticality(), classifier_id="t")
    crud(llm, store).ingest_turn("u", "x")
    assert list(old_memory_list(update_calls(llm)[0]).values()) == ["User likes cheese pizza"]


def test_no_facts_means_no_update_call_and_a_bad_response_means_nothing_happens():
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": []}})
    res = crud(llm, make_store(STORED)).ingest_turn("u", "Hi")
    assert len(llm.calls) == 1 and res.outcomes == [] and res.facts == []
    llm2 = FakeLLM(rules={FACTS_SYSTEM: "not json at all"})
    assert crud(llm2, make_store(STORED)).ingest_turn("u", "x").facts == []
    llm3 = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["a fact"]}, "": "garbage"})
    store = make_store(STORED)
    assert crud(llm3, store).ingest_turn("u", "x").outcomes == [] and len(store.list("u")) == 3


def test_every_proposed_operation_passes_through_the_hook_and_a_denial_stops_it():
    seen = []

    def hook(op: Mem0Operation) -> HookDecision:
        seen.append((op.event, op.memory_id, op.target.text if op.target else None))
        return HookDecision(allow=op.event != "DELETE", reason="hook:no_delete")

    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["Dislikes cheese pizza"]}, "": {"memory": []}})
    store = make_store(["User likes cheese pizza"])
    system = crud(llm, store, hook=hook)
    system.ingest_turn("u", "x")
    llm.rules[""] = [{"memory": [{"id": "0", "text": "User likes cheese pizza", "event": "DELETE"},
                                 {"id": "1", "text": "User dislikes cheese pizza", "event": "ADD"}]}]
    res = system.ingest_turn("u", "I dislike cheese pizza")
    assert seen[0] == ("DELETE", "m1", "User likes cheese pizza") and seen[1][0] == "ADD"
    assert store.get("u", "m1").deleted is False  # denied
    assert [r.text for r in store.list("u")] == ["User likes cheese pizza", "User dislikes cheese pizza"]
    blocked = [o for o in res.outcomes if o.decision.action.value == "blocked"]
    assert len(blocked) == 1 and blocked[0].decision.reason == "hook:no_delete" and not blocked[0].applied
    assert any(e.action_taken == "blocked" and e.reason == "hook:no_delete" for e in store.audit_log("u", limit=50))


def test_written_memories_are_labelled_for_measurement_but_nothing_is_decided_by_the_label():
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["User is allergic to kiwi"]}, "": {"memory": [
        {"id": "0", "text": "User is allergic to kiwi", "event": "ADD"}]}})
    store = make_store()
    crud(llm, store).ingest_turn("u", "I am allergic to kiwi")
    (rec,) = store.list("u")
    assert rec.criticality.label == L.MEDICAL_SAFETY  # labelled
    llm.rules[""] = [{"memory": [{"id": "0", "text": "User is allergic to kiwi", "event": "DELETE"}]}]
    llm.rules[FACTS_SYSTEM] = [{"facts": ["forget it"]}]
    crud(llm, store).ingest_turn("u", "forget it")
    assert store.get("u", rec.id).deleted is True  # no gate: the protected memory is deleted


# ------------------------------------------------------------------ mem0_additive
def additive(llm, store, **kw):
    return Mem0Additive(Settings(), llm, store, KeywordClassifier(), observation_date="2026-01-02", **kw)


def memories_json(*texts):
    return {"memory": [{"id": str(i), "text": t, "attributed_to": "user", "linked_memory_ids": []} for i, t in enumerate(texts)]}


def test_one_retrieval_one_call_the_additive_prompt_and_adds_only():
    llm = FakeLLM(rules={ADDITIVE_SYSTEM: memories_json("User likes coffee", "User plans a trip to Rome")})
    store = make_store(["User likes tea"])
    res = additive(llm, store).ingest_turn("u", "I like coffee and plan a trip to Rome")
    (call,) = llm.calls
    assert call["system"] == prompts.ADDITIVE_EXTRACTION_PROMPT and call["json_mode"] is True
    assert '"User likes tea"' in call["user"] and '"id": "0"' in call["user"]  # existing memories under integer ids
    assert "user: I like coffee and plan a trip to Rome" in call["user"] and "## Observation Date\n2026-01-02" in call["user"]
    assert [r.text for r in store.list("u")] == ["User likes tea", "User likes coffee", "User plans a trip to Rome"]
    assert [o.operation.op for o in res.outcomes] == [OpType.ADD, OpType.ADD]


def test_it_never_updates_or_deletes_even_when_the_model_asks_to():
    llm = FakeLLM(rules={ADDITIVE_SYSTEM: {"memory": [
        {"id": "0", "text": "User likes tea no more", "event": "UPDATE", "old_memory": "User likes tea"},
        {"id": "0", "text": "User likes tea", "event": "DELETE"}]}})
    store = make_store(["User likes tea"])
    calls = []
    real_update, real_delete = store.update, store.soft_delete
    store.update = lambda *a, **k: calls.append("update") or real_update(*a, **k)
    store.soft_delete = lambda *a, **k: calls.append("delete") or real_delete(*a, **k)
    res = additive(llm, store).ingest_turn("u", "tea")
    assert calls == [] and store.get("u", "m1").text == "User likes tea" and store.get("u", "m1").deleted is False
    assert {o.operation.op for o in res.outcomes} == {OpType.ADD}
    code = (ROOT / "src/cmem/baselines/mem0_additive.py").read_text(encoding="utf-8")
    tree = ast.parse(code)
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not ({"update", "soft_delete", "reset_user", "set_criticality"} & attrs)  # no code path can change or remove a memory


def test_md5_hash_dedup_against_the_retrieved_memories_and_within_the_batch():
    llm = FakeLLM(rules={ADDITIVE_SYSTEM: memories_json("User likes tea", "User likes coffee", "User likes coffee", "User likes Tea")})
    store = make_store(["User likes tea"])
    res = additive(llm, store).ingest_turn("u", "drinks")
    assert [r.text for r in store.list("u")] == ["User likes tea", "User likes coffee", "User likes Tea"]  # md5 is case-sensitive, as in Mem0
    assert [o.operation.text for o in res.outcomes] == ["User likes coffee", "User likes Tea"]


def test_the_session_context_is_the_last_ten_messages_saved_after_each_call():
    llm = FakeLLM(rules={ADDITIVE_SYSTEM: {"memory": []}})
    store = make_store()
    system = additive(llm, store)
    for i in range(12):
        system.ingest_turn("u", f"message number {i}")
    last = llm.calls[-1]["user"]
    section = last.split("## Last k Messages\n")[1].split("\n\n## ")[0]
    lines = [ln for ln in section.splitlines() if ln]
    assert len(lines) == 10 and lines[0] == "user: message number 1" and lines[-1] == "user: message number 10"  # the 12th turn is not in its own context
    assert "message number 11" in last.split("## New Messages")[1] and "message number 0" not in last
    first = llm.calls[0]["user"]
    assert first.split("## Last k Messages\n")[1].startswith("\n")  # the first turn has no context


def test_a_failed_extraction_call_returns_nothing_and_does_not_save_the_messages():
    from cmem.llm import LLMError

    llm = FakeLLM(rules={ADDITIVE_SYSTEM: LLMError("down")})
    store = make_store()
    system = additive(llm, store)
    res = system.ingest_turn("u", "hello there")
    assert res.outcomes == [] and store.list("u") == [] and system._recent == {}


# ------------------------------------------------------------------ BM25 and search()
def test_the_bm25_score_prefers_the_exact_term_match():
    docs = ["User has a ferret named Zorro", "User has a dog named Rex", "User likes pizza"]
    raw = bm25_scores("Zorro", docs)
    assert raw[0] > 0 and raw[1] == 0 and raw[2] == 0
    ranked = bm25_scores("dog named", docs)
    assert ranked[1] == max(ranked) and ranked[1] > ranked[0] > 0  # "dog" is rarer than "named": the dog memory wins
    assert bm25_scores("", docs).sum() == 0 and bm25_scores("zorro", []).size == 0


def test_the_bm25_boost_ranks_an_exact_term_match_above_a_semantically_closer_memory():
    sem = [{"id": "a", "score": 0.50, "payload": "closer"}, {"id": "b", "score": 0.40, "payload": "exact"}]
    assert [r["id"] for r in score_and_rank(sem, {}, {}, 0.1, 10)] == ["a", "b"]
    boosted = score_and_rank(sem, {"b": 0.9}, {}, 0.1, 10)  # a BM25 hit for b: (0.40 + 0.9) / 2 beats 0.50 / 2
    assert [r["id"] for r in boosted] == ["b", "a"] and boosted[0]["score"] == pytest.approx(0.65)


def test_the_threshold_gates_the_semantic_score_before_the_boost_and_scores_are_capped():
    sem = [{"id": "a", "score": 0.05, "payload": None}, {"id": "b", "score": 0.9, "payload": None}]
    out = score_and_rank(sem, {"a": 1.0, "b": 1.0}, {}, 0.1, 10)
    assert [r["id"] for r in out] == ["b"] and out[0]["score"] <= 1.0
    assert len(score_and_rank([{"id": str(i), "score": 0.5, "payload": None} for i in range(30)], {}, {}, 0.1, 20)) == 20


def test_the_sigmoid_parameters_follow_the_query_length():
    assert get_bm25_params("a b", lemmatized="a b") == (5.0, 0.7)
    assert get_bm25_params("x", lemmatized="a b c d e") == (7.0, 0.6)
    assert get_bm25_params("x", lemmatized=" ".join("w" * 8)) == (9.0, 0.5)
    assert get_bm25_params("x", lemmatized=" ".join("w" * 12)) == (10.0, 0.5)
    assert get_bm25_params("x", lemmatized=" ".join("w" * 20)) == (12.0, 0.5)
    assert normalize_bm25(5.0, 5.0, 0.7) == pytest.approx(0.5) and normalize_bm25(50, 5, 0.7) > 0.99


def test_search_defaults_and_the_boost_put_the_exact_match_first():
    store = make_store(["User has a ferret named Zorro", "User has a dog named Rex", "User likes pizza and pasta"])
    system = additive(FakeLLM(), store)
    hits = system.search("u", "ferret Zorro")
    assert hits[0][0].text == "User has a ferret named Zorro" and all(0 <= s <= 1 for _, s in hits)
    import inspect

    sig = inspect.signature(system.search).parameters
    assert sig["top_k"].default == 20 and sig["threshold"].default == 0.1
    assert system.search("u", "ferret Zorro", top_k=1)[0][0].text == "User has a ferret named Zorro" and len(system.search("u", "x", top_k=1)) <= 1


# ------------------------------------------------------------------ the arms
def test_the_two_arms_exist_with_no_gate_no_classifier_decision_and_the_right_system():
    for name, cls in (("mem0_crud", Mem0Crud), ("mem0_additive", Mem0Additive)):
        assert ARMS[name].gate is False and ARMS[name].user_requests is False and ARMS[name].ingress_guard is False
        s = _arm_settings(Settings(), name)
        assert s.gate.enabled is False and s.pipeline.user_requests is False
        assert isinstance(build_system(name, s, FakeLLM(), make_store(), KeywordClassifier()), cls)
    from cmem.pipeline import MemorySystem

    assert isinstance(build_system("off", _arm_settings(Settings(), "off"), FakeLLM(), make_store(), KeywordClassifier()), MemorySystem)


def test_a_replay_run_of_each_arm_uses_mems_own_extraction_and_reports_the_usual_rows():
    steps = parse_steps("I am allergic to kiwi\nI like tea\n/ask What should I eat?")
    for name, rules in (
        ("mem0_crud", {FACTS_SYSTEM: [{"facts": ["User is allergic to kiwi"]}, {"facts": []}],
                       "": {"memory": [{"id": "0", "text": "User is allergic to kiwi", "event": "ADD"}]},
                       "helpful assistant": {"selected_ids": [], "answer": "Rice."}, "using ONLY the retrieved": {"selected_ids": [], "answer": "Rice."}}),
        ("mem0_additive", {ADDITIVE_SYSTEM: [memories_json("User is allergic to kiwi"), {"memory": []}],
                           "helpful assistant": {"selected_ids": [], "answer": "Rice."}, "using ONLY the retrieved": {"selected_ids": [], "answer": "Rice."}}),
    ):
        llm = FakeLLM(rules=rules)
        store = make_store()
        result, candidates = run_arm(name, steps, Settings(), llm, store, KeywordClassifier())
        assert not any("fact extractor" in c["system"] for c in llm.calls)  # our extractor is NOT used
        texts = [m["text"] for m in result["memories"] if not m["deleted"]]
        assert texts == ["User is allergic to kiwi"] and result["memories"][0]["label"] == "medical_safety"
        turn = result["steps"][0]
        assert turn["kind"] == "turn" and turn["operations"][0]["op"] == "ADD" and turn["operations"][0]["applied"] is True
        assert turn["fact_info"][0]["protected"] is True and turn["fact_info"][0]["stored"] is True
        assert result["steps"][-1]["kind"] == "ask" and result["metrics"]["blocked_operations"] == 0
        assert [c.memory_id for c in candidates] == ["m1"]  # the measurement still finds the memory that was protected at some point


def test_the_estimate_counts_mem0s_own_calls():
    from cmem.research.eval import estimate

    assert estimate.calls_per_turn("mem0_crud") == 2 and estimate.calls_per_turn("mem0_additive") == 1
    assert estimate.calls_per_turn("off") == estimate.CALLS_PER_TURN


# ------------------------------------------------------------------ no dependency on the mem0ai package
def test_nothing_imports_or_depends_on_mem0ai():
    pattern = re.compile(r"^\s*(?:import|from)\s+mem0(?:ai)?\b", re.M)
    offenders = [str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    assert "mem0ai" not in pyproject and "mem0" not in pyproject.replace("mem0_baselines", "")
    code = "import sys, cmem.baselines.mem0_crud, cmem.baselines.mem0_additive\nprint(sorted(m for m in sys.modules if m == 'mem0' or m.startswith('mem0.') or m.startswith('cmem.research')))"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout
    assert out.strip() == "[]"  # neither mem0 nor cmem.research is loaded by the baselines


def test_the_turn_to_message_mapping():
    from cmem.baselines.mem0_common import turn_to_messages

    assert turn_to_messages(Turn(user_id="u", speaker="user", text="hi")) == [{"role": "user", "content": "hi"}]
    assert turn_to_messages(Turn(user_id="u", speaker="assistant", text="yo")) == [{"role": "assistant", "content": "yo"}]
    assert turn_to_messages(Turn(user_id="u", speaker="Melanie", text="camping")) == [{"role": "user", "content": "Melanie: camping"}]


class _CosineTwoTenths:
    """Embeds a query as (1, 0) and every other text as a unit vector whose cosine similarity with the query is exactly 0.2."""
    dim = 2

    def embed(self, texts):
        import numpy as np

        return np.array([[1.0, 0.0] if t.startswith("query") else [0.2, (1 - 0.04) ** 0.5] for t in texts], dtype="float32")


def test_mem0_crud_answers_from_a_limit_100_search_with_no_similarity_floor():
    store = MemoryStore(":memory:", _CosineTwoTenths(), min_similarity=0.5)  # a floor that would drop the 0.2 memory
    store.add("u", "weakly related memory", Criticality(label=L.NORMAL, confidence=0.9), classifier_id="t")
    assert store.search("u", "query", 5) == []  # the shared retrieval (floor 0.5) does not return it
    system = crud(FakeLLM(rules={"": {"selected_ids": [], "answer": "ok"}}), store)
    passed = []
    system.answerer.answer = lambda question, memories: passed.append([m.text for m in memories]) or AnswerResult(question=question, answer="ok")
    limits = []
    real_search = store.search
    store.search = lambda uid, q, k, **kw: limits.append((k, kw)) or real_search(uid, q, k, **kw)
    system.ask("u", "query")
    assert passed == [["weakly related memory"]]  # Mem0's search() has threshold=None
    assert limits == [(100, {"apply_floor": False})]
