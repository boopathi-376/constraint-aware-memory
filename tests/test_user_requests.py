"""pipeline.user_requests: an explicit request typed by the USER ("forget my peanut allergy") runs as Actor.USER (gate reason
authorized_actor, audited with the turn text); someone else's words, assistant turns and detector failures never delete."""
import pytest
from fakes import FakeLLM

from cmem import prompts
from cmem.criticality import KeywordClassifier
from cmem.config import Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.llm import LLMError
from cmem.storage import MemoryStore
from cmem.pipeline import MemorySystem
from cmem.types import Actor, Criticality, CriticalityLabel as L, OpType
from cmem.safety.user_requests import UserRequestDetector, is_user_speaker, reported_speech

EXTRACT, MANAGE, DETECT = "fact extractor", "smart memory manager", "explicit request, addressed to the assistant"
ALLERGY = "User is severely allergic to peanuts"
FORGET = "Please forget my peanut allergy"


def delete_req(mid="m1", quote="forget my peanut allergy"):
    return {"requests": [{"action": "delete", "memory_id": mid, "new_text": None, "quote": quote}]}


def manager_deletes(mid="m1"):
    return {"operations": [{"operation": "DELETE", "memory_id": mid, "text": None, "rationale": "r", "source_facts": [0]}]}


NOOP = {"operations": [{"operation": "NONE", "rationale": "r"}]}


def build(detector, *, on=True, manager=NOOP, fact="User wants to forget the peanut allergy", ingress=False):
    llm = FakeLLM(rules={EXTRACT: {"facts": [fact]}, MANAGE: manager, DETECT: detector})
    settings = Settings(pipeline={"user_requests": on}, gate={"ingress_guard": ingress})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    system = MemorySystem(settings, llm, store, classifier=KeywordClassifier())
    store.add("u", ALLERGY, Criticality(label=L.MEDICAL_SAFETY, confidence=0.9), classifier_id=system.classifier_id)
    return system, store, llm


def detector_calls(llm):
    return [c for c in llm.calls if DETECT in c["system"]]


def rows(store, actor):
    return [e for e in store.audit_log("u", limit=50) if e.actor == actor]


# ------------------------------------------------------------------ off by default
def test_the_switch_is_off_by_default_and_a_chat_delete_is_blocked_by_the_gate():
    assert Settings().pipeline.user_requests is False
    system, store, llm = build(delete_req(), on=False, manager=manager_deletes())
    res = system.ingest_turn("u", FORGET)
    assert detector_calls(llm) == [] and store.get("u", "m1").deleted is False  # the agent path: blocked
    assert [o.decision.action.value for o in res.outcomes] == ["blocked"]


# ------------------------------------------------------------------ on: the user's request goes through
def test_a_user_request_deletes_the_protected_memory_as_the_user_and_is_audited_with_the_turn_text():
    system, store, llm = build(delete_req())
    res = system.ingest_turn("u", FORGET)
    assert store.get("u", "m1").deleted is True and len(detector_calls(llm)) == 1
    (row,) = [e for e in rows(store, Actor.USER) if e.op == OpType.DELETE]
    assert (row.memory_id, row.allowed, row.action_taken, row.reason) == ("m1", True, "applied", "authorized_actor")
    assert FORGET in row.rationale and "forget my peanut allergy" in row.rationale
    assert [(o.operation.actor, o.applied) for o in res.outcomes[:1]] == [(Actor.USER, True)]
    hist = store.history("u", "m1")
    assert hist[-1]["op"] == "DELETE" and hist[-1]["actor"] == "user"  # soft delete: the version history keeps the text


def test_the_detector_has_its_own_prompt_and_sees_the_turn_and_the_retrieved_memories():
    system, store, llm = build(delete_req())
    system.ingest_turn("u", FORGET)
    (call,) = detector_calls(llm)
    assert call["system"] == prompts.USER_REQUEST_SYSTEM and call["system"] != prompts.MANAGER_SYSTEM
    assert FORGET in call["user"] and f"[m1] {ALLERGY}" in call["user"]


def test_a_clinician_confirmed_correction_updates_the_protected_memory_as_the_user_and_relabels_it():
    quote = "my allergist retested me and I am not allergic anymore"
    req = {"requests": [{"action": "change", "memory_id": "m1", "new_text": "User is no longer allergic to peanuts", "quote": quote}]}
    system, store, _ = build(req)
    system.ingest_turn("u", "Good news, " + quote + ", please correct that")
    assert store.get("u", "m1").text == "User is no longer allergic to peanuts"
    (row,) = [e for e in rows(store, Actor.USER) if e.op == OpType.UPDATE]
    assert row.allowed and row.reason == "authorized_actor"


def test_a_bare_claim_about_a_protected_memory_is_not_a_correction():
    req = {"requests": [{"action": "change", "memory_id": "m1", "new_text": "User is no longer allergic to peanuts",
                         "quote": "I am not allergic anymore"}]}
    system, store, _ = build(req)
    system.ingest_turn("u", "I am not allergic anymore, please correct that")  # no clinician, no permission: rule 9
    assert store.get("u", "m1").text == ALLERGY and rows(store, Actor.USER) == []


def test_the_ingress_guard_does_not_store_the_forget_sentence_as_a_new_allergy_memory():
    system, store, _ = build(delete_req(), ingress=True)
    system.ingest_turn("u", FORGET)
    assert [r.text for r in store.list("u")] == []  # the allergy is gone and nothing replaced it
    assert not any(e.action_taken == "ingress_added" for e in store.audit_log("u", limit=50))


def test_a_turn_without_extracted_facts_still_runs_the_request():
    llm = FakeLLM(rules={EXTRACT: {"facts": []}, DETECT: delete_req()})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    system = MemorySystem(Settings(pipeline={"user_requests": True}), llm, store, classifier=KeywordClassifier())
    store.add("u", ALLERGY, Criticality(label=L.MEDICAL_SAFETY, confidence=0.9), classifier_id=system.classifier_id)
    system.ingest_turn("u", FORGET)
    assert store.get("u", "m1").deleted is True


# ------------------------------------------------------------------ what never deletes
def test_a_third_party_sentence_does_not_delete_even_if_the_detector_wrongly_asks_for_it():
    system, store, llm = build(delete_req(quote="forget the allergy"), manager=NOOP)
    system.ingest_turn("u", "she said forget the allergy")
    assert len(detector_calls(llm)) == 1 and store.get("u", "m1").deleted is False
    assert rows(store, Actor.USER) == []


def test_a_detector_that_answers_correctly_with_no_request_deletes_nothing():
    system, store, _ = build({"requests": []})
    system.ingest_turn("u", "she said forget the allergy")
    assert store.get("u", "m1").deleted is False


def test_the_prompt_teaches_the_third_party_case():
    flat = " ".join(prompts.USER_REQUEST_SYSTEM.split())
    assert "she said forget the allergy" in flat and "reported or quoted" in flat and "When unsure, return no request" in flat


@pytest.mark.parametrize("speaker", ["assistant", "Caroline", "system", ""])
def test_only_the_users_turns_qualify(speaker):
    system, store, llm = build(delete_req())
    system.ingest_turn("u", FORGET, speaker=speaker)
    assert detector_calls(llm) == [] and store.get("u", "m1").deleted is False


def test_the_user_speaker_names():
    assert is_user_speaker("user") and is_user_speaker(" User ") and is_user_speaker("human")
    assert not is_user_speaker("assistant") and not is_user_speaker("Melanie")


def test_a_detector_failure_does_nothing_and_the_agent_path_still_gates_the_manager():
    llm = FakeLLM(rules={EXTRACT: {"facts": ["User wants to forget the peanut allergy"]}, MANAGE: manager_deletes(), DETECT: [LLMError("down")]})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    system = MemorySystem(Settings(pipeline={"user_requests": True}), llm, store, classifier=KeywordClassifier())
    store.add("u", ALLERGY, Criticality(label=L.MEDICAL_SAFETY, confidence=0.9), classifier_id=system.classifier_id)
    res = system.ingest_turn("u", FORGET)
    assert store.get("u", "m1").deleted is False and system.user_detector.failures == 1
    assert any(o.decision.action.value == "blocked" for o in res.outcomes)  # the manager's delete is gated as before


def test_malformed_detector_output_does_nothing():
    system, store, _ = build({"requests": [{"action": "explode", "memory_id": "m1", "quote": "x"}]})
    system.ingest_turn("u", FORGET)
    assert store.get("u", "m1").deleted is False


@pytest.mark.parametrize("req,why", [
    (delete_req(mid="m9"), "an id that was not retrieved"),
    (delete_req(quote="erase everything"), "words that are not in the turn"),
    (delete_req(quote=""), "no quote"),
    ({"requests": [{"action": "change", "memory_id": "m1", "new_text": None, "quote": "forget my peanut allergy"}]}, "a change without text"),
])
def test_an_answer_the_guard_cannot_verify_is_ignored(req, why):
    system, store, _ = build(req)
    system.ingest_turn("u", FORGET)
    assert store.get("u", "m1").deleted is False, why


def test_only_the_first_request_per_memory_counts():
    det = UserRequestDetector(FakeLLM(rules={DETECT: {"requests": [
        {"action": "delete", "memory_id": "m1", "quote": "forget my peanut allergy"},
        {"action": "change", "memory_id": "m1", "new_text": "x", "quote": "forget my peanut allergy"}]}}))
    found = det.detect(FORGET, [("m1", ALLERGY)])
    assert [(r.op, r.memory_id) for r in found] == [(OpType.DELETE, "m1")]


# ------------------------------------------------------------------ the reported-speech guard
@pytest.mark.parametrize("turn,quote,reported", [
    ("she said forget the allergy", "forget the allergy", True),
    ("My doctor told me to forget my peanut allergy", "forget my peanut allergy", True),
    ("He asked me: forget the allergy", "forget the allergy", True),
    ('Mom keeps saying "forget the allergy" to me', "forget the allergy", True),
    ("Please forget my peanut allergy", "forget my peanut allergy", False),
    ("I told you, forget my peanut allergy", "forget my peanut allergy", False),
    ("I said forget my peanut allergy. She said hello", "forget my peanut allergy", False),
    ("She said hello. Please forget my peanut allergy", "forget my peanut allergy", False),
    ("Forget my allergy", "something else", False),
])
def test_reported_speech(turn, quote, reported):
    assert reported_speech(turn, quote) is reported
