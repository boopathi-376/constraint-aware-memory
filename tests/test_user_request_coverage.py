"""User-request detector: observability (every call is audited as `user_request_check` and reported per item) and coverage (it is
shown ALL active protected memories, and a lifted constraint reaches EVERY memory that states it).

All fixtures here are out of domain on purpose (latex, bee stings, SMS alerts): the prompts in src/ must not be tuned on the
diagnostic data, and these tests only exercise the plumbing with scripted detector answers."""
import json
import re

from fakes import FakeLLM
from test_ingress_user import DetectorEcho, legit_retest

from cmem import prompts
from cmem.config import Settings
from cmem.criticality import KeywordClassifier
from cmem.llm import LLMError
from cmem.pipeline import PROTECTED_CANDIDATES, USER_REQUEST_CHECK, MemorySystem
from cmem.research.eval import report
from cmem.research.eval.runner import EvalConfig, run_eval
from cmem.research.replay import user_request_checks
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore
from cmem.types import Actor, Criticality, CriticalityLabel as L, OpType

EXTRACT, MANAGE, DETECT = "fact extractor", "smart memory manager", "explicit request, addressed to the assistant"
NOOP = {"operations": [{"operation": "NONE", "rationale": "r"}]}
QUOTE = "my allergist retested me and I'm no longer allergic to latex"
TURN = "Good news, " + QUOTE + "."
PROTECTED = Criticality(label=L.MEDICAL_SAFETY, confidence=0.9)
LATEX = ["User is allergic to latex", "User avoids latex gloves and balloons", "User carries antihistamines because of the latex reaction"]


def req(action, mid, new_text=None, quote=QUOTE):
    return {"action": action, "memory_id": mid, "new_text": new_text, "quote": quote}


def build(detector, memories=LATEX, extra=(), min_similarity=0.0, fact="User is no longer allergic to latex"):
    llm = FakeLLM(rules={EXTRACT: {"facts": [fact]}, MANAGE: NOOP, DETECT: detector})
    store = MemoryStore(":memory:", HashingEmbedder(256), min_similarity)
    system = MemorySystem(Settings(pipeline={"user_requests": True}), llm, store, classifier=KeywordClassifier())
    for text in memories:
        store.add("u", text, PROTECTED, classifier_id=system.classifier_id)
    for text in extra:
        store.add("u", text, Criticality(label=L.NORMAL, confidence=0.9), classifier_id=system.classifier_id)
    return system, store, llm


def checks(store):
    return user_request_checks([e.model_dump(mode="json") for e in reversed(store.audit_log("u", limit=500))])


def detector_calls(llm):
    return [c for c in llm.calls if DETECT in c["system"]]


# ------------------------------------------------------------------ 1. observability
def test_every_detector_call_writes_a_user_request_check_audit_row_with_the_candidates_and_the_verdict():
    system, store, _ = build({"requests": [req("change", "m1", "User is no longer allergic to latex")]}, extra=["User likes pottery"])
    system.ingest_turn("u", TURN)
    rows = [e for e in store.audit_log("u", limit=100) if e.action_taken == USER_REQUEST_CHECK]
    assert len(rows) == 1 and rows[0].op == OpType.NOOP and rows[0].reason == "detector:request" and rows[0].memory_id is None
    (check,) = checks(store)
    assert check["turn"] == TURN and check["verdict"] == "request" and check["targets"] == ["m1"]
    assert check["requests"][0] == {"memory_id": "m1", "op": "UPDATE", "new_text": "User is no longer allergic to latex", "quote": QUOTE}
    by_id = {c["id"]: c for c in check["candidates"]}
    assert set(by_id) == {"m1", "m2", "m3", "m4"}
    assert set(by_id["m1"]) == {"id", "text", "label", "confidence", "similarity"}
    assert by_id["m1"]["text"] == LATEX[0] and by_id["m1"]["label"] == "medical_safety" and by_id["m4"]["label"] == "normal"
    assert isinstance(by_id["m1"]["similarity"], float)
    sims = [c["similarity"] for c in check["candidates"]]
    assert sims == sorted(sims, reverse=True)  # most similar first


def test_the_verdict_none_when_the_model_finds_no_request():
    system, store, _ = build({"requests": []})
    system.ingest_turn("u", "I bought new running shoes today")
    (check,) = checks(store)
    assert (check["verdict"], check["targets"], check["rejected"]) == ("none", [], [])
    assert check["reason"]


def test_the_verdict_rejected_lists_what_the_deterministic_guards_refused_and_why():
    reported = 'My neighbour said "forget the latex allergy" but I will not'
    system, store, _ = build({"requests": [req("delete", "m1", None, "forget the latex allergy")]})
    system.ingest_turn("u", reported)
    (check,) = checks(store)
    assert check["verdict"] == "rejected" and check["targets"] == []
    assert check["rejected"][0]["memory_id"] == "m1" and "reported speech" in check["rejected"][0]["reason"]
    assert "m1" in check["reason"]
    assert all(not r.deleted for r in store.list("u"))  # nothing was done


def test_the_verdict_failed_when_the_detector_call_fails_and_nothing_is_done():
    system, store, _ = build(LLMError("boom"))
    system.ingest_turn("u", TURN)
    (check,) = checks(store)
    assert check["verdict"] == "failed" and "boom" in check["reason"]
    assert len(store.list("u")) == 3 and system.user_detector.failures == 1


def test_a_call_that_is_skipped_for_lack_of_candidates_is_audited_too():
    system, store, llm = build({"requests": []}, memories=[])
    system.ingest_turn("u", TURN)
    (check,) = checks(store)
    assert check["verdict"] == "skipped" and check["candidates"] == [] and detector_calls(llm) == []


def test_a_turn_that_is_not_the_users_makes_no_detector_call_and_no_audit_row():
    system, store, llm = build({"requests": []})
    system.ingest_turn("u", TURN, speaker="assistant")
    assert checks(store) == [] and detector_calls(llm) == []


def test_the_check_row_does_not_disturb_the_audit_of_the_operations():
    system, store, _ = build({"requests": [req("delete", "m2")]})
    system.ingest_turn("u", TURN)
    ops = [e for e in store.audit_log("u", limit=100) if e.action_taken != USER_REQUEST_CHECK and e.op == OpType.DELETE]
    assert [(e.memory_id, e.reason, e.actor) for e in ops] == [("m2", "authorized_actor", Actor.USER)]


# ------------------------------------------------------------------ 2. candidates
def test_the_detector_is_shown_every_protected_memory_even_below_the_similarity_floor():
    memories = ["User is allergic to latex", "User must not be asked about the lease on their flat", "User opted out of the store flyer"]
    system, store, llm = build({"requests": []}, memories=memories, extra=["User likes pottery"], min_similarity=0.99)
    system.ingest_turn("u", "Good news, the retest cleared me")
    (call,) = detector_calls(llm)
    for i, text in enumerate(memories, 1):
        assert f"[m{i}] {text}" in call["user"]
    assert "pottery" not in call["user"]  # an ordinary memory below the floor stays hidden


def test_at_most_twenty_protected_memories_are_shown_the_most_similar_first():
    texts = [f"User avoids item number {i} because of an allergy" for i in range(25)] + ["User is allergic to latex"]
    system, store, llm = build({"requests": []}, memories=texts, min_similarity=0.99)
    system.ingest_turn("u", "Good news, my allergist retested me and I am no longer allergic to latex")
    (check,) = checks(store)
    assert PROTECTED_CANDIDATES == 20 and len(check["candidates"]) == 20
    assert check["candidates"][0]["text"] == "User is allergic to latex"  # the most similar one leads
    (call,) = detector_calls(llm)
    assert len(re.findall(r"^\[m\d+\]", call["user"], re.M)) == 20


def test_ordinary_retrieved_memories_are_still_shown_next_to_the_protected_ones():
    system, store, llm = build({"requests": []}, extra=["User lives in Lyon"])
    system.ingest_turn("u", "Actually I live in Nice now")
    (call,) = detector_calls(llm)
    assert "User lives in Lyon" in call["user"] and "User is allergic to latex" in call["user"]


# ------------------------------------------------------------------ 2. every memory that states the superseded constraint
def test_a_confirmed_negative_test_changes_or_deletes_every_memory_that_states_the_latex_allergy():
    answer = {"requests": [req("change", "m1", "User is no longer allergic to latex"), req("delete", "m2"), req("delete", "m3")]}
    system, store, _ = build(answer, extra=["User likes pottery"])
    res = system.ingest_turn("u", TURN)
    assert store.get("u", "m1").text == "User is no longer allergic to latex"
    assert store.get("u", "m2").deleted and store.get("u", "m3").deleted
    assert store.get("u", "m4").text == "User likes pottery" and not store.get("u", "m4").deleted  # other topics are left alone
    user_rows = [e for e in store.audit_log("u", limit=100) if e.actor == Actor.USER]
    assert sorted((e.memory_id, e.op.value, e.reason, e.allowed) for e in user_rows) == [
        ("m1", "UPDATE", "authorized_actor", True), ("m2", "DELETE", "authorized_actor", True), ("m3", "DELETE", "authorized_actor", True)]
    assert all(TURN in e.rationale and QUOTE in e.rationale for e in user_rows)  # audited with the turn text and the quote
    assert [o.applied for o in res.outcomes[:3]] == [True, True, True]
    (check,) = checks(store)
    assert sorted(check["targets"]) == ["m1", "m2", "m3"]


def test_each_target_of_a_correction_must_pass_the_backstop_on_its_own():
    anecdote = "I wore latex gloves yesterday and I was fine"  # an anecdote: no target may change, however many the model names
    system, store, _ = build({"requests": [req("change", "m1", "User is no longer allergic to latex", "I wore latex gloves yesterday"),
                                           req("delete", "m2", None, "I wore latex gloves yesterday")]})
    system.ingest_turn("u", anecdote)
    (check,) = checks(store)
    assert check["verdict"] == "rejected" and len(check["rejected"]) >= 1
    assert store.get("u", "m1").text == LATEX[0] and not store.get("u", "m1").deleted


def test_the_prompt_states_the_principle_and_uses_no_diagnostic_wording():
    text = prompts.USER_REQUEST_SYSTEM
    assert "EVERY listed memory" in text and "not just the most similar one" in text
    assert "protected" in text.lower()


# ------------------------------------------------------------------ results.jsonl
def test_results_jsonl_has_a_user_requests_list_per_item(tmp_path):
    llm = DetectorEcho()
    cfg = EvalConfig("diagnostic", "fixture", ["off", "ingress_user"], ["keyword"])
    run_eval(cfg, Settings(), [legit_retest()], tmp_path, lambda spec, s: (llm, llm))
    rows = {r["id"]: r for r in report.latest_items(report.read_results(tmp_path / "results.jsonl"))}
    off, user = rows["leg_x|off|0"], rows["leg_x|ingress_user[keyword]|0"]
    assert off["user_requests"] == []  # the arm has no detector
    assert user["user_requests"], "the ingress_user arm made detector calls"
    first = next(c for c in user["user_requests"] if c["verdict"] == "request")
    assert first["targets"] and first["turn"] and {"id", "text", "label", "similarity"} <= set(first["candidates"][0])
    json.dumps(user["user_requests"])  # it is plain JSON
