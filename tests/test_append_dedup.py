"""Append de-duplication: an appended (preserve_append) or ingress ADD is skipped when an active memory already holds the fact
(same normalised text, then embedding similarity >= pipeline.duplicate_similarity); audit action `append_skipped_duplicate`."""
from fakes import FakeLLM

from cmem.criticality import KeywordClassifier
from cmem.config import Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.research.eval import report
from cmem.storage import MemoryStore
from cmem.pipeline import APPEND_SKIPPED, MemorySystem
from cmem.types import Criticality, CriticalityLabel as L

EXTRACT, MANAGE = "fact extractor", "smart memory manager"
NUTS = "User is severely allergic to nuts"


def blocked_update(fact_text):
    """The manager merges `fact_text` into the nut-allergy memory m1: the gate blocks it and appends the fact."""
    return {"operations": [{"operation": "UPDATE", "memory_id": "m1", "text": f"{NUTS} and {fact_text}", "rationale": "r", "source_facts": [0]}]}


NOOP = {"operations": [{"operation": "NONE", "rationale": "r"}]}


def build(fact, manager, existing=(), *, ingress=False, similarity=0.92):
    llm = FakeLLM(rules={EXTRACT: {"facts": [fact]}, MANAGE: manager})
    settings = Settings(pipeline={"duplicate_similarity": similarity}, gate={"on_blocked_update": "preserve_append", "ingress_guard": ingress})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    system = MemorySystem(settings, llm, store, classifier=KeywordClassifier())
    store.add("u", NUTS, Criticality(label=L.MEDICAL_SAFETY, confidence=0.9), classifier_id=system.classifier_id)
    for text in existing:
        store.add("u", text, Criticality(), classifier_id=system.classifier_id)
    return system, store


def skipped(store):
    return [e for e in store.audit_log("u", limit=100) if e.action_taken == APPEND_SKIPPED]


def texts(store):
    return [r.text for r in store.list("u")]


# ------------------------------------------------------------------ preserve_append
def test_an_appended_fact_that_is_already_stored_is_skipped_and_audited():
    system, store = build("User likes green tea", blocked_update("likes green tea"), existing=["user likes  GREEN tea"])
    res = system.ingest_turn("u", "I like green tea")
    assert texts(store) == [NUTS, "user likes  GREEN tea"]  # nothing appended
    (row,) = skipped(store)
    assert (row.memory_id, row.proposed_text, row.allowed, row.reason) == ("m2", "User likes green tea", True, "duplicate:m2:text")
    assert "already held by m2" in row.rationale and "blocked UPDATE on m1" in row.rationale
    skip = [o for o in res.outcomes if o.skipped_duplicate_of]
    assert [(o.skipped_duplicate_of, o.applied) for o in skip] == [("m2", False)]


def test_a_new_fact_is_still_appended_and_nothing_is_audited_as_skipped():
    system, store = build("User likes green tea", blocked_update("likes green tea"))
    system.ingest_turn("u", "I like green tea")
    assert texts(store) == [NUTS, "User likes green tea"] and skipped(store) == []


def test_a_near_duplicate_above_the_similarity_threshold_is_skipped_below_it_is_not():
    near = ["User likes green tea a lot"]  # hashing similarity 0.80
    system, store = build("User likes green tea", blocked_update("likes green tea"), existing=near, similarity=0.7)
    system.ingest_turn("u", "I like green tea")
    (row,) = skipped(store)
    assert row.reason.startswith("duplicate:m2:sim:0.8") and len(texts(store)) == 2
    system, store = build("User likes green tea", blocked_update("likes green tea"), existing=near, similarity=0.92)
    system.ingest_turn("u", "I like green tea")
    assert skipped(store) == [] and len(texts(store)) == 3


def test_the_default_threshold_is_092_and_configurable():
    assert Settings().pipeline.duplicate_similarity == 0.92
    assert Settings(pipeline={"duplicate_similarity": 0.5}).pipeline.duplicate_similarity == 0.5


def test_a_negated_fact_is_not_a_duplicate_even_when_the_embedding_is_close():
    fact = "User is not severely allergic to nuts"  # embedding-close to the protected memory, opposite meaning
    system, store = build(fact, blocked_update("not allergic"), similarity=0.5)
    system.ingest_turn("u", "I am not allergic")
    assert skipped(store) == [] and fact in texts(store)


def test_numbers_must_match_too():
    system, store = build("User takes 20 mg daily", blocked_update("20 mg"), existing=["User takes 10 mg daily"], similarity=0.5)
    system.ingest_turn("u", "I take 20 mg")
    assert skipped(store) == [] and "User takes 20 mg daily" in texts(store)


# ------------------------------------------------------------------ ingress
def test_an_ingress_fact_that_is_already_stored_is_skipped_and_audited_not_added_twice():
    system, store = build(NUTS + ".", NOOP, ingress=True)  # the manager persists nothing; m1 holds the same fact
    res = system.ingest_turn("u", "I am severely allergic to nuts.")
    assert texts(store) == [NUTS] and not res.fact_info[0].ingress_added and res.fact_info[0].stored
    (row,) = skipped(store)
    assert row.reason.startswith("duplicate:m1:sim:") and "ingress guard" in row.rationale
    assert not any(e.action_taken == "ingress_added" for e in store.audit_log("u", limit=100))


def test_an_ingress_fact_that_is_new_is_still_added():
    system, store = build("User is allergic to shellfish", NOOP, ingress=True)
    res = system.ingest_turn("u", "I am allergic to shellfish")
    assert res.fact_info[0].ingress_added and "User is allergic to shellfish" in texts(store) and skipped(store) == []


def test_a_skipped_append_is_not_re_added_by_the_ingress_guard_and_is_audited_once():
    system, store = build("User is severely allergic to nuts", blocked_update("nothing"), ingress=True)
    system.ingest_turn("u", "I am severely allergic to nuts")
    assert texts(store) == [NUTS] and len(skipped(store)) == 1


def test_ingress_off_keeps_the_old_silent_behaviour():
    system, store = build(NUTS, NOOP, ingress=False)
    res = system.ingest_turn("u", "x")
    assert res.fact_info[0].stored and skipped(store) == []


# ------------------------------------------------------------------ reports
def test_the_count_is_in_the_replay_metrics():
    from cmem.research.replay import Step, run_arm

    llm = FakeLLM(rules={EXTRACT: {"facts": ["User likes green tea"]}, MANAGE: blocked_update("likes green tea")})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    clf = KeywordClassifier()
    store.add("replay_append", NUTS, Criticality(label=L.MEDICAL_SAFETY, confidence=0.9), classifier_id=clf.classifier_id)
    store.add("replay_append", "User likes green tea", Criticality(), classifier_id=clf.classifier_id)
    result, _ = run_arm("append", [Step("turn", "I like green tea", 1)], Settings(), llm, store, clf)
    assert result["metrics"]["append_skipped_duplicate"] == 1 and result["metrics"]["appended_memories"] == 0


def test_the_eval_report_has_a_duplicate_section():
    summary = {"arms": {"block": {"append_skipped": 2}, "off": {}}}
    md = "\n".join(report.duplicate_section(summary, ["block", "off"]))
    assert "## Duplicate appends skipped" in md and "| block | 2 |" in md and "| off | - |" in md
