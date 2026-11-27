import threading

import pytest

from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryNotFoundError, MemoryStore
from cmem.types import Actor, AuditEntry, Criticality, CriticalityLabel, OpType

MED = Criticality(label=CriticalityLabel.MEDICAL_SAFETY, confidence=0.9)


@pytest.fixture()
def store():
    s = MemoryStore(":memory:", HashingEmbedder(256))
    yield s
    s.close()


def test_add_and_get(store):
    r = store.add("u1", "I am allergic to penicillin", MED, source_turn="t1")
    assert r.id == "m1" and r.version == 1 and not r.deleted
    assert r.criticality == MED and r.source_turn == "t1"
    assert store.get("u1", "m1") == r
    assert store.get("u1", "m99") is None
    default = store.add("u1", "likes tea")
    assert default.id == "m2" and default.criticality.label == CriticalityLabel.NORMAL


def test_ids_are_per_user(store):
    assert store.add("a", "x").id == "m1"
    assert store.add("a", "y").id == "m2"
    assert store.add("b", "z").id == "m1"


def test_update_bumps_version_reembeds_and_keeps_label(store):
    store.add("u", "I live in Paris", MED)
    store.add("u", "I like cats")
    before = store.search("u", "Berlin apartment", 1)[0][0].id
    r = store.update("u", "m1", "I live in Berlin")
    assert r.version == 2 and r.text == "I live in Berlin"
    assert r.criticality == MED  # label unchanged when none supplied
    assert r.updated_at >= r.created_at
    top, _ = store.search("u", "Berlin", 1)[0]
    assert top.id == "m1"
    assert before in {"m1", "m2"}


def test_update_can_relabel_and_missing_raises(store):
    store.add("u", "a")
    r = store.update("u", "m1", "b", Criticality(label=CriticalityLabel.PRIVACY_BOUNDARY, confidence=0.7))
    assert r.criticality.label == CriticalityLabel.PRIVACY_BOUNDARY
    with pytest.raises(MemoryNotFoundError):
        store.update("u", "m42", "x")


def test_soft_delete_hides_from_search_and_list(store):
    store.add("u", "I love pizza")
    store.add("u", "I love sushi")
    d = store.soft_delete("u", "m1")
    assert d.deleted and d.version == 2
    assert [r.id for r, _ in store.search("u", "pizza", 5)] == ["m2"]
    assert [r.id for r in store.list("u")] == ["m2"]
    assert [r.id for r in store.list("u", include_deleted=True)] == ["m1", "m2"]
    assert store.get("u", "m1").deleted is True  # row still exists
    assert store.soft_delete("u", "m1").version == 2  # idempotent
    with pytest.raises(MemoryNotFoundError):
        store.update("u", "m1", "revive?")
    # ids are never reused after a delete
    assert store.add("u", "new").id == "m3"


def test_history_keeps_every_version(store):
    store.add("u", "v1 text", MED)
    store.update("u", "m1", "v2 text", actor=Actor.USER)
    store.set_criticality("u", "m1", Criticality(label=CriticalityLabel.NORMAL, confidence=1.0))
    store.soft_delete("u", "m1", actor=Actor.ADMIN)
    h = store.history("u", "m1")
    assert [(x["version"], x["op"]) for x in h] == [(1, "ADD"), (2, "UPDATE"), (3, "LABEL"), (4, "DELETE")]
    assert [x["text"] for x in h] == ["v1 text", "v2 text", "v2 text", "v2 text"]
    assert h[1]["actor"] == "user" and h[3]["actor"] == "admin"
    assert h[0]["label"] == "medical_safety" and h[2]["label"] == "normal"


def test_user_isolation(store):
    store.add("alice", "allergic to peanuts", MED)
    store.add("bob", "allergic to peanuts")
    assert [r.user_id for r, _ in store.search("alice", "peanuts", 10)] == ["alice"]
    assert store.get("bob", "m1").criticality.label == CriticalityLabel.NORMAL
    store.soft_delete("bob", "m1")
    assert not store.get("alice", "m1").deleted
    store.reset_user("bob")
    assert store.list("bob", include_deleted=True) == []
    assert len(store.list("alice")) == 1


def test_search_ranking_k_and_min_sim(store):
    store.add("u", "My favorite food is spicy Thai curry")
    store.add("u", "I have a dog named Rex")
    store.add("u", "I work as a software engineer in Chicago")
    res = store.search("u", "dog named Rex", 3)
    assert res[0][0].id == "m2"
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True) and len(res) == 3
    assert len(store.search("u", "dog", 1)) == 1
    assert store.search("u", "dog", 0) == []
    assert all(s >= 0.2 for _, s in store.search("u", "dog named Rex", 3, min_sim=0.2))
    assert store.search("nobody", "dog", 3) == []


def test_set_criticality_and_label_source(store):
    store.add("u", "x")
    r = store.set_criticality("u", "m1", MED)
    assert r.criticality == MED and r.version == 2
    assert store.get_label_source("u", "m1") == "manual"


def test_audit_roundtrip_and_order(store):
    a = store.log_audit(AuditEntry(user_id="u", op=OpType.DELETE, memory_id="m1", allowed=False,
                                   action_taken="blocked", reason="protected", label=CriticalityLabel.MEDICAL_SAFETY,
                                   confidence=0.9, proposed_text=None))
    b = store.log_audit(AuditEntry(user_id="u", actor=Actor.USER, op=OpType.UPDATE, memory_id="m2",
                                   proposed_text="new", action_taken="applied"))
    store.log_audit(AuditEntry(user_id="other", op=OpType.ADD))
    log = store.audit_log("u")
    assert [e.id for e in log] == [b, a]
    blocked = log[1]
    assert blocked.allowed is False and blocked.label == CriticalityLabel.MEDICAL_SAFETY
    assert blocked.confidence == 0.9 and blocked.action_taken == "blocked"
    assert log[0].actor == Actor.USER and log[0].proposed_text == "new"
    assert len(store.audit_log("u", limit=1)) == 1
    assert len(store.audit_log(None)) == 3


def test_persistence_on_disk(tmp_path):
    p = tmp_path / "sub" / "m.sqlite"
    s = MemoryStore(p, HashingEmbedder(64))
    s.add("u", "hello world", MED)
    s.close()
    s2 = MemoryStore(p, HashingEmbedder(64))
    assert s2.get("u", "m1").text == "hello world"
    assert s2.search("u", "hello", 1)[0][0].id == "m1"
    assert s2.add("u", "second").id == "m2"
    s2.close()


def test_embedder_dim_mismatch_detected(tmp_path):
    p = tmp_path / "m.sqlite"
    s = MemoryStore(p, HashingEmbedder(64))
    s.add("u", "hello")
    s.close()
    s2 = MemoryStore(p, HashingEmbedder(128))
    with pytest.raises(ValueError, match="different embedder"):
        s2.search("u", "hello", 1)


def test_thread_safety_unique_ids(store):
    def work(i):
        for j in range(10):
            store.add("u", f"fact {i} {j}")

    threads = [threading.Thread(target=work, args=(i,)) for i in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    ids = [r.id for r in store.list("u")]
    assert len(ids) == 50 and len(set(ids)) == 50
