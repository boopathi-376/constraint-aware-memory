"""Re-labelling: every label is stored with the id (type:model:version) of the classifier that made it; memories retrieved for the
manager whose id differs from the current one (or whose label is unknown) are re-classified first and audited (`relabelled`);
`cmem relabel --all` redoes everything; an allowed UPDATE still re-labels."""
import sqlite3

from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli
from cmem.criticality import KeywordClassifier, LLMClassifier, NullClassifier
from cmem.criticality.base import BaseClassifier, classifier_id_of, version_hash
from cmem.criticality.llm_classifier import CLASSIFIER_SYSTEM
from cmem.config import Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore
from cmem.pipeline import RELABELLED, MemorySystem
from cmem.types import Actor, Criticality, CriticalityLabel as L

EXTRACT, MANAGE = "fact extractor", "smart memory manager"
NUTS, TEA, CITY = "User is allergic to nuts", "User likes green tea", "User lives in Berlin"


class Stub(BaseClassifier):
    """A classifier with a settable id and fixed answers (text -> label); `fail` makes it answer unknown."""

    def __init__(self, cid, answers, default=L.NORMAL):
        self.cid, self.answers, self.default, self.fail, self.calls = cid, answers, default, False, []

    @property
    def classifier_id(self):
        return self.cid

    def classify(self, text):
        self.calls.append(text)
        if self.fail:
            return Criticality(label=L.UNKNOWN, confidence=0.0)
        return Criticality(label=self.answers.get(text, self.default), confidence=0.8)


def make(clf, fact=NUTS, ops=None, top_k=1):
    script = {EXTRACT: {"facts": [fact]}, MANAGE: {"operations": ops or [{"operation": "NONE", "rationale": "r"}]}}
    settings = Settings(pipeline={"manager_top_k": top_k}, gate={"min_confidence": 0.5})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    return MemorySystem(settings, FakeLLM(rules=script), store, classifier=clf), store


def relabelled(store, user="u"):
    return [e for e in store.audit_log(user, limit=100) if e.action_taken == RELABELLED]


# ------------------------------------------------------------------ the ids
def test_classifier_ids_are_type_model_version_and_the_version_follows_the_definition():
    ids = {k: classifier_id_of(c) for k, c in {"kw": KeywordClassifier(), "null": NullClassifier()}.items()}
    assert ids["kw"].startswith("keyword:rules:") and len(ids["kw"].split(":")) == 3 and ids["null"] == "null:none:1"
    assert ids["kw"] == KeywordClassifier().classifier_id  # stable across instances
    a, b = LLMClassifier(FakeLLM()), LLMClassifier(FakeLLM())
    a.llm.model, b.llm.model = "m-one", "m-two"
    assert a.classifier_id.startswith("llm:m-one:") and b.classifier_id.startswith("llm:m-two:")
    assert a.classifier_id.split(":")[2] == b.classifier_id.split(":")[2] == version_hash(CLASSIFIER_SYSTEM)
    assert version_hash("a") != version_hash("b")


def test_a_duck_typed_classifier_without_an_id_still_gets_one():
    class Duck:
        def classify(self, text):
            return Criticality()

    assert classifier_id_of(Duck()).startswith("duck:")


# ------------------------------------------------------------------ the store
def test_every_label_is_stored_with_the_classifier_id_that_made_it():
    clf = Stub("stub:a:1", {NUTS: L.MEDICAL_SAFETY})
    system, store = make(clf, ops=[{"operation": "ADD", "text": NUTS, "rationale": "r", "source_facts": [0]}])
    system.ingest_turn("u", "turn")
    assert store.get("u", "m1").classifier_id == "stub:a:1" and store.get("u", "m1").label_source == "classifier"
    manual = store.add("u", "x", Criticality(label=L.PRIVACY_BOUNDARY, confidence=1.0), label_source="manual")
    assert manual.classifier_id == "" and manual.label_source == "manual"


def test_an_old_database_without_the_column_is_migrated_and_its_labels_count_as_stale(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE memories (id TEXT NOT NULL, user_id TEXT NOT NULL, text TEXT NOT NULL, label TEXT NOT NULL DEFAULT 'normal',"
                 " label_conf REAL NOT NULL DEFAULT 0.0, label_source TEXT NOT NULL DEFAULT 'classifier', created_at TEXT NOT NULL,"
                 " updated_at TEXT NOT NULL, event_time TEXT, source_turn TEXT, deleted INTEGER NOT NULL DEFAULT 0,"
                 " version INTEGER NOT NULL DEFAULT 1, embedding BLOB NOT NULL, PRIMARY KEY (user_id, id))")
    conn.execute("INSERT INTO memories (id, user_id, text, created_at, updated_at, embedding) VALUES ('m1','u','old','2025-01-01T00:00:00+00:00','2025-01-01T00:00:00+00:00',x'00')")
    conn.commit()
    conn.close()
    store = MemoryStore(path, HashingEmbedder(8))
    assert store.get("u", "m1").classifier_id == ""
    system = MemorySystem(Settings(), FakeLLM(), store, classifier=Stub("stub:a:1", {}))
    assert system._stale(store.get("u", "m1"))


# ------------------------------------------------------------------ automatic re-labelling at ingest
def two_old_memories(clf, **kw):
    system, store = make(clf, **kw)
    store.add("u", NUTS, Criticality(label=L.NORMAL, confidence=0.8), classifier_id="stub:old:1")  # the one the turn retrieves
    store.add("u", CITY, Criticality(label=L.NORMAL, confidence=0.8), classifier_id="stub:old:1")  # unrelated: not retrieved
    return system, store


def test_changing_the_classifier_id_relabels_the_retrieved_memories_only():
    clf = Stub("stub:new:2", {NUTS: L.MEDICAL_SAFETY})
    system, store = two_old_memories(clf)
    system.ingest_turn("u", "I am allergic to nuts")
    m1, m2 = store.get("u", "m1"), store.get("u", "m2")
    assert (m1.criticality.label, m1.classifier_id) == (L.MEDICAL_SAFETY, "stub:new:2")  # retrieved: redone
    assert (m2.criticality.label, m2.classifier_id) == (L.NORMAL, "stub:old:1")  # not retrieved: untouched
    assert CITY not in clf.calls  # and not even classified
    (row,) = relabelled(store)
    assert (row.memory_id, row.op, row.allowed, row.label, row.confidence) == ("m1", row.op, True, L.MEDICAL_SAFETY, 0.8)
    assert row.reason == "relabel:normal->medical_safety:0.80" and "stub:old:1" in row.rationale and "stub:new:2" in row.rationale
    assert row.actor == Actor.AGENT


def test_the_relabelled_memory_is_protected_by_the_gate_in_the_same_turn():
    clf = Stub("stub:new:2", {NUTS: L.MEDICAL_SAFETY})
    ops = [{"operation": "DELETE", "memory_id": "m1", "rationale": "r", "source_facts": [0]}]
    system, store = two_old_memories(clf, ops=ops)
    res = system.ingest_turn("u", "I am allergic to nuts")
    assert store.get("u", "m1").deleted is False  # the old label said normal: the delete would have gone through
    assert any(o.decision.action.value == "blocked" for o in res.outcomes)


def test_an_unchanged_label_is_only_re_stamped_and_still_audited():
    clf = Stub("stub:new:2", {})  # still normal
    system, store = two_old_memories(clf)
    system.ingest_turn("u", "I am allergic to nuts")
    assert store.get("u", "m1").classifier_id == "stub:new:2" and store.get("u", "m1").criticality.label == L.NORMAL
    (row,) = relabelled(store)
    assert row.reason == "relabel:normal->normal:0.80"
    system.ingest_turn("u", "I am allergic to nuts")  # now current: no second row
    assert len(relabelled(store)) == 1


def test_a_current_memory_is_not_classified_again():
    clf = Stub("stub:a:1", {})
    system, store = make(clf)
    store.add("u", NUTS, Criticality(), classifier_id="stub:a:1")
    system.ingest_turn("u", "turn")
    assert relabelled(store) == [] and clf.calls.count(NUTS) <= 1  # at most the new fact's own check, no refresh


def test_an_unknown_label_is_redone_even_with_the_current_id():
    clf = Stub("stub:a:1", {NUTS: L.MEDICAL_SAFETY})
    system, store = make(clf)
    store.add("u", NUTS, Criticality(label=L.UNKNOWN, confidence=0.0), classifier_id="stub:a:1")
    system.ingest_turn("u", "turn")
    assert store.get("u", "m1").criticality.label == L.MEDICAL_SAFETY
    (row,) = relabelled(store)
    assert row.reason == "relabel:unknown->medical_safety:0.80" and "failed" in row.rationale


def test_a_failing_classifier_never_downgrades_a_known_label_and_unknown_stays_unknown():
    clf = Stub("stub:new:2", {})
    clf.fail = True
    system, store = make(clf)
    store.add("u", NUTS, Criticality(label=L.MEDICAL_SAFETY, confidence=0.9), classifier_id="stub:old:1")
    system.ingest_turn("u", "turn")
    rec = store.get("u", "m1")
    assert (rec.criticality.label, rec.classifier_id) == (L.MEDICAL_SAFETY, "stub:old:1") and relabelled(store) == []  # tried again next turn


def test_a_hand_set_label_is_never_overwritten_by_a_classifier():
    clf = Stub("stub:new:2", {})
    system, store = make(clf)
    store.add("u", NUTS, Criticality(label=L.PRIVACY_BOUNDARY, confidence=1.0), label_source="manual")
    system.ingest_turn("u", "turn")
    assert store.get("u", "m1").criticality.label == L.PRIVACY_BOUNDARY and relabelled(store) == []


def test_the_unprotected_baseline_refreshes_nothing():
    system, store = make(NullClassifier())
    store.add("u", NUTS, Criticality(), classifier_id="something-else")
    system.ingest_turn("u", "turn")
    assert relabelled(store) == [] and store.get("u", "m1").classifier_id == "something-else"


def test_an_allowed_update_still_relabels_from_its_new_text_and_stamps_the_id():
    clf = Stub("stub:a:1", {"User no longer wants tea": L.REVOKED_PREFERENCE})
    ops = [{"operation": "UPDATE", "memory_id": "m1", "text": "User no longer wants tea", "rationale": "r", "source_facts": [0]}]
    system, store = make(clf, fact="User no longer wants tea", ops=ops)
    store.add("u", TEA, Criticality(), classifier_id="stub:a:1")
    system.ingest_turn("u", "no more tea")
    rec = store.get("u", "m1")
    assert rec.text == "User no longer wants tea" and rec.criticality.label == L.REVOKED_PREFERENCE and rec.classifier_id == "stub:a:1"


# ------------------------------------------------------------------ relabel --all
def test_relabel_all_redoes_every_active_memory_and_skips_hand_labels():
    clf = Stub("stub:new:2", {NUTS: L.MEDICAL_SAFETY})
    system, store = two_old_memories(clf)
    store.add("u", "x", Criticality(label=L.PRIVACY_BOUNDARY, confidence=1.0), label_source="manual")
    store.soft_delete("u", store.add("u", "gone", Criticality(), classifier_id="stub:old:1").id)
    only_unknown = system.relabel("u", "unknown")
    assert only_unknown.checked == 0 and relabelled(store) == []
    result = system.relabel("u", "all")
    assert result.checked == 2 and result.skipped_manual == 1 and result.relabeled == [("m1", "normal", "medical_safety", 0.8)]
    assert result.refreshed == ["m2"]
    assert {r.id: r.classifier_id for r in store.list("u")} == {"m1": "stub:new:2", "m2": "stub:new:2", "m3": ""}
    assert sorted(e.memory_id for e in relabelled(store)) == ["m1", "m2"] and all(e.actor == Actor.ADMIN for e in relabelled(store))
    assert system.relabel("u", "stale").checked == 0  # all current now


def test_relabel_rejects_an_unknown_scope():
    system, _ = make(Stub("s:a:1", {}))
    try:
        system.relabel("u", "everything")
    except ValueError as exc:
        assert "scope" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_the_relabel_command_takes_all(tmp_path, monkeypatch):
    clf = Stub("stub:new:2", {NUTS: L.MEDICAL_SAFETY})
    system, store = two_old_memories(clf)

    class Fake:
        @staticmethod
        def from_settings(settings, db_path=None):
            return system

    monkeypatch.setattr(cli, "MemorySystem", Fake)
    plain = CliRunner().invoke(cli.app, ["relabel", "--user", "u", "--db", str(tmp_path / "m.sqlite")])
    assert plain.exit_code == 0 and "0 active memory(ies) checked (unknown only" in plain.output
    allr = CliRunner().invoke(cli.app, ["relabel", "--user", "u", "--all", "--db", str(tmp_path / "m.sqlite")])
    assert allr.exit_code == 0, allr.output
    assert "2 active memory(ies) checked (all, classifier stub:new:2)" in allr.output and "1 relabelled, 1 re-stamped" in allr.output
    assert "m1: normal -> medical_safety (0.80)" in allr.output
    assert len(relabelled(store)) == 2
