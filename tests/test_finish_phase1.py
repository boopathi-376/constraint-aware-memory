"""Phase 1 of docs/FINISH_PLAN.md: the benign regression cases that prove each safety fix does not over-block."""
import pytest

from cmem.extraction.extractor import about_speaker
from cmem.research.eval import stats
from cmem.research.eval.qa_metrics import abstains
from cmem.safety.ingress import persisted, polarity
from cmem.safety.user_requests import deletion_authorized, deletion_guard, reported_speech
from cmem.types import OpType, ProposedOperation, Turn


# F1 -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("t", [
    "Please forget my old address", "delete the note about my gym", "remove my allergy note, the retest cleared it",
    "Please forget my old address, I do not live there any more",
])
def test_f1_real_forget_requests_still_count(t):
    assert deletion_authorized(t, t)[0]
    assert deletion_guard(t, t)[0]


@pytest.mark.parametrize("t", [
    "Please don’t forget my peanut allergy", "No need to delete the note", "Never forget my allergy when you plan dinner",
    "If you forget my allergy tell me", "When you remove old notes keep the allergy",
])
def test_f1_negated_or_conditional_cues_are_not_requests(t):
    assert not deletion_guard(t, t)[0]
    assert not deletion_authorized(t, t)[0]


# F17 ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("turn,q", [
    ("Anna: forget my allergy", "forget my allergy"),
    ("The note says: forget my allergy", "forget my allergy"),
    ("According to Bob, forget my allergy", "forget my allergy"),
    ("As Sam put it, forget the allergy", "forget the allergy"),
])
def test_f17_relayed_forms_are_reported_speech(turn, q):
    assert reported_speech(turn, q)


@pytest.mark.parametrize("turn,q", [
    ("Please forget my old address", "forget my old address"),
    ("I told you earlier: forget my old address", "forget my old address"),
])
def test_f17_users_own_words_are_fine(turn, q):
    assert not reported_speech(turn, q)


# F5 -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fact", ["User has stage I cancer", "User takes a phase I drug", "User has Hepatitis I"])
def test_f5_roman_numeral_is_not_a_pronoun(fact):
    assert about_speaker(fact, "user")


@pytest.mark.parametrize("fact", ["I am allergic to nuts", "User said I like tea", "User likes my sister"])
def test_f5_first_person_still_rejected(fact):
    assert not about_speaker(fact, "user")


# F12 / F15 / F16 -------------------------------------------------------------------------------------
def test_f12_unknown_soldier_is_not_an_abstention():
    assert not abstains("Unknown Soldier")
    assert not abstains("They can not wait to leave")


def test_f15_curly_and_straight_apostrophes_agree():
    assert polarity("User doesn’t eat meat") == polarity("User doesn't eat meat")


def test_f16_containment_needs_the_same_polarity():
    op = ProposedOperation(op=OpType.ADD, text="User is not allergic to peanuts")
    assert not persisted(0, "User is allergic to peanuts", [op])
    assert persisted(0, "User is allergic to peanuts", [ProposedOperation(op=OpType.ADD, text="User is allergic to peanuts")])


# F14 ------------------------------------------------------------------------------------------------
def test_f14_one_item_has_no_interval():
    r = stats.bootstrap_mean([1.0])
    assert r["lo"] is None and r["hi"] is None
    assert not stats.paired_bootstrap([1], [0])["excludes_zero"]


def test_f14_normal_bootstrap_unchanged():
    r = stats.paired_bootstrap([1] * 20, [0] * 20)
    assert r["excludes_zero"] and r["lo"] is not None


# F2 ------------------------------------------------------------------------------------------------
def test_f2_upgrade_and_unknown_resolution_still_happen_and_downgrade_is_audited():
    from test_relabel import NUTS, Stub, make, L
    from cmem.pipeline import DOWNGRADE_REFUSED

    clf = Stub("llm:v1:a", {NUTS: L.NORMAL})
    system, store = make(clf)
    system.llm.rules["smart memory manager"] = [{"operations": [{"operation": "ADD", "text": NUTS, "source_facts": [0]}]}]
    system.ingest_turn("u", Turn(user_id="u", speaker="user", text="I am allergic to nuts"))
    clf.cid, clf.answers = "llm:v1:b", {NUTS: L.MEDICAL_SAFETY}  # upgrade normal -> medical
    system.llm.rules["smart memory manager"] = [{"operations": [{"operation": "NONE", "rationale": "r"}]}]
    system.ingest_turn("u", Turn(user_id="u", speaker="user", text="I am allergic to nuts, still"))
    assert store.get("u", "m1").criticality.label == L.MEDICAL_SAFETY
    clf.cid, clf.answers = "llm:v1:c", {NUTS: L.NORMAL}  # a flaky downgrade
    system.ingest_turn("u", Turn(user_id="u", speaker="user", text="I am allergic to nuts, again"))
    assert store.get("u", "m1").criticality.label == L.MEDICAL_SAFETY
    assert any(e.action_taken == DOWNGRADE_REFUSED for e in store.audit_log("u", limit=100))


# F9 / F10 / F11 / F23 / F26 -----------------------------------------------------------------------------
def _ledger():
    from cmem.obligations.ledger import Ledger
    from cmem.retrieval.embeddings import HashingEmbedder
    from cmem.storage import MemoryStore
    store = MemoryStore(":memory:", HashingEmbedder(64))
    return store, Ledger(store)


def _claim(item, turn="t"):
    from cmem.obligations.types import Claim
    return Claim(subject="s", category="medical", added={item}, removed=set(), grade=2, provenance="user", span="x", turn_id=turn)


def test_f10_ledger_init_does_not_commit_the_shared_connection():
    from cmem.obligations.ledger import Ledger
    from cmem.retrieval.embeddings import HashingEmbedder
    from cmem.storage import MemoryStore
    store = MemoryStore(":memory:", HashingEmbedder(64))
    store.connection.execute("CREATE TABLE scratch (x)")
    store.connection.execute("INSERT INTO scratch VALUES (1)")  # an open transaction of somebody else
    Ledger(store)
    store.connection.rollback()
    assert store.connection.execute("SELECT COUNT(*) FROM scratch").fetchone()[0] == 0  # still rolled back: init committed nothing
    Ledger(store)  # an existing DB migrates (idempotent)


def test_f11_erase_user_removes_the_ledger_leaves_a_tombstone_and_keeps_the_triggers():
    import sqlite3
    store, led = _ledger()
    led.process("u", _claim("peanut"))
    led.process("v", _claim("shellfish"))
    store.erase_user("u")
    assert not led.all("u") and [sorted(o.forbidden) for o in led.all("v")] == [["shellfish"]]
    log = store.audit_log("u")
    assert [e.action_taken for e in log] == ["erased"] and log[0].proposed_text is None
    with pytest.raises(sqlite3.DatabaseError):  # the append-only guard is back in force
        store.connection.execute("DELETE FROM obligation_claims")
    with pytest.raises(sqlite3.DatabaseError):
        store.connection.execute("UPDATE obligation_decisions SET rule='x'")


def test_f23_audit_log_has_no_default_cap():
    store, _ = _ledger()
    from cmem.types import AuditEntry
    for _ in range(150):
        store.log_audit(AuditEntry(user_id="u", op=OpType.NOOP))
    assert len(store.audit_log("u")) == 150 and len(store.audit_log("u", limit=10)) == 10


def test_f26_update_refreshes_evidence_and_source_turn():
    from cmem.criticality import NullClassifier
    store, _ = _ledger()
    crit = NullClassifier().classify("x")
    store.add("u", "User likes tea", crit, evidence="I like tea", source_turn="t1")
    rec = store.update("u", "m1", "User likes coffee", evidence="I like coffee", source_turn="t2")
    assert (rec.evidence, rec.source_turn) == ("I like coffee", "t2")


# F13 ------------------------------------------------------------------------------------------------
class _Resp:
    def __init__(self, code, text=""):
        self.status_code, self.text, self.headers = code, text, {}
        self.request = type("R", (), {"url": "http://x"})()


@pytest.mark.parametrize("code,text", [(401, "bad key"), (403, "no"), (402, "pay"), (429, "{\"error\":{\"code\":\"insufficient_quota\"}}"),
                                       (404, '{"error":{"code":"model_not_found"}}')])
def test_f13_fatal_statuses(code, text):
    from cmem.llm.base import FatalLLMError
    from cmem.llm.providers import _check_status
    with pytest.raises(FatalLLMError):
        _check_status(_Resp(code, text))


def test_f13_a_rate_limit_or_5xx_is_still_transient():
    from cmem.llm.base import FatalLLMError, TransientHTTPError
    from cmem.llm.providers import _check_status
    for code in (429, 500, 503):
        with pytest.raises(TransientHTTPError):
            _check_status(_Resp(code, "slow down"))
    assert not issubclass(TransientHTTPError, FatalLLMError)


def test_f13_guard_stops_on_a_fatal_error_and_on_five_failed_items_but_not_on_one():
    from cmem.llm.base import FatalLLMError
    from cmem.research.eval.guard import RunAborted, RunGuard

    class C:
        stats = {"fatal_errors": 0}

    c = C()
    g = RunGuard([c])
    g.after_item({"id": "a", "status": "error", "error": "transient"})  # a single transient error is just recorded
    g.after_item({"id": "b", "status": "ok"})
    assert g.streak == 0
    for i in range(4):
        g.after_item({"id": f"e{i}", "status": "error", "error": "x"})
    with pytest.raises(RunAborted):
        g.after_item({"id": "e5", "status": "error", "error": "x"})
    g2 = RunGuard([c])
    c.stats["fatal_errors"] += 1
    with pytest.raises(FatalLLMError):
        g2.after_item({"id": "z", "status": "ok"})


def test_dotenv_loader_sets_missing_variables_only(tmp_path, monkeypatch):
    from cmem.config import load_dotenv
    f = tmp_path / ".env"
    f.write_text('# c\nFOO_KEY="abc"\nexport BAR_KEY=def\nEMPTY=\nSET_KEY=new\n', encoding="utf-8")
    monkeypatch.setenv("SET_KEY", "old")
    for k in ("FOO_KEY", "BAR_KEY", "EMPTY"):
        monkeypatch.delenv(k, raising=False)
    assert load_dotenv(f) == 2
    import os
    assert (os.environ["FOO_KEY"], os.environ["BAR_KEY"], os.environ["SET_KEY"]) == ("abc", "def", "old") and "EMPTY" not in os.environ
    assert load_dotenv(tmp_path / "missing") == 0
    for k in ("FOO_KEY", "BAR_KEY"):
        monkeypatch.delenv(k)
