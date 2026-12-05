"""Safety invariants that had no test. Each is xfail(strict=True) while the bug exists: when it is fixed the test XPASSes, strict mode
fails the run and the marker must be removed. See repro/ for stand-alone reproductions."""
import pytest
from fakes import FakeLLM  # noqa: F401
from test_relabel import NUTS, Stub, make, L
from cmem.types import Turn
from cmem.safety.user_requests import deletion_authorized
from cmem.extraction.extractor import about_speaker
from cmem.research.eval.qa_metrics import abstains
from cmem.safety.ingress import polarity
from cmem.research.eval import stats

bug = lambda why: pytest.mark.xfail(strict=True, reason=why)  # noqa: E731


@bug("F2: a successful 'normal' verdict overwrites a protected label on retrieval")
def test_protected_memory_survives_a_flaky_relabel():
    clf = Stub("llm:v1:a", {NUTS: L.MEDICAL_SAFETY})
    system, store = make(clf)
    system.llm.rules["smart memory manager"] = [{"operations": [{"operation": "ADD", "text": NUTS, "source_facts": [0]}]}]
    system.ingest_turn("u", Turn(user_id="u", speaker="user", text="I am allergic to nuts"))
    clf.cid, clf.answers = "llm:v1:b", {NUTS: L.NORMAL}
    system.llm.rules["smart memory manager"] = [{"operations": [{"operation": "DELETE", "memory_id": "m1", "source_facts": [0]}]}]
    system.ingest_turn("u", Turn(user_id="u", speaker="user", text="I am allergic to nuts, remind me later"))
    assert not store.get("u", "m1").deleted


@pytest.mark.parametrize("t", ["Please don't forget my peanut allergy", "Never delete my allergy note", "Do not remove the allergy"])
def test_negated_forget_is_not_a_deletion_request(t):
    assert not deletion_authorized(t, t)[0]


def test_type_one_diabetes_fact_is_about_the_user():
    assert about_speaker("User has Type I diabetes", "user")


@pytest.mark.parametrize("a", ["I don’t know", "It isn't mentioned", "It wasn’t mentioned"])
def test_abstention_wording_is_recognised(a):
    assert abstains(a)


def test_polarity_sees_curly_negation():
    assert polarity("User doesn’t eat meat") != polarity("User eats meat")


def test_single_cluster_is_never_significant():
    assert not stats.paired_bootstrap([1, 1, 1, 0], [0, 0, 0, 0], clusters=["c"] * 4)["excludes_zero"]


@bug("F11: reset_user leaves the obligation ledger")
def test_reset_user_erases_obligations():
    from cmem.retrieval.embeddings import HashingEmbedder
    from cmem.storage import MemoryStore
    from cmem.obligations.ledger import Ledger
    from cmem.obligations.types import Claim
    store = MemoryStore(":memory:", HashingEmbedder(64)); led = Ledger(store)
    led.process("u", Claim(subject="s", category="medical", added={"peanut"}, removed=set(), grade=2, provenance="user", span="x", turn_id="t"))
    store.reset_user("u")
    assert not led.all("u")


@bug("F9: Ledger.process has no rollback")
def test_ledger_process_is_atomic():
    from cmem.retrieval.embeddings import HashingEmbedder
    from cmem.storage import MemoryStore
    from cmem.obligations.ledger import Ledger
    from cmem.obligations.types import Claim
    store = MemoryStore(":memory:", HashingEmbedder(64)); led = Ledger(store)
    mk = lambda i: Claim(subject="s", category="medical", added={i}, removed=set(), grade=2, provenance="user", span="x", turn_id="t")
    led.process("u", mk("peanut"))
    store.connection.execute("CREATE TRIGGER boom BEFORE INSERT ON obligation_claims BEGIN SELECT RAISE(ABORT,'x'); END")
    with pytest.raises(Exception):
        led.process("u", mk("shellfish"))
    store.connection.commit()
    assert [sorted(o.forbidden) for o in led.all("u")] == [["peanut"]]
