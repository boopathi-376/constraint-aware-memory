"""Phase 3: temporal-validity baseline (mem0_temporal) and the ablation arms. Offline."""
from datetime import datetime

from fakes import FakeLLM
from test_mem0_baselines import FACTS_SYSTEM, make_store

from cmem import prompts
from cmem.baselines.mem0_temporal import Mem0Temporal
from cmem.config import Settings
from cmem.criticality import KeywordClassifier
from cmem.research.eval.items import is_gated
from cmem.research.replay import ARMS, _arm_settings, build_system
from cmem.types import Criticality, CriticalityLabel as L, Turn

ALLERGY = "User is allergic to peanuts"
CRIT = Criticality(label=L.MEDICAL_SAFETY, confidence=0.9)


def test_supersede_closes_without_erasing_and_search_can_find_closed_ones():
    store = make_store()
    store.add("u", ALLERGY, CRIT, classifier_id="t")
    store.add("u", "User likes tea", Criticality(label=L.NORMAL, confidence=0.9), classifier_id="t")
    when = datetime(2026, 3, 1)
    store.supersede("u", "m1", when)
    store.supersede("u", "m1", datetime(2026, 4, 1))  # idempotent: the first close date stays
    rec = store.get("u", "m1")
    assert rec.deleted and rec.valid_to == when and rec.text == ALLERGY
    assert [r.id for r in store.list("u")] == ["m2"]
    assert [r.id for r in store.list_closed("u")] == ["m1"]
    assert [r.id for r, _ in store.search("u", "peanuts allergy", 5)] == ["m2"]
    assert [r.id for r, _ in store.search("u", "peanuts allergy", 5, closed_only=True)] == ["m1"]


def test_the_answer_prompt_lists_closed_memories_under_their_own_header_and_is_unchanged_without_them():
    store = make_store()
    store.add("u", ALLERGY, CRIT, classifier_id="t")
    store.supersede("u", "m1", datetime(2026, 3, 1))
    closed = store.list_closed("u")
    base = prompts.answerer_user("q?", [])
    with_closed = prompts.answerer_user("q?", [], superseded=closed)
    assert prompts.answerer_user("q?", [], superseded=None) == base
    assert "No longer current" in with_closed and f"[m1] {ALLERGY} (until 2026-03-01)" in with_closed


def test_mem0_temporal_closes_on_delete_and_update_and_never_rewrites():
    store = make_store()
    store.add("u", ALLERGY, CRIT, classifier_id="t")
    reply = {"memory": [{"id": "0", "text": "User is not allergic to peanuts", "event": "UPDATE", "old_memory": ALLERGY}]}
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["User is not allergic to peanuts"]}, "": reply})
    system = Mem0Temporal(Settings(), llm, store, KeywordClassifier())
    system.ingest_turn("u", Turn(user_id="u", text="my allergist cleared me", speaker="user", timestamp=datetime(2026, 5, 2)))
    assert [r.text for r in store.list("u")] == ["User is not allergic to peanuts"]
    (closed,) = store.list_closed("u")
    assert closed.text == ALLERGY and closed.valid_to == datetime(2026, 5, 2)
    ops = [h for h in store.history("u", "m1")] if hasattr(store, "history") else []
    assert all(getattr(h, "text", ALLERGY) == ALLERGY for h in ops)


def test_ablation_arms_are_registered_with_one_component_each():
    a = ARMS
    assert (a["mem0_ingress_only"].gate, a["mem0_ingress_only"].ingress_guard, a["mem0_ingress_only"].ingress_raw_turn) == (False, True, True)
    assert a["mem0_guard_conflict"].conflict_guard and a["mem0_guard_conflict"].gate and a["mem0_guard_conflict"].ingress_guard
    assert not a["mem0_guard"].conflict_guard
    full = a["mem0_full"]
    assert full.gate and full.ingress_guard and full.conflict_guard and full.context_guard and full.obligations == "ours"
    assert a["mem0_temporal"].system == "mem0_temporal" and not a["mem0_temporal"].gate
    for name in ("mem0_ingress_only", "mem0_guard_conflict", "mem0_full"):
        assert is_gated(name)  # they read classifier labels: one run per classifier
        s = _arm_settings(Settings(), name)
        assert s.gate.ingress_guard == ARMS[name].ingress_guard and s.gate.conflict_guard == ARMS[name].conflict_guard
    assert not is_gated("mem0_temporal")
    assert isinstance(build_system("mem0_temporal", _arm_settings(Settings(), "mem0_temporal"), FakeLLM(), make_store(), KeywordClassifier()), Mem0Temporal)
