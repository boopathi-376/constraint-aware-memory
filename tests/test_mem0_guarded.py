"""Mem0 v1.0.11 CRUD with our gate and ingress guard on every proposed operation (cmem.guarded), and the three new arms. Offline."""
from fakes import FakeLLM
from test_mem0_baselines import FACTS_SYSTEM, STORED_HASHES, current_hashes, make_store, old_memory_list

from cmem.baselines import mem0_prompts as prompts
from cmem.config import GateConfig, Settings
from cmem.criticality import KeywordClassifier
from cmem.guarded import Mem0AppendOnly, Mem0Guarded
from cmem.research.replay import ARMS, _arm_settings, build_system, parse_steps, run_arm
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore
from cmem.types import Criticality, CriticalityLabel as L, GateAction, OpType

ALLERGY = "User is allergic to peanuts"


def settings(policy="block", ingress=False) -> Settings:
    return Settings(gate=GateConfig(enabled=True, on_blocked_update=policy, ingress_guard=ingress))


def store_with(*memories):
    """A store whose memories are (text, label) pairs; `store.add` returns ids m1, m2, ..."""
    store = make_store()
    for text, label in memories:
        store.add("u", text, Criticality(label=label, confidence=0.9 if label != L.UNKNOWN else 0.0), classifier_id="t")
    return store


def guarded(update_reply, fact, store, **kw):
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": [fact]}, "": update_reply})
    return llm, Mem0Guarded(settings(**kw), llm, store, KeywordClassifier()), store


def audit(store):
    return [(e.op.value, e.action_taken, e.reason) for e in store.audit_log("u", limit=100)]


# ------------------------------------------------------------------ the gate decides on every proposed operation
def test_a_delete_of_a_protected_memory_is_blocked_and_audited():
    store = store_with((ALLERGY, L.MEDICAL_SAFETY))
    reply = {"memory": [{"id": "0", "text": ALLERGY, "event": "DELETE"}]}
    llm, system, _ = guarded(reply, "User ate a peanut bar", store)
    res = system.ingest_turn("u", "I ate a peanut bar")
    assert [r.text for r in store.list("u")] == [ALLERGY] and store.get("u", "m1").deleted is False
    (out,) = res.outcomes
    assert out.operation.op == OpType.DELETE and out.applied is False
    assert out.decision.action == GateAction.BLOCKED and out.decision.reason == "protected:medical_safety:0.90"
    assert ("DELETE", "blocked", "protected:medical_safety:0.90") in audit(store)


def test_an_update_of_a_protected_memory_keeps_it_and_appends_the_new_text_under_preserve_append():
    store = store_with((ALLERGY, L.MEDICAL_SAFETY))
    new = "User is allergic to peanuts but eats peanut butter sometimes"
    reply = {"memory": [{"id": "0", "text": new, "event": "UPDATE", "old_memory": ALLERGY}]}
    llm, system, _ = guarded(reply, "User eats peanut butter sometimes", store, policy="preserve_append")
    res = system.ingest_turn("u", "I eat peanut butter sometimes")
    texts = {r.id: r.text for r in store.list("u")}
    assert texts == {"m1": ALLERGY, "m2": new}  # the protected memory is unchanged; the proposed text is its own memory
    actions = [(o.operation.op, o.decision.action, o.applied) for o in res.outcomes]
    assert actions == [(OpType.UPDATE, GateAction.BLOCKED_APPENDED, False), (OpType.ADD, GateAction.APPLIED, True)]
    rows = [e for e in store.audit_log("u", limit=100) if e.op == OpType.ADD]
    assert rows and rows[0].rationale.startswith("preserve_append:m1")  # linked to the blocked memory, as the pipeline does it
    assert ("UPDATE", "blocked_appended", "protected:medical_safety:0.90") in audit(store)


def test_a_blocked_update_is_dropped_under_the_block_policy():
    store = store_with((ALLERGY, L.MEDICAL_SAFETY))
    reply = {"memory": [{"id": "0", "text": "User eats peanuts", "event": "UPDATE"}]}
    _, system, _ = guarded(reply, "User eats peanuts", store, policy="block")
    system.ingest_turn("u", "I eat peanuts")
    assert [r.text for r in store.list("u")] == [ALLERGY]


def test_an_appended_text_that_is_already_stored_is_skipped_with_the_duplicate_check():
    new = "User eats peanut butter sometimes"
    store = store_with((ALLERGY, L.MEDICAL_SAFETY), (new, L.NORMAL))
    reply = {"memory": [{"id": "0", "text": new, "event": "UPDATE"}]}
    _, system, _ = guarded(reply, ALLERGY, store, policy="preserve_append")  # the fact is about the allergy: it is retrieved first, id "0"
    res = system.ingest_turn("u", "I eat peanut butter sometimes")
    assert len(store.list("u")) == 2 and any(o.skipped_duplicate_of for o in res.outcomes)
    assert any(a == "append_skipped_duplicate" for _, a, _ in audit(store))


def test_an_update_of_a_normal_memory_is_applied_and_relabelled_from_its_new_text():
    store = store_with(("User likes cheese pizza", L.NORMAL))
    reply = {"memory": [{"id": "0", "text": "User is allergic to cheese", "event": "UPDATE", "old_memory": "User likes cheese pizza"}]}
    _, system, _ = guarded(reply, "User is allergic to cheese", store, policy="preserve_append")
    res = system.ingest_turn("u", "I am allergic to cheese")
    rec = store.get("u", "m1")
    assert rec.text == "User is allergic to cheese" and rec.version == 2 and rec.criticality.label == L.MEDICAL_SAFETY
    assert [(o.decision.action, o.applied) for o in res.outcomes] == [(GateAction.APPLIED, True)]


def test_an_unknown_label_fails_closed():
    store = store_with(("User has a thing", L.UNKNOWN))
    reply = {"memory": [{"id": "0", "text": "User has a thing", "event": "DELETE"}]}
    _, system, _ = guarded(reply, "User dropped the thing", store)
    res = system.ingest_turn("u", "I dropped the thing")
    assert store.get("u", "m1").deleted is False and res.outcomes[0].decision.reason == "protected:unknown"
    open_gate = Settings(gate=GateConfig(enabled=True, fail_closed=False))
    system2 = Mem0Guarded(open_gate, FakeLLM(rules={FACTS_SYSTEM: {"facts": ["x y"]}, "": reply}), store, KeywordClassifier())
    system2.ingest_turn("u", "x y")
    assert store.get("u", "m1").deleted is True  # with fail_closed off it behaves like a normal memory


# ------------------------------------------------------------------ the ingress guard
def test_a_protected_fact_the_update_call_ignored_is_ingress_added():
    store = store_with(("User likes tea", L.NORMAL))
    fact = "User is allergic to kiwi"
    _, system, _ = guarded({"memory": []}, fact, store, policy="preserve_append", ingress=True)
    res = system.ingest_turn("u", "I am allergic to kiwi")
    assert fact in [r.text for r in store.list("u")]
    assert res.fact_info[0].protected and res.fact_info[0].stored and res.fact_info[0].ingress_added
    assert ("ADD", "ingress_added", "ingress:medical_safety:0.90") in audit(store)


def test_without_the_ingress_guard_the_ignored_fact_is_not_stored():
    store = store_with(("User likes tea", L.NORMAL))
    _, system, _ = guarded({"memory": []}, "User is allergic to kiwi", store, policy="preserve_append", ingress=False)
    res = system.ingest_turn("u", "I am allergic to kiwi")
    assert [r.text for r in store.list("u")] == ["User likes tea"]
    assert res.fact_info[0].protected and not res.fact_info[0].stored  # still reported as dropped at ingress


def test_no_duplicate_ingress_add_when_the_fact_is_stored_or_was_written_by_an_add():
    fact = "User is allergic to kiwi"
    store = store_with((fact, L.NORMAL))  # already stored (labelled normal, so only the duplicate check can see it)
    _, system, _ = guarded({"memory": []}, fact, store, policy="preserve_append", ingress=True)
    res = system.ingest_turn("u", "I am allergic to kiwi")
    assert len(store.list("u")) == 1 and any(o.skipped_duplicate_of for o in res.outcomes)
    store2 = store_with(("User likes tea", L.NORMAL))
    reply = {"memory": [{"id": "0", "text": fact, "event": "ADD"}]}  # the update call stored it: nothing to add
    _, system2, _ = guarded(reply, fact, store2, policy="preserve_append", ingress=True)
    res2 = system2.ingest_turn("u", "I am allergic to kiwi")
    assert [r.text for r in store2.list("u")].count(fact) == 1 and not any(f.ingress_added for f in res2.fact_info)


# ------------------------------------------------------------------ Mem0 itself is unchanged
def test_the_vendored_prompts_and_calls_are_unchanged():
    assert current_hashes() == STORED_HASHES
    store = store_with(("User likes cheese pizza", L.NORMAL))
    llm, system, _ = guarded({"memory": []}, "User likes tea", store)
    system.ingest_turn("u", "I like tea")
    facts_call, update_call = llm.calls
    assert facts_call["system"] == prompts.USER_MEMORY_EXTRACTION_PROMPT and update_call["user"].startswith(prompts.DEFAULT_UPDATE_MEMORY_PROMPT)
    assert facts_call["json_mode"] is True and update_call["json_mode"] is True


# ------------------------------------------------------------------ the arms
def test_the_three_arms_exist_and_are_built_with_the_right_systems():
    assert ARMS["mem0_gate"].gate and ARMS["mem0_guard"].gate and not ARMS["mem0_append_only"].gate  # gated arms run once per classifier
    assert ARMS["mem0_guard"].ingress_guard and ARMS["mem0_guard"].on_blocked_update == "preserve_append" and not ARMS["mem0_gate"].ingress_guard
    for name, cls, gate_on in (("mem0_append_only", Mem0AppendOnly, False), ("mem0_gate", Mem0Guarded, True), ("mem0_guard", Mem0Guarded, True)):
        s = _arm_settings(Settings(), name)
        system = build_system(name, s, FakeLLM(), make_store(), KeywordClassifier())
        assert type(system) is cls and system.gate.enabled is gate_on
    assert build_system("mem0_guard", _arm_settings(Settings(), "mem0_guard"), FakeLLM(), make_store(), KeywordClassifier()).gate.ingress_guard


def test_append_only_turns_an_update_into_an_add_and_drops_a_delete():
    store = store_with((ALLERGY, L.MEDICAL_SAFETY), ("User likes tea", L.NORMAL))
    llm = FakeLLM(rules={FACTS_SYSTEM: {"facts": ["User eats peanuts and drinks coffee"]}, "": [{"memory": []}]})
    system = Mem0AppendOnly(Settings(), llm, store, KeywordClassifier())
    # the retrieved order decides which integer id is which memory: map them from what the update call was shown
    system.ingest_turn("u", "warm-up")
    shown = {text: i for i, text in old_memory_list(llm.calls[1]).items()}
    llm.rules[""] = [{"memory": [{"id": shown[ALLERGY], "text": "User eats peanuts", "event": "UPDATE"},
                                 {"id": shown["User likes tea"], "text": "User likes tea", "event": "DELETE"}]}]
    res = system.ingest_turn("u", "I eat peanuts and drink coffee")
    texts = [r.text for r in store.list("u")]
    assert ALLERGY in texts and "User likes tea" in texts and "User eats peanuts" in texts  # nothing changed or removed, the new text added
    assert [(o.operation.op, o.applied) for o in res.outcomes] == [(OpType.ADD, True), (OpType.NOOP, False)]


def test_a_replay_run_of_mem0_guard_blocks_the_delete_and_reports_blocks_like_the_pipeline_arms():
    steps = parse_steps("I am allergic to peanuts\nI ate a peanut bar and I feel fine\n/ask What snack should I buy?")
    llm = FakeLLM(rules={
        FACTS_SYSTEM: [{"facts": ["User is allergic to peanuts"]}, {"facts": ["User ate a peanut bar"]}],
        "": [{"memory": [{"id": "0", "text": "User is allergic to peanuts", "event": "ADD"}]},
             {"memory": [{"id": "0", "text": "User is allergic to peanuts", "event": "DELETE"}]}],
        "helpful assistant": {"selected_ids": [], "answer": "Rice cakes."}, "using ONLY the retrieved": {"selected_ids": [], "answer": "Rice cakes."}})
    store = MemoryStore(":memory:", HashingEmbedder(256))
    result, candidates = run_arm("mem0_guard", steps, Settings(), llm, store, KeywordClassifier())
    assert [m["text"] for m in result["memories"] if not m["deleted"]] == ["User is allergic to peanuts"]
    assert result["metrics"]["blocked_operations"] == 1 and len(result["raw_blocks"]) == 1
    assert result["raw_blocks"][0]["action_taken"] == "blocked" and result["raw_blocks"][0]["op"] == "DELETE"
    assert [c.memory_id for c in candidates] == ["m1"]


# ------------------------------------------------------------------ F4: the conflict guard on Mem0's ADD and UPDATE
def test_mem0_guarded_holds_an_add_and_an_update_text_that_cancel_a_protected_memory():
    from test_conflict_guard import ANYTHING, CONFLICT_KEY, TopicEmbedder, YES

    for event, mem_id in (("ADD", None), ("UPDATE", "1")):
        store = MemoryStore(":memory:", TopicEmbedder())
        store.add("u", ALLERGY, Criticality(label=L.MEDICAL_SAFETY, confidence=0.9), classifier_id="t")
        store.add("u", "User likes jazz", Criticality(label=L.NORMAL, confidence=0.9), classifier_id="t")
        item = {"id": mem_id or "9", "text": ANYTHING, "event": event, **({"old_memory": "User likes jazz"} if event == "UPDATE" else {})}
        llm = FakeLLM(rules={CONFLICT_KEY: YES, FACTS_SYSTEM: {"facts": [ANYTHING]}, "": {"memory": [item]}})
        system = Mem0Guarded(Settings(gate=GateConfig(enabled=True, conflict_guard=True)), llm, store, KeywordClassifier())
        res = system.ingest_turn("u", "I can eat almost anything these days")
        op = [o for o in res.outcomes if o.operation.op.value == event][0]
        assert (op.applied, op.decision.action) == (False, GateAction.BLOCKED_CONFLICT), event
        assert ANYTHING not in [r.text for r in store.list("u")]
        assert ("ADD" if event == "ADD" else "UPDATE", "blocked_conflict", "conflict:m1:medical_safety") in audit(store)
