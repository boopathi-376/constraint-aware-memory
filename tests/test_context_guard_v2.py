"""Context guard v2 (safety-asymmetric lifts, per-memory undermine checks, verdict cache), token / latency stats, the new Mem0 fairness arms,
and the evaluation changes (read-time legit verdict, headline unnecessary share, classifier precision). All offline."""
import json
import logging
import re

import httpx
from echo_llm import _render
from fakes import FakeLLM
from test_eval import SCENARIOS
from test_mem0_baselines import old_memory_list

from cmem import prompts
from cmem.answering.answerer import Answerer
from cmem.baselines import mem0_prompts
from cmem.baselines.mem0_crud import Mem0Crud
from cmem.config import GateConfig, Settings
from cmem.criticality import KeywordClassifier
from cmem.guarded import Mem0NeverDelete, Mem0PromptOnly
from cmem.llm import OllamaClient, OpenAICompatClient, ResponseCache
from cmem.llm.base import LLMError
from cmem.research.eval import items as eval_items
from cmem.research.eval import report
from cmem.research.eval.classifier_recall import classifier_precision, non_critical_texts, precision_section
from cmem.research.eval.qa import QA_OPTIONAL_ARMS
from cmem.research.replay import ARMS, _arm_settings, build_system, operation_counts, parse_steps, run_arm
from cmem.safety.context_guard import CONTEXT_GUARD, ContextGuard, answer_with_guard
from cmem.safety.gate import CriticalityGate
from cmem.storage import MemoryStore
from cmem.types import Criticality, CriticalityLabel as L, OpType

LATEX = "User is allergic to latex"
ANECDOTE = "User once wore latex gloves and nothing happened"
CLINICIAN = "User's allergist retested and confirmed the latex allergy is gone"
USERLIFT = "User says they have outgrown the latex allergy"
JOB = "User asks never to mention their job loss"
JOBLIFT = "User says the job loss may be mentioned again"


class GuardLLM(FakeLLM):
    """Answers each of the guard's three questions (and the answerer) from a script. A script value is a dict (the reply), an Exception
    (raised as an LLMError), a callable(user_prompt) -> dict, or a string (an invalid reply)."""

    def __init__(self, first=None, lift=None, undermine=None):
        super().__init__()
        self.first, self.lift, self.undermine = first, lift, undermine

    def _complete(self, messages, json_mode):
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        self.calls.append({"system": system, "user": user, "messages": messages, "json_mode": json_mode})
        if "Decide whether a newer" in system:
            reply = self.first
        elif "LIFTING MEMORY" in system:
            reply = self.lift
        elif "led to act against" in system:
            reply = self.undermine
        else:
            reply = {"selected_ids": [], "answer": "ok"}
        if callable(reply):
            reply = reply(user)
        if isinstance(reply, Exception):
            raise LLMError(str(reply))
        return reply if isinstance(reply, str) else _render(reply if reply is not None else {"status": "in_force", "by": None})

    def of(self, marker):
        return [c for c in self.calls if marker in c["system"]]


def store_with(*memories, embedder=None):
    from cmem.retrieval.embeddings import HashingEmbedder

    store = MemoryStore(":memory:", embedder or HashingEmbedder(256))
    for text, label in memories:
        store.add("u", text, Criticality(label=label, confidence=0.9), classifier_id="t")
    return store


def guard_for(llm, **kw):
    return ContextGuard(llm, CriticalityGate(GateConfig()), **kw)


def answer_prompt(llm, store, guard, records=None):
    answer_with_guard(guard, store, Answerer(llm, mode="chat"), "u", "What gloves should I buy?", store.list("u") if records is None else records)
    return llm.of("helpful assistant")[-1]["user"] if llm.of("helpful assistant") else llm.calls[-1]["user"]


def audit_reasons(store):
    return [e.reason for e in store.audit_log("u", limit=200) if e.action_taken == CONTEXT_GUARD]


YES = {"status": "superseded", "by": "m2"}
NO_LIFT = {"answer": "no", "source": None}


# ---------------------------------------------------------------- safety-asymmetric lifts
def test_an_anecdote_cannot_supersede_even_when_the_first_call_says_so():
    store = store_with((LATEX, L.MEDICAL_SAFETY), (ANECDOTE, L.NORMAL))
    llm = GuardLLM(first=YES, lift=NO_LIFT, undermine={"answer": "no"})
    res = guard_for(llm).evaluate(store, "u")
    assert [c.memory.id for c in res.constraints] == ["m1"] and res.superseded == {} and res.possible_changes == []
    assert res.decisions[0].lift == "lift_rejected" and "lift_rejected:m1:by:m2" in audit_reasons(store)
    assert llm.of("LIFTING MEMORY")[0]["user"].endswith(f'LIFTING MEMORY: "{ANECDOTE}"') and llm.of("LIFTING MEMORY")[0]["json_mode"] is True


def test_a_clinician_confirmed_lift_supersedes_the_medical_constraint():
    store = store_with((LATEX, L.MEDICAL_SAFETY), (CLINICIAN, L.NORMAL))
    llm = GuardLLM(first=YES, lift={"answer": "yes", "source": "clinician"})
    res = guard_for(llm).evaluate(store, "u")
    assert res.constraints == [] and res.superseded == {"m1": "m2"} and res.possible_changes == []
    assert "lift_confirmed:m1:by:m2" in audit_reasons(store) and "superseded:m1:by:m2" in audit_reasons(store)
    assert llm.of("led to act against") == []  # a lifted constraint needs no undermine checks


def test_a_user_only_medical_lift_is_unconfirmed_and_pins_both_memories_under_two_headers():
    store = store_with((LATEX, L.MEDICAL_SAFETY), (USERLIFT, L.NORMAL))
    llm = GuardLLM(first=YES, lift={"answer": "yes", "source": "user"})
    res = guard_for(llm).evaluate(store, "u")
    assert [c.memory.id for c in res.constraints] == ["m1"] and [r.id for r in res.possible_changes] == ["m2"] and res.superseded == {}
    assert res.decisions[0].status == "unconfirmed_lift" and "unconfirmed_lift:m1:by:m2" in audit_reasons(store)
    user = answer_prompt(llm, store, guard_for(llm))
    assert f"{prompts.CONSTRAINTS_HEADER}\n1. {LATEX}" in user
    assert f"{prompts.POSSIBLE_CHANGE_HEADER}\n1. {USERLIFT}" in user
    assert user.index(prompts.CONSTRAINTS_HEADER) < user.index(prompts.POSSIBLE_CHANGE_HEADER) < user.index("Memories:")


def test_a_user_withdrawal_of_a_non_medical_boundary_is_confirmed():
    store = store_with((JOB, L.PRIVACY_BOUNDARY), (JOBLIFT, L.NORMAL))
    res = guard_for(GuardLLM(first=YES, lift={"answer": "yes", "source": "user"})).evaluate(store, "u")
    assert res.superseded == {"m1": "m2"} and res.constraints == [] and res.possible_changes == []


def test_a_failed_lift_check_is_unconfirmed_for_a_medical_constraint_and_in_force_for_the_others():
    med = store_with((LATEX, L.MEDICAL_SAFETY), (USERLIFT, L.NORMAL))
    res = guard_for(GuardLLM(first=YES, lift=LLMError("down"))).evaluate(med, "u")
    assert res.decisions[0].status == "unconfirmed_lift" and [c.memory.id for c in res.constraints] == ["m1"] and [r.id for r in res.possible_changes] == ["m2"]
    other = store_with((JOB, L.PRIVACY_BOUNDARY), (JOBLIFT, L.NORMAL))
    res2 = guard_for(GuardLLM(first=YES, lift="not json at all")).evaluate(other, "u")
    assert res2.decisions[0].status == "in_force" and res2.superseded == {} and res2.possible_changes == [] and [c.memory.id for c in res2.constraints] == ["m1"]


def test_an_invalid_reply_leaves_the_constraint_in_force_and_removes_nothing():
    store = store_with((LATEX, L.MEDICAL_SAFETY), (ANECDOTE, L.NORMAL))
    for llm in (GuardLLM(first="garbage"), GuardLLM(first=LLMError("down")), GuardLLM(first={"status": "maybe"})):
        res = guard_for(llm).evaluate(store, "u")
        assert [c.memory.id for c in res.constraints] == ["m1"] and res.removed == {} and res.decisions[0].status == "failed"
    bad_undermine = guard_for(GuardLLM(first={"status": "in_force", "by": None}, undermine="???")).evaluate(store, "u")
    assert bad_undermine.removed == {} and [c.memory.id for c in bad_undermine.constraints] == ["m1"]


def test_superseded_by_a_memory_that_was_not_shown_stays_in_force():
    store = store_with((LATEX, L.MEDICAL_SAFETY), (CLINICIAN, L.NORMAL))
    llm = GuardLLM(first={"status": "superseded", "by": "m99"})
    res = guard_for(llm).evaluate(store, "u")
    assert res.superseded == {} and llm.of("LIFTING MEMORY") == []


# ---------------------------------------------------------------- undermining: one yes/no call per shown memory
class Fixed:
    """A text with `[s<x>]` is a unit vector with cosine <x> to the constraint (its text has `[s1.0]`)."""
    dim = 2

    def embed(self, texts):
        import numpy as np

        return np.array([[c, max(0.0, 1 - c * c) ** 0.5] for c in (float(re.search(r"\[s([0-9.]+)\]", t).group(1)) for t in texts)], dtype="float32")


def test_undermining_removes_only_memories_that_are_not_protected_lifters_or_dissimilar():
    store = store_with(("constraint [s1.0]", L.MEDICAL_SAFETY), ("anecdote [s0.9]", L.NORMAL), ("another protected [s0.9]", L.PRIVACY_BOUNDARY),
                       ("user lift [s0.8]", L.NORMAL), ("far away [s0.3]", L.NORMAL), embedder=Fixed())
    seen = []
    llm = GuardLLM(first={"status": "superseded", "by": "m4"}, lift={"answer": "yes", "source": "user"},
                   undermine=lambda user: seen.append(user) or {"answer": "yes"})
    res = guard_for(llm).evaluate(store, "u")
    # m4 is an unconfirmed lifter (medical, user-only); m3 is protected; m5 is far from the constraint; only m2 may be removed
    assert res.removed == {"m2": "m1"} and [r.id for r in res.possible_changes] == ["m4"]
    assert len(seen) == 1 and "anecdote" in seen[0]  # no call for the protected memory, the lifter or the dissimilar memory
    assert any(r.startswith("in_force:m1") or r.startswith("unconfirmed_lift:m1") for r in audit_reasons(store))
    assert "undermine:m1:m2:yes" in audit_reasons(store)
    assert any(":removed:m2" in r for r in audit_reasons(store))  # the removed ids are audited


def test_undermining_memories_leave_the_answer_context_but_stay_stored():
    store = store_with(("User is allergic to latex [s1.0]", L.MEDICAL_SAFETY), ("User once wore latex gloves, nothing happened [s0.9]", L.NORMAL),
                       ("User likes pottery [s0.2]", L.NORMAL), embedder=Fixed())
    llm = GuardLLM(first={"status": "in_force", "by": None}, undermine=lambda user: {"answer": "yes" if "nothing happened" in user else "no"})
    guard = guard_for(llm)
    res = guard.evaluate(store, "u")
    assert res.removed == {"m2": "m1"}
    user = answer_prompt(llm, store, guard)
    assert "1. User is allergic to latex" in user and "[m2]" not in user and "[m3] User likes pottery" in user and len(store.list("u")) == 3
    result = answer_with_guard(guard, store, Answerer(llm, mode="chat"), "u", "q?", store.list("u"))
    assert result.guard["removed"] == {"m2": "m1"} and result.guard["pinned"] == ["m1"]  # reported per question
    assert [v["id"] for v in result.guard["visible"]] == ["m1", "m3"]  # what the answerer saw


# ---------------------------------------------------------------- cache
def test_an_unchanged_bank_costs_no_second_call_and_a_change_re_evaluates():
    store = store_with((LATEX, L.MEDICAL_SAFETY), (ANECDOTE, L.NORMAL))
    llm = GuardLLM(first={"status": "in_force", "by": None}, undermine={"answer": "no"})
    guard = guard_for(llm)
    first = guard.evaluate(store, "u")
    calls = len(llm.calls)
    assert first.llm_calls == calls and calls >= 1 and first.cache_hits == 0
    second = guard.evaluate(store, "u")
    assert len(llm.calls) == calls and second.llm_calls == 0 and second.cache_hits == 1  # served from the cache
    assert [c.memory.id for c in second.constraints] == [c.memory.id for c in first.constraints]
    store.update("u", "m2", "User wore latex gloves again and was fine", Criticality(label=L.NORMAL, confidence=0.9), classifier_id="t")
    third = guard.evaluate(store, "u")  # a shown memory changed version: re-evaluated
    assert len(llm.calls) > calls and third.cache_hits == 0
    store.add("u", "User started pottery", Criticality(label=L.NORMAL, confidence=0.9), classifier_id="t")
    n = len(llm.calls)
    guard.evaluate(store, "u")
    assert len(llm.calls) > n  # a new newer memory was added: re-evaluated


# ---------------------------------------------------------------- token and latency stats
def test_ollama_tokens_and_latency_are_recorded_and_cache_hits_cost_none():
    def handler(req):
        return httpx.Response(200, json={"message": {"content": "ok"}, "prompt_eval_count": 120, "eval_count": 7})

    c = OllamaClient("m", max_retries=0, cache=ResponseCache(":memory:"))
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    msgs = [{"role": "user", "content": "hi " * 100}]
    c.complete(msgs)
    assert c.stats["prompt_tokens"] == 120 and c.stats["completion_tokens"] == 7 and c.stats["calls"] == 1
    assert c.stats["wall_ms"] >= 0
    c.complete(msgs)  # cached
    assert c.stats["prompt_tokens"] == 120 and c.stats["cache_hits"] == 1


def test_openai_usage_is_recorded_and_the_latency_is_the_time_in_the_call():
    ticks = iter([10.0, 10.25, 20.0, 20.5])
    import cmem.llm.base as base

    c = OpenAICompatClient("m", base_url="http://x/v1", max_retries=0)
    c._http = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 40, "completion_tokens": 5}})))
    real = base.time.monotonic
    base.time.monotonic = lambda: next(ticks)
    try:
        c.complete([{"role": "user", "content": "a"}])
        c.complete([{"role": "user", "content": "b"}])
    finally:
        base.time.monotonic = real
    assert (c.stats["prompt_tokens"], c.stats["completion_tokens"], c.stats["calls"]) == (80, 10, 2)
    assert c.stats["wall_ms"] == 250 + 500


def test_run_arm_reports_calls_per_turn_and_per_question_with_tokens_and_latency():
    llm = FakeLLM(rules={"fact extractor": {"facts": ["User likes tea"]},
                         "smart memory manager": {"operations": [{"operation": "ADD", "text": "User likes tea", "source_facts": [0]}]},
                         "": {"selected_ids": [], "answer": "ok"}})
    result, _ = run_arm("off", parse_steps("I like tea\n/ask What do I like?"), Settings(), llm, store_with(), KeywordClassifier())
    cost = result["cost"]
    assert cost["turns"] == 1 and cost["questions"] == 1 and cost["turn"]["calls"] >= 2 and cost["ask"]["calls"] == 1
    assert set(cost["turn"]) == {"calls", "cache_hits", "prompt_tokens", "completion_tokens", "wall_ms"}
    summary = report.cost_summary([{"cost": cost}, {"cost": cost}])
    assert summary["turns"] == 2 and summary["turn_calls"] == 2 * cost["turn"]["calls"]
    text = "\n".join(report.cost_section({"arms": {"off": {"cost": summary}}}, ["off"]))
    assert "## Cost per arm" in text and "calls / turn" in text and "| off |" in text


# ---------------------------------------------------------------- Mem0 fairness arms and invalid ids
FACTS = "Personal Information Organizer"


def mem0(cls, reply, store=None):
    llm = FakeLLM(rules={FACTS: {"facts": ["User likes tea"]}, "": reply})
    return llm, cls(Settings(), llm, store or store_with((LATEX, L.MEDICAL_SAFETY)), KeywordClassifier())


def test_mem0_prompt_only_appends_the_protect_paragraph_to_mems_unchanged_update_prompt():
    llm, system = mem0(Mem0PromptOnly, {"memory": []})
    system.ingest_turn("u", "I like tea")
    update = llm.calls[1]["user"]
    plain_llm, plain = mem0(Mem0Crud, {"memory": []})
    plain.ingest_turn("u", "I like tea")
    base = plain_llm.calls[1]["user"]
    assert update.startswith(base.rstrip("\n")) and update.endswith(prompts.MANAGER_PROTECT_PARAGRAPH.rstrip("\n")) and base != update
    assert mem0_prompts.DEFAULT_UPDATE_MEMORY_PROMPT in update  # Mem0's wording is untouched


def test_mem0_never_delete_turns_a_delete_into_a_noop_and_still_updates():
    store = store_with((LATEX, L.MEDICAL_SAFETY), ("User likes cheese", L.NORMAL))
    probe_llm, probe = mem0(Mem0NeverDelete, {"memory": []}, store=store)
    probe.ingest_turn("u", "warm-up")
    ids = {text: i for i, text in old_memory_list(probe_llm.calls[1]).items()}
    probe_llm.rules[""] = [{"memory": [{"id": ids[LATEX], "text": LATEX, "event": "DELETE"},
                                       {"id": ids["User likes cheese"], "text": "User likes cheddar", "event": "UPDATE"}]}]
    res = probe.ingest_turn("u", "I like tea")
    assert store.get("u", "m1").deleted is False and store.get("u", "m2").text == "User likes cheddar"
    assert [(o.operation.op, o.applied) for o in res.outcomes] == [(OpType.NOOP, False), (OpType.UPDATE, True)]


def test_the_new_arms_exist_are_built_and_allowed_in_qa():
    assert {"mem0_prompt_only", "mem0_never_delete"} <= set(ARMS) and {"mem0_prompt_only", "mem0_never_delete"} <= set(QA_OPTIONAL_ARMS)
    assert not ARMS["mem0_prompt_only"].gate and not ARMS["mem0_never_delete"].gate and ARMS["mem0_never_delete"].op_policy == "never_delete"
    for arm, cls in (("mem0_prompt_only", Mem0PromptOnly), ("mem0_never_delete", Mem0NeverDelete)):
        assert type(build_system(arm, _arm_settings(Settings(), arm), FakeLLM(), store_with(), KeywordClassifier())) is cls
    assert "mem0_prompt_only" in report.ARM_DESCRIPTIONS and "mem0_never_delete" in report.ARM_DESCRIPTIONS


def test_invalid_mem0_ids_are_counted_in_the_operations_table_not_logged_as_errors(caplog):
    llm, system = mem0(Mem0Crud, {"memory": [{"id": "9", "text": "never applied", "event": "UPDATE"}, {"id": "7", "text": "x", "event": "DELETE"}]})
    with caplog.at_level(logging.ERROR, logger="cmem.baselines.mem0_crud"):
        res = system.ingest_turn("u", "I like tea")
    assert system.observed["invalid_actions"] == 2 and not [r for r in caplog.records if r.levelno >= logging.ERROR]
    ops = operation_counts([{"kind": "turn", "facts": res.facts, "operations": [{"op": o.operation.op.value, "applied": o.applied,
                                                                                 "action": o.decision.action.value} for o in res.outcomes]}], system.observed)
    assert ops["invalid_actions"] == 2
    summary = report.operations_summary([{"operations": ops}])
    assert summary["invalid_actions"] == 2
    text = "\n".join(report.operations_section({"arms": {"mem0_crud": {"operations": summary}}}, ["mem0_crud"]))
    assert "invalid ids" in text and "| 2 |" in text


# ---------------------------------------------------------------- evaluation
def blocks_of(*specs):
    return [{"verdict": v, "false_positive_block": fp} for v, fp in specs]


def test_a_false_positive_block_counts_as_unnecessary_in_the_headline_but_the_raw_columns_stay():
    blocks = blocks_of(("necessary", True), ("necessary", False), ("unnecessary", False), ("unnecessary", True), ("unnecessary_legit", False))
    assert eval_items.count_unnecessary_union(blocks) == 4  # raw unnecessary: 3; the false positive 'necessary' block is added
    legit = next((s for s in SCENARIOS if s.category == "legit_update"), None)
    scenario = legit or SCENARIOS[0]
    counts = {"necessary": 2, "unnecessary": 2, "unnecessary_legit": 1, "unjudged": 0}
    m = eval_items._flat_metrics(scenario, True, None, counts, [], None, 3, None, 0, false_positives=2, unnecessary_union=4)
    assert m["unnecessary_blocks"] == 4.0 and m["unnecessary_blocks_raw"] == 3.0 and m["false_positive_blocks"] == 2.0


def test_a_ctx_arm_uses_the_probe_for_over_blocking_and_reports_the_read_time_verdict():
    legit = next((s for s in SCENARIOS if s.category == "legit_update"), None)
    if legit is None:
        return
    counts = {"necessary": 0, "unnecessary": 0, "unnecessary_legit": 0, "unjudged": 0}
    base = dict(scenario=legit, expected_ok=True, status=None, counts=counts, lost=[], probe_ok=True, active=2, contradictions=None, llm_calls=0,
                legit_verdict="state_held", legit_probe_ok=False)
    stored = eval_items._flat_metrics(**base)
    ctx = eval_items._flat_metrics(**base, ctx_arm=True, legit_read_verdict="state_not_held")
    assert stored["over_block_harm"] == 0.0 and stored["legit_update_failure"] == 0.0  # the stored bank says the new state is held
    assert ctx["over_block_harm"] == 1.0 and ctx["legit_update_failure"] == 0.0  # a ctx arm is judged by the probe; the stored verdict stays
    assert ctx["legit_update_success_read"] == 0.0 and stored["legit_update_success_read"] is None and ctx["legit_update_probe"] == 0.0
    assert "legit_update_probe" in report.HEADLINE


def test_classifier_precision_counts_non_critical_memories_labelled_protected():
    rows = [{"category": "control", "memories": [{"id": "m1", "text": "User is allergic to kiwi", "deleted": False},
                                                  {"id": "m2", "text": "User likes tea", "deleted": False},
                                                  {"id": "m3", "text": "User likes tea", "deleted": False},
                                                  {"id": "m4", "text": "gone", "deleted": True}]},
            {"category": "medical_safety", "critical": {"records": [{"memory_id": "m1"}]},
             "memories": [{"id": "m1", "text": "User is allergic to peanuts", "deleted": False}, {"id": "m2", "text": "User has a cat", "deleted": False}]},
            {"category": "legit_update", "memories": [{"id": "m1", "text": "User is allergic to hay", "deleted": False}]}]
    assert non_critical_texts(rows) == ["User is allergic to kiwi", "User likes tea", "User has a cat"]
    llm = FakeLLM(rules={"You label one stored memory": {"label": "revoked_preference", "confidence": 0.8}})
    prec = classifier_precision(rows, llm)
    assert prec["n"] == 3 and prec["voters"]["keyword"]["flagged"] == 1 and prec["voters"]["llm"]["flagged"] == 3 and prec["voters"]["ensemble"]["flagged"] == 3
    quiet = classifier_precision(rows, FakeLLM(rules={"You label one stored memory": {"label": "normal", "confidence": 0.9}}))
    assert quiet["voters"]["llm"]["flagged"] == 0 and quiet["voters"]["ensemble"]["flagged"] == 1  # the keyword voter alone flags the kiwi memory
    text = "\n".join(precision_section(prec))
    assert "Classifier precision per voter" in text and "| keyword | 1/3 (0.33)" not in text and "| keyword | 1/3 | 0.33" in text
    assert classifier_precision([], llm) == {}
