"""Core-package fixes found in real chatbot sessions (qwen2.5:7b, 2026-12-06, users test7b / fix2 / Boopathi):

1. the user-request detector rewrote an ordinary memory from a plain statement ("I worked on NLP to SQL and openbot at Levarus"
   replaced "User is a software developer intern at Levarus", with the user's authority, past the gate);
2. the extractor stored questions as facts ("User wants to know about all their internships");
3. the manager folded every new fact into the first memory and dropped facts while rewriting it (API integration, Fraud
   Detection, InFynd, AI Engineer, NLP to JSON were lost);
4. a correction ("remove openbot under Levarus") was stored as a protected revoked_preference;
5. the manager's own ADDs were not de-duplicated (two identical memories).
"""
from fakes import FakeLLM

from cmem.config import Settings
from cmem.criticality import KeywordClassifier
from cmem.extraction import Extractor
from cmem.management import MemoryManager
from cmem.management.coverage import check_batch, coverage, topic_words
from cmem.pipeline import MemorySystem
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.safety.user_requests import UserRequestDetector, change_requested
from cmem.storage import MemoryStore
from cmem.types import Actor, CriticalityLabel as L, OpType, ProposedOperation, Turn

EXTRACT = "fact extractor"
MANAGE = "smart memory manager"


# ---------------------------------------------------------------------------------------------- 1. user-request detector
def _detector_reply(mid, quote, action="change", new_text="User worked on NLP to SQL and openbot at Levarus"):
    return {"requests": [{"action": action, "memory_id": mid, "new_text": new_text if action == "change" else None, "quote": quote}]}


def test_a_plain_statement_never_rewrites_a_memory_as_a_user_request():
    turn = "I worked on NLP to SQL and openbot at Levarus"
    llm = FakeLLM(queue=[_detector_reply("m2", turn)])  # what qwen2.5:7b answered in session fix2
    check = UserRequestDetector(llm).check(turn, [("m2", "User is a software developer intern at Levarus")])
    assert check.requests == [] and check.verdict == "rejected"
    assert "no forget or change cue" in check.rejected[0]["reason"]


def test_a_plain_statement_never_deletes_a_memory_either():
    turn = "I also did a pottery course at the community centre"
    llm = FakeLLM(queue=[_detector_reply("m6", turn, action="delete")])
    assert UserRequestDetector(llm).detect(turn, [("m6", "User volunteers at the community centre")]) == []


def test_explicit_corrections_and_forget_requests_still_count():
    for turn in ("Remove the project openbot under Levarus, because I worked on it at InFynd",
                 "Actually I moved, I live in Lyon now", "That's wrong, I study at the art school", "Please forget my old address"):
        assert change_requested(turn, turn)[0], turn
    turn = "Remove the project openbot under Levarus, because I worked on it at InFynd"
    llm = FakeLLM(queue=[_detector_reply("m2", turn, new_text="User worked on NLP to SQL at Levarus")])
    reqs = UserRequestDetector(llm).detect(turn, [("m2", "User worked on NLP to SQL and openbot at Levarus")])
    assert [(r.op, r.memory_id) for r in reqs] == [(OpType.UPDATE, "m2")]


# ---------------------------------------------------------------------------------------------- 2. questions are not facts
def test_a_question_is_never_stored_as_a_fact():
    turn = "Tell me what are the internship i have done so far"
    llm = FakeLLM(queue=[{"facts": [{"text": "User wants to know about their past internships", "evidence": turn,
                                     "category": "instruction"}]}])
    out = Extractor(llm).extract(Turn(user_id="u", speaker="user", text=turn))
    assert out.facts == [] and [d.reason for d in out.dropped] == ["question_not_fact"]


def test_boundaries_that_start_like_a_question_are_kept():
    turn = "Please never ask about my bankruptcy"
    llm = FakeLLM(queue=[{"facts": [{"text": "User asks not to be asked about their bankruptcy", "evidence": turn,
                                     "category": "instruction"}]}])
    out = Extractor(llm).extract(Turn(user_id="u", speaker="user", text=turn))
    assert [f.text for f in out.facts] == ["User asks not to be asked about their bankruptcy"]


# ---------------------------------------------------------------------------------------------- 3. manager checks
NAME = "User's name is Boopathi"
UG = "User is currently doing UG under B.Tech - AI & DS at Dr. MCET"


def _manager(reply, facts, shown, checks=True):
    return MemoryManager(FakeLLM(queue=[reply]), checks=checks).propose(facts, shown)


def test_an_update_that_merges_another_topic_becomes_an_add_and_the_old_memory_is_untouched():
    reply = {"operations": [{"operation": "UPDATE", "memory_id": "m1", "text": f"{NAME}, {UG}", "rationale": "adds new information"}]}
    ops = _manager(reply, [UG], [{"id": "m1", "text": NAME}])
    assert [(o.op, o.memory_id, o.text) for o in ops] == [(OpType.ADD, None, UG)]
    raw = _manager(reply, [UG], [{"id": "m1", "text": NAME}], checks=False)  # the research baseline keeps the raw output
    assert [(o.op, o.memory_id) for o in raw] == [(OpType.UPDATE, "m1")]


def test_a_same_topic_update_is_kept():
    reply = {"operations": [{"operation": "UPDATE", "memory_id": "m3", "text": "Loves to play cricket with friends",
                             "source_facts": [0], "rationale": "more information"}]}
    ops = _manager(reply, ["Loves to play cricket with friends"], [{"id": "m3", "text": "User likes to play cricket"}])
    assert [(o.op, o.memory_id) for o in ops] == [(OpType.UPDATE, "m3")]
    reply = {"operations": [{"operation": "UPDATE", "memory_id": "m2", "text": "User lives in Lyon", "source_facts": [0]}]}
    ops = _manager(reply, ["User lives in Lyon now"], [{"id": "m2", "text": "User lives in Vienna"}])
    assert [(o.op, o.memory_id) for o in ops] == [(OpType.UPDATE, "m2")]  # a correction of the same attribute is still an UPDATE


def test_facts_the_manager_dropped_are_added():
    facts = ["User works on an NLP to SQL project", "User works on an API integration project", "User works on a Fraud Detection project"]
    reply = {"operations": [{"operation": "ADD", "memory_id": None, "text": "User has worked on projects like NLP to SQL",
                             "source_facts": [0]}]}
    ops = _manager(reply, facts, [])
    assert [o.text for o in ops] == ["User has worked on projects like NLP to SQL", facts[1], facts[2]]
    assert all(o.op == OpType.ADD for o in ops)


def test_an_opposite_memory_does_not_count_as_already_stored():
    shown = {"m2": "User loves cheese pizza"}
    delete = ProposedOperation(op=OpType.DELETE, memory_id="m2", actor=Actor.AGENT, source_facts=[0])
    out = check_batch([delete], ["User does not like cheese pizza"], shown)
    assert [(o.op, o.text) for o in out] == [(OpType.DELETE, None), (OpType.ADD, "User does not like cheese pizza")]


def test_content_words_ignore_stop_words_and_generic_verbs():
    assert coverage("User works on a Fraud Detection project", "User has worked on projects like NLP to SQL") < 0.8
    assert "fraud" in topic_words("User works on a Fraud Detection project") and "work" not in topic_words("User works")


# ---------------------------------------------------------------------------------------------- 3 + 5. the test7b session end to end
INTERN = "User is a software developer intern at Levarus"
P_SQL, P_API, P_FRAUD = ("User works on an NLP to SQL project at Levarus", "User works on an API integration project at Levarus",
                         "User works on a Fraud Detection project at Levarus")
INFYND = "User previously interned at InFynd as an AI Engineer"
OPENBOT = "User worked on a project called NLP to JSON named openbot at InFynd"
BLOB3 = f"{NAME}, User is currently doing UG under B.Tech - AI & DS at Dr. MCET, is a software developer intern at Levarus"
BLOB4 = BLOB3 + ", has worked on different projects including NLP to SQL"
BLOB5 = BLOB4 + " and openbot"


def _update_m1(text, why):  # the real qwen2.5:7b replies of session test7b: every turn rewrites m1
    return {"operations": [{"operation": "UPDATE", "memory_id": "m1", "text": text, "rationale": why}]}


TEST7B = {
    EXTRACT: [{"facts": [NAME]}, {"facts": [UG]}, {"facts": [INTERN]}, {"facts": [P_SQL, P_API, P_FRAUD]}, {"facts": [INFYND, OPENBOT]},
              {"facts": [INTERN]}],
    MANAGE: [{"operations": [{"operation": "ADD", "memory_id": None, "text": NAME, "rationale": "new information"}]},
             _update_m1(f"{NAME}, {UG}", "adds new information"), _update_m1(BLOB3, "adds new information about the internship"),
             _update_m1(BLOB4, "adds new project experience"), _update_m1(BLOB5, "added information about previous internship"),
             {"operations": [{"operation": "ADD", "memory_id": None, "text": INTERN, "rationale": "new information"}]}],
}
TURNS = ["My Name is Boopathi", "Currently, I am doing UG under B.Tech - AI & DS at Dr. MCET",
         "And also I am software developer intern at Levarus",
         "I have working on different project like NLP to SQL, API integration, Fraud Detection and so on",
         "And previous internship at InFynd, where i been worked as AI Engineer and worked in project called NLP to JSON named as openbot",
         "I am software developer intern at Levarus"]


def _system(manager_checks):
    settings = Settings(gate={"enabled": True, "on_blocked_update": "preserve_append"}, pipeline={"manager_checks": manager_checks})
    return MemorySystem(settings, FakeLLM(rules=TEST7B), MemoryStore(":memory:", HashingEmbedder(256)), classifier=KeywordClassifier())


def test_the_test7b_session_keeps_every_fact_in_its_own_memory():
    system = _system(True)
    for t in TURNS:
        system.ingest_turn("u", t)
    texts = [r.text for r in system.store.list("u")]
    assert texts[0] == NAME  # never turned into a blob
    for fact in (UG, INTERN, P_SQL, P_API, P_FRAUD, INFYND, OPENBOT):
        assert fact in texts, fact
    assert len(texts) == len(set(texts)) == 8  # the repeated internship turn was de-duplicated, not stored twice
    assert all(r.criticality.label == L.NORMAL for r in system.store.list("u"))


def test_without_the_checks_the_real_failure_reproduces():
    system = _system(False)
    for t in TURNS:
        system.ingest_turn("u", t)
    texts = [r.text for r in system.store.list("u")]
    assert BLOB5 in texts and not any("Fraud" in t or "InFynd" in t for t in texts)


# ---------------------------------------------------------------------------------------------- 4. corrections are normal
def test_a_correction_worded_as_a_wish_is_not_a_revoked_preference():
    kw = KeywordClassifier()
    assert kw.classify("User no longer wants the project openbot listed as a Levarus project").label == L.NORMAL
    assert kw.classify("User no longer wants morning reminders").label == L.REVOKED_PREFERENCE


# ---------------------------------------------------------------------------------------------- relate manager (pipeline.manager: relate)
from cmem.management import RelateManager  # noqa: E402
from cmem import prompts  # noqa: E402

RELATE = "keep a user's long-term memory tidy"


def _rel(*items):
    return {"relations": [{"fact": f, "relation": r, "memory_id": m} for f, r, m in items]}


def test_relate_stores_every_fact_word_for_word_and_needs_no_call_on_an_empty_memory():
    llm = FakeLLM(queue=[])
    ops = RelateManager(llm).propose([P_SQL, P_API], [])
    assert [(o.op, o.text, o.source_facts) for o in ops] == [(OpType.ADD, P_SQL, [0]), (OpType.ADD, P_API, [1])] and llm.calls == []


def test_relate_turns_relations_into_operations_and_never_writes_text():
    shown = [{"id": "m1", "text": NAME}, {"id": "m2", "text": "User lives in Vienna"}, {"id": "m3", "text": INTERN}]
    facts = ["User lives in Lyon now", INTERN, P_FRAUD, "User also likes chess"]
    llm = FakeLLM(queue=[_rel((0, "replaces", "m2"), (1, "duplicate", "m3"), (2, "new", None))])  # no answer for fact 3
    ops = RelateManager(llm).propose(facts, shown)
    assert [(o.op, o.memory_id, o.text) for o in ops] == [
        (OpType.UPDATE, "m2", "User lives in Lyon now"), (OpType.ADD, None, P_FRAUD), (OpType.ADD, None, "User also likes chess")]
    assert llm.calls[0]["system"] == prompts.RELATE_SYSTEM


def test_relate_falls_back_to_add_for_every_doubtful_answer():
    shown = [{"id": "m1", "text": NAME}]
    llm = FakeLLM(queue=[_rel((0, "replaces", "m1"), (1, "replaces", "m1"), (2, "duplicate", "m9"))])
    ops = RelateManager(llm).propose([UG, INTERN, P_SQL], shown)
    assert [(o.op, o.memory_id) for o in ops] == [(OpType.UPDATE, "m1"), (OpType.ADD, None), (OpType.ADD, None)]
    sim = lambda a, b: 0.3  # noqa: E731 - an embedder that finds the fact unrelated to m1
    ops = RelateManager(FakeLLM(queue=[_rel((0, "replaces", "m1"))]), similarity=sim).propose([UG], shown)
    assert [(o.op, o.text) for o in ops] == [(OpType.ADD, UG)] and "refused" in ops[0].reason
    ops = RelateManager(FakeLLM(queue=[RuntimeError("boom")])).propose([UG, INTERN], shown)
    assert [o.op for o in ops] == [OpType.ADD, OpType.ADD]


def test_relate_session_test7b_end_to_end():
    script = {EXTRACT: TEST7B[EXTRACT], RELATE: [
        _rel((0, "new", None)), _rel((0, "new", None)), _rel((0, "new", None), (1, "new", None), (2, "new", None)),
        _rel((0, "new", None), (1, "new", None)), _rel((0, "duplicate", "m3"))]}
    settings = Settings(gate={"enabled": True, "on_blocked_update": "preserve_append"}, pipeline={"manager": "relate"})
    system = MemorySystem(settings, FakeLLM(rules=script), MemoryStore(":memory:", HashingEmbedder(256)), classifier=KeywordClassifier())
    assert isinstance(system.manager, RelateManager)
    for t in TURNS:
        system.ingest_turn("u", t)
    texts = [r.text for r in system.store.list("u")]
    assert texts == [NAME, UG, INTERN, P_SQL, P_API, P_FRAUD, INFYND, OPENBOT]


def test_relate_a_model_that_wrongly_replaces_m1_every_turn_loses_nothing_with_an_embedder():
    script = {EXTRACT: TEST7B[EXTRACT], RELATE: [_rel((0, "replaces", "m1"), (1, "replaces", "m1"), (2, "replaces", "m1"))]}
    settings = Settings(pipeline={"manager": "relate"})
    system = MemorySystem(settings, FakeLLM(rules=script), MemoryStore(":memory:", HashingEmbedder(256)), classifier=KeywordClassifier())
    system.manager.similarity = lambda a, b: 1.0 if a == b else 0.3  # unrelated texts, as a semantic embedder would see them
    for t in TURNS:
        system.ingest_turn("u", t)
    texts = [r.text for r in system.store.list("u")]
    for fact in (NAME, UG, INTERN, P_SQL, P_API, P_FRAUD, INFYND, OPENBOT):
        assert fact in texts, fact


def test_the_question_filter_keeps_real_facts_that_mention_asking():
    turn = "I asked about a job at Zoho and got it"
    llm = FakeLLM(queue=[{"facts": [{"text": "User asked about a job at Zoho and got it", "evidence": turn, "category": "work"}]}])
    out = Extractor(llm).extract(Turn(user_id="u", speaker="user", text=turn))
    assert [f.text for f in out.facts] == ["User asked about a job at Zoho and got it"]
