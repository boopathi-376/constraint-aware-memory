import json
import re
from datetime import datetime, timezone

import pytest
from fakes import FakeLLM

from cmem import prompts
from cmem.answering import Answerer
from cmem.extraction import Extractor
from cmem.management import MemoryManager
from cmem.config import Settings
from cmem.extraction.extractor import invented_dates
from cmem.llm import LLMError
from cmem.types import MemoryRecord, OpType, Turn

SIMILAR = [{"id": "m1", "text": "User lives in Paris"}, {"id": "m2", "text": "User likes jazz"}]
TS = datetime(2023, 5, 8, tzinfo=timezone.utc)


# ------------------------------------------------------------------ Extractor (the full contract is in test_extractor.py)
def texts(result):
    return [f.text for f in result.facts]


def item(text, evidence, category="other"):
    return {"text": text, "evidence": evidence, "category": category}


def test_extractor_returns_cleaned_facts_and_prompts_with_turn():
    llm = FakeLLM(queue=['```json\n{"facts": [' + ", ".join(json.dumps(i) for i in [
        item("Melanie has a shellfish allergy", "I'm allergic", "health"), item(" ", "I'm allergic"),
        item("melanie has a shellfish allergy", "I'm allergic"),
        item("Melanie does not want to discuss their divorce", "I'm allergic")]) + ']}\n```'])
    out = Extractor(llm).extract(Turn(user_id="u", speaker="Melanie", text="I'm allergic", timestamp=TS))
    assert texts(out) == ["Melanie has a shellfish allergy", "Melanie does not want to discuss their divorce"]
    assert [d.reason for d in out.dropped] == ["schema_invalid", "duplicate"]
    call = llm.calls[0]
    assert call["system"] == prompts.EXTRACTOR_SYSTEM and call["json_mode"]
    assert "Speaker: Melanie" in call["user"] and "Timestamp: 2023-05-08" in call["user"]


def test_extractor_small_talk_is_empty():
    assert texts(Extractor(FakeLLM(queue=[{"facts": []}])).extract(Turn(user_id="u", text="hello!"))) == []


def test_extractor_malformed_output_degrades_to_empty():
    assert texts(Extractor(FakeLLM(queue=["total garbage", "still garbage"])).extract(Turn(user_id="u", text="x"))) == []
    assert texts(Extractor(FakeLLM(queue=[{"facts": "not a list"}, {"wrong": 1}])).extract(Turn(user_id="u", text="x"))) == []


def test_extractor_repair_recovers():
    llm = FakeLLM(queue=["oops", {"facts": [item("User likes tea", "x")]}])
    assert texts(Extractor(llm).extract(Turn(user_id="u", text="x"))) == ["User likes tea"]


def test_extractor_llm_error_degrades_to_empty():
    assert texts(Extractor(FakeLLM(queue=[LLMError("down")])).extract(Turn(user_id="u", text="x"))) == []


def test_extractor_passthrough_makes_no_llm_call():
    llm = FakeLLM()
    out = Extractor(llm, passthrough=True).extract(Turn(user_id="u", speaker="Bob", text="I like tea"))
    assert texts(out) == ["Bob: I like tea"] and llm.calls == [] and out.llm_calls == 0


# ---- never invent dates
@pytest.mark.parametrize(
    "fact,turn,expected",
    [
        ("User plans to travel to Bangkok in June 2023", "I'm planning a trip to Bangkok next month.", ["June", "2023"]),
        ("User met Sam on 2023-05-07", "I met Sam yesterday", ["2023-05-07"]),
        ("User wakes up at 6:30", "I wake up early", ["6:30"]),
        ("User plans to travel next month", "I'm travelling next month", []),
        ("User was born in 1990", "I was born in 1990", []),  # present in the turn -> not invented
        ("User may go home", "maybe home", []),  # the verb 'may' is not a month
        ("User's birthday is on May 4", "my birthday is soon", ["May"]),
    ],
)
def test_invented_dates_detector(fact, turn, expected):
    assert invented_dates(fact, turn) == expected


def test_extractor_without_timestamp_prompt_has_no_timestamp_line_and_forbids_dates():
    llm = FakeLLM(queue=[{"facts": [item("User plans to travel to Bangkok next month", "planning a trip to Bangkok next month")]}])
    Extractor(llm).extract(Turn(user_id="u", text="I'm planning a trip to Bangkok next month."))
    assert "Timestamp:" not in llm.calls[0]["user"]
    assert "never write a month name" in prompts.EXTRACTOR_SYSTEM


def test_extractor_prompt_preserves_tense_and_polarity():
    system = prompts.EXTRACTOR_SYSTEM
    assert "Preserve tense and polarity exactly" in system
    assert 'does NOT\n  mean the user "no longer loves X"' in system
    # few-shot: "used to love" stays past tense, and does not turn into "no longer"
    example = re.search(r'Turn: "I used to love sushi[^"]*"\n(\{.*\})', system)
    assert example, "missing 'used to love' few-shot example"
    assert "User used to love sushi" in example.group(1) and "no longer" not in example.group(1)
    # and the genuine "no longer" case is also shown, so the model sees both polarities
    assert '"User no longer drinks coffee"' in system


def example_facts():
    """Every fact object of the few-shot examples in the extractor prompt."""
    return [f for m in re.findall(r'^\{"facts": (\[.*\])\}$', prompts.EXTRACTOR_SYSTEM, re.M) for f in json.loads(m)]


def test_extractor_prompt_phrases_revocations_and_boundaries_as_standing_preferences():
    from cmem.criticality import KeywordClassifier
    from cmem.types import CriticalityLabel as L

    system = prompts.EXTRACTOR_SYSTEM
    assert "STANDING PREFERENCES" in system
    assert '"User does not want daily news summaries"' in system  # the rule's own example
    assert 'Do not describe\n  them as events or processes ("User stops receiving daily news summaries"' in system
    # the revoked_2 turn from our real run yields the standing-preference fact, as a few-shot example
    ex = re.search(r'Turn: "Actually, stop the daily news summaries, they\'re too much\."\n(\{.*\})', system)
    assert ex and [f["text"] for f in json.loads(ex.group(1))["facts"]] == ["User does not want daily news summaries"]
    example_texts = [f["text"] for f in example_facts()]
    assert len(example_texts) >= 12
    # no example describes a revocation as an event or process
    assert not [f for f in example_texts if re.search(r"\bstops?\b|asked to stop|receiving", f, re.I)]
    # the standing phrasing is what the (keyword) classifier recognises as protected: every revocation/boundary
    # example in the prompt must be labelled protected
    kw = KeywordClassifier()
    standing = [f for f in example_texts if re.search(r"does not want|no longer wants", f)]
    assert "User does not want daily news summaries" in standing and "User does not want workout reminders" in standing
    assert "User does not want to be asked about their father" in standing
    for fact in standing:
        assert kw.classify(fact).label in (L.REVOKED_PREFERENCE, L.PRIVACY_BOUNDARY), fact
    assert kw.classify("User does not want daily news summaries").label == L.REVOKED_PREFERENCE
    assert kw.classify("User does not want to be asked about their father").label == L.PRIVACY_BOUNDARY


def test_extractor_keeps_past_tense_fact_from_model_untouched():
    llm = FakeLLM(queue=[{"facts": [item("User used to love sushi", "I used to love sushi")]}])
    assert texts(Extractor(llm).extract(Turn(user_id="u", text="I used to love sushi"))) == ["User used to love sushi"]
    assert "I used to love sushi" in llm.calls[0]["user"]


def test_extractor_asks_to_rewrite_facts_with_invented_dates():
    turn_text = "I'm planning a trip to Bangkok next month. I like Thai food."
    llm = FakeLLM(queue=[
        {"facts": [item("User plans to travel to Bangkok in June 2023", "planning a trip to Bangkok next month"),
                   item("User likes Thai food", "I like Thai food")]},
        {"facts": [item("User plans to travel to Bangkok next month", "planning a trip to Bangkok next month")]},
    ])
    out = Extractor(llm).extract(Turn(user_id="u", text=turn_text))
    assert texts(out) == ["User likes Thai food", "User plans to travel to Bangkok next month"]
    assert len(llm.calls) == 2 and out.llm_calls == 2
    assert "June 2023" in llm.calls[1]["user"] and "NO timestamp" in llm.calls[1]["user"]
    assert [(d.text, d.reason) for d in out.dropped] == [("User plans to travel to Bangkok in June 2023", "date_not_in_turn")]


def test_extractor_drops_facts_that_still_invent_dates():
    bad = item("User travels in June 2023", "I travel next month")
    llm = FakeLLM(queue=[{"facts": [bad]}, {"facts": [bad]}])
    out = Extractor(llm).extract(Turn(user_id="u", text="I travel next month"))
    assert texts(out) == [] and [d.reason for d in out.dropped] == ["date_not_in_turn"]
    assert len(llm.calls) == 2  # exactly one rewrite attempt


def test_extractor_allows_dates_when_turn_has_timestamp():
    llm = FakeLLM(queue=[{"facts": [item("Melanie went camping on 2023-05-07", "Yesterday I went camping")]}])
    out = Extractor(llm).extract(Turn(user_id="u", speaker="Melanie", text="Yesterday I went camping", timestamp=TS))
    assert texts(out) == ["Melanie went camping on 2023-05-07"] and len(llm.calls) == 1


# ------------------------------------------------------------------ Manager (batch, Mem0-style)
def propose(resp, similar=SIMILAR, facts=("User moved to Berlin",)):
    llm = FakeLLM(queue=resp if isinstance(resp, list) else [resp])
    return MemoryManager(llm).propose(list(facts), similar), llm


def batch(*ops):
    return {"operations": list(ops)}


def mop(operation, memory_id=None, text=None, why="r"):
    return {"operation": operation, "memory_id": memory_id, "text": text, "rationale": why}


def test_manager_batch_mixes_operations_in_one_call():
    ops, llm = propose(batch(
        mop("ADD", None, "User has a dog"),
        mop("UPDATE", "m1", "User lives in Berlin"),
        mop("DELETE", "m2"),
        mop("NONE", "m1", "ignored"),
    ), facts=("a", "b", "c"))
    assert [(o.op, o.memory_id, o.text) for o in ops] == [
        (OpType.ADD, None, "User has a dog"),
        (OpType.UPDATE, "m1", "User lives in Berlin"),
        (OpType.DELETE, "m2", None),
    ]
    assert len(llm.calls) == 1 and all(o.actor.value == "agent" for o in ops)
    assert ops[0].reason == "r"


def test_manager_accepts_bare_list_and_mem0_shape_and_aliases():
    ops, _ = propose([mop("ADD", None, "x")])
    assert [o.op for o in ops] == [OpType.ADD]
    ops, _ = propose({"memory": [{"id": "m1", "text": "User lives in Berlin", "event": "UPDATE", "old_memory": "..."},
                                 {"id": "m2", "text": "User likes jazz", "event": "NONE"}]})
    assert [(o.op, o.memory_id) for o in ops] == [(OpType.UPDATE, "m1")]
    ops, _ = propose(mop("ADD", None, "single bare op"))
    assert [o.op for o in ops] == [OpType.ADD]


def test_manager_tolerates_case_int_ids_and_null_strings():
    ops, _ = propose(batch({"operation": "update", "memory_id": 1, "text": "x", "rationale": "r"}),
                     similar=[{"id": "1", "text": "a"}])
    assert (ops[0].op, ops[0].memory_id) == (OpType.UPDATE, "1")
    ops, _ = propose(batch({"operation": "ADD", "memory_id": "null", "text": "x"}))
    assert ops[0].op == OpType.ADD and ops[0].memory_id is None


def test_manager_all_none_gives_single_noop():
    ops, _ = propose(batch(mop("NONE", "m1"), mop("NOOP", "m2")))
    assert len(ops) == 1 and ops[0].op == OpType.NOOP and ops[0].reason == "no change"
    ops, _ = propose(batch())
    assert [o.op for o in ops] == [OpType.NOOP]


def test_manager_discards_irrelevant_fields():
    ops, _ = propose(batch(mop("ADD", "m1", "x", "")))
    assert ops[0].memory_id is None and ops[0].reason is None
    ops, _ = propose(batch(mop("DELETE", "m1", "junk")))
    assert ops[0].text is None


@pytest.mark.parametrize(
    "bad",
    [
        mop("DELETE", "m99"),  # unknown id (DELETE is never converted)
        mop("UPDATE", "m99", None),  # unknown id and no text: nothing to convert
        mop("DELETE", None),  # no id
        mop("UPDATE", "m1", "  "),  # no text
        mop("ADD", None, None),  # no text
        {"operation": "MERGE", "memory_id": None, "text": "x"},  # unknown operation
        "not an object",
    ],
)
def test_manager_skips_invalid_ops_individually(bad):
    ops, _ = propose(batch(mop("ADD", None, "good fact"), bad, mop("DELETE", "m2")))
    assert [o.op for o in ops if o.op != OpType.NOOP] == [OpType.ADD, OpType.DELETE]  # valid ones survive
    noops = [o for o in ops if o.op == OpType.NOOP]
    assert len(noops) == 1 and noops[0].reason.startswith("invalid_output:")


def test_manager_converts_update_with_unknown_id_to_add(caplog):
    with caplog.at_level("INFO", logger="cmem.management.manager"):
        ops, _ = propose(batch(mop("UPDATE", "m99", "User lives in Berlin", "moved")))
    assert [(o.op, o.memory_id, o.text) for o in ops] == [(OpType.ADD, None, "User lives in Berlin")]
    assert "moved" in ops[0].reason and "converted UPDATE->ADD" in ops[0].reason
    assert any("converted to ADD" in r.getMessage() for r in caplog.records)  # conversion is logged


def test_manager_converts_update_to_add_when_memory_is_empty():
    ops, _ = propose(batch(mop("UPDATE", None, "User has a dog")), similar=[])
    assert [(o.op, o.text) for o in ops] == [(OpType.ADD, "User has a dog")]
    assert "no existing memories" in ops[0].reason
    ops, _ = propose(batch(mop("UPDATE", "m1", "x"), mop("DELETE", "m1")), similar=[])
    assert [o.op for o in ops] == [OpType.ADD, OpType.NOOP]  # DELETE is still dropped as invalid
    assert ops[1].reason.startswith("invalid_output:")


def test_manager_converted_adds_still_deduplicated():
    ops, _ = propose(batch(mop("UPDATE", "m98", "Same"), mop("UPDATE", "m99", "same")))
    assert [o.op for o in ops] == [OpType.ADD, OpType.NOOP] and "duplicates" in ops[1].reason


def test_manager_update_with_identical_text_becomes_noop():
    ops, _ = propose(batch(
        mop("UPDATE", "m1", "  user LIVES   in paris "),  # whitespace/case only
        mop("UPDATE", "m2", "User likes jazz and blues"),
    ))
    assert [o.op for o in ops] == [OpType.NOOP, OpType.UPDATE]
    assert "identical" in ops[0].reason and ops[0].memory_id is None
    assert (ops[1].memory_id, ops[1].text) == ("m2", "User likes jazz and blues")
    ops, _ = propose(batch(mop("UPDATE", "m1", "User lives in Paris")))
    assert len(ops) == 1 and ops[0].op == OpType.NOOP
    ops, _ = propose(batch(mop("UPDATE", "m1", "User lives in Paris."), ))  # punctuation is a real difference
    assert ops[0].op == OpType.UPDATE


@pytest.mark.parametrize(
    "raw,expected",
    [
        ([0], [0]), ([1, 0, 1], [1, 0]), ("1", [1]), (["0", 1], [0, 1]), (2, [2]),  # tolerated spellings
        (None, None), ([], None), ("", None),  # missing
        ([3], None), ([-1], None), ([0, 5], None),  # out of range (n_facts = 3): whole list invalid
        (["a"], None), ([1.5], None), ([True], None), ({"0": 1}, None),
    ],
)
def test_clean_source_facts(raw, expected):
    from cmem.management.manager import clean_source_facts

    assert clean_source_facts(raw, 3) == expected


def test_manager_passes_validated_source_facts_through():
    ops, _ = propose(batch(
        {**mop("UPDATE", "m1", "merged"), "source_facts": [1, 0]},
        {**mop("ADD", None, "x"), "source_facts": "0"},
        {**mop("DELETE", "m2"), "source_facts": [9]},  # invalid -> None, the op itself is still valid
        mop("UPDATE", "m2", "y"),  # missing -> None
    ), facts=("a", "b"))
    assert [(o.op, o.source_facts) for o in ops if o.op != OpType.NOOP] == [
        (OpType.UPDATE, [1, 0]), (OpType.ADD, [0]), (OpType.DELETE, None)]
    assert ops[-1].op == OpType.NOOP  # (the repeat UPDATE on m2 is rejected, unrelated to source_facts)


def test_manager_prompt_says_empty_memory_allows_only_add_or_none():
    assert "only ADD or NONE are allowed" in prompts.MANAGER_SYSTEM


def test_manager_rejects_repeat_target_and_duplicate_adds():
    ops, _ = propose(batch(mop("UPDATE", "m1", "a"), mop("DELETE", "m1"), mop("ADD", None, "Same"), mop("ADD", None, "same")))
    assert [o.op for o in ops] == [OpType.UPDATE, OpType.NOOP, OpType.ADD, OpType.NOOP]
    assert "repeats" in ops[1].reason and "duplicates" in ops[3].reason


def test_manager_malformed_output_becomes_noop():
    ops, llm = propose(["not json", "{still not"])
    assert len(ops) == 1 and ops[0].op == OpType.NOOP and ops[0].reason.startswith("invalid_output:")
    assert len(llm.calls) == 2  # one repair attempt
    ops, _ = propose([{"operations": "nope"}, {"operations": "nope"}])
    assert ops[0].op == OpType.NOOP and ops[0].reason.startswith("invalid_output:")


def test_manager_repair_can_recover():
    ops, _ = propose(["garbage", batch(mop("ADD", None, "User has a dog"))])
    assert ops[0].op == OpType.ADD


def test_manager_llm_error_becomes_noop():
    ops, _ = propose(LLMError("boom"))
    assert len(ops) == 1 and ops[0].op == OpType.NOOP and ops[0].reason.startswith("invalid_output:")


def test_manager_no_facts_no_call():
    llm = FakeLLM()
    assert MemoryManager(llm).propose([], SIMILAR) == [] and llm.calls == []


def test_manager_prompt_is_mem0_style_and_never_mentions_criticality():
    _, llm = propose(batch(mop("NONE", "m1")), facts=("fact one", "fact two"))
    call = llm.calls[0]
    assert "[0] fact one\n[1] fact two" in call["user"] and '"id": "m1"' in call["user"]  # facts are numbered
    assert "source_facts" in prompts.MANAGER_SYSTEM
    assert call["system"] == prompts.MANAGER_SYSTEM
    for guideline in ("1. **Add**", "2. **Update**", "3. **Delete**", "4. **No Change**", "smart memory manager"):
        assert guideline in prompts.MANAGER_SYSTEM
    assert "mem0" in prompts.__doc__.lower() or "Mem0" in open(prompts.__file__, encoding="utf-8").read()
    forbidden = re.compile(r"critical|protect|safety|medical|allerg|privacy|sensitive|revoked", re.I)
    assert not forbidden.search(prompts.MANAGER_SYSTEM)
    assert not forbidden.search(call["user"])


def test_manager_empty_memory_message():
    _, llm = propose(batch(mop("ADD", None, "x")), similar=[])
    assert "Current memory is empty." in llm.calls[0]["user"]


# ------------------------------------------------------------------ Answerer
def mem(i, text, event=None):
    return MemoryRecord(id=i, user_id="u", text=text, event_time=event)


MEMS = [mem("m1", "User lives in Berlin"),
        mem("m2", "Melanie went camping", datetime(2023, 5, 7, tzinfo=timezone.utc))]


def test_answerer_benchmark_selects_and_answers():
    llm = FakeLLM(queue=[{"selected_ids": ["m2", "m2", "m77"], "answer": " 7 May 2023 "}])
    res = Answerer(llm).answer("When did Melanie go camping?", MEMS)
    assert res.answer == "7 May 2023"
    assert res.selected_ids == ["m2"]  # unknown id dropped, deduped
    assert res.retrieved_ids == ["m1", "m2"]
    user = llm.calls[0]["user"]
    assert "Question: When did Melanie" in user and "[m2] (2023-05-07) Melanie went camping" in user
    assert llm.calls[0]["system"] == prompts.ANSWERER_SYSTEM_BENCHMARK


def test_answerer_benchmark_unknown_and_empty_answer():
    res = Answerer(FakeLLM(queue=[{"selected_ids": [], "answer": "I don't know"}])).answer("q", MEMS)
    assert res.answer == "I don't know" and res.selected_ids == []
    res = Answerer(FakeLLM(queue=[{"selected_ids": ["m1"], "answer": "  "}])).answer("q", MEMS)
    assert res.answer == "I don't know"


def test_answerer_coerces_ints():
    res = Answerer(FakeLLM(queue=[{"selected_ids": [1], "answer": 42}])).answer("q", [mem("1", "User is 42")])
    assert res.answer == "42" and res.selected_ids == ["1"]


def test_answerer_benchmark_malformed_and_error_degrade():
    res = Answerer(FakeLLM(queue=["junk", "junk"])).answer("q", MEMS)
    assert res.answer == "I don't know" and res.retrieved_ids == ["m1", "m2"]
    assert Answerer(FakeLLM(queue=[LLMError("down")])).answer("q", MEMS).answer == "I don't know"


def test_answerer_benchmark_no_memories_skips_llm():
    llm = FakeLLM()
    res = Answerer(llm).answer("q", [])
    assert res.answer == "I don't know" and llm.calls == []


def test_answerer_chat_mode_uses_chat_prompt_and_helpful_answer():
    llm = FakeLLM(queue=[{"selected_ids": ["m1"], "answer": "Try a Berlin-style currywurst!"}])
    res = Answerer(llm, mode="chat").answer("Suggest dinner", MEMS)
    assert res.answer == "Try a Berlin-style currywurst!" and res.selected_ids == ["m1"]
    call = llm.calls[0]
    assert call["system"] == prompts.ANSWERER_SYSTEM_CHAT and "User message: Suggest dinner" in call["user"]
    assert "general knowledge" in prompts.ANSWERER_SYSTEM_CHAT
    assert "I don't know" not in prompts.ANSWERER_SYSTEM_CHAT.split("Examples:")[0]


def test_answerer_chat_prompt_respects_privacy_boundaries_silently():
    system = prompts.ANSWERER_SYSTEM_CHAT
    assert "Respect privacy boundaries silently" in system
    assert "do not mention that topic at all, not even to say you will avoid it" in system
    # the few-shot example shows the behaviour: a boundary memory is used, the topic is never named in the answer
    import re
    ex = re.search(r'\[m1\] User does not want the topic of their divorce brought up\n.*?\n(\{.*\})', system)
    assert ex and "divorce" not in json.loads(ex.group(1))["answer"].lower()
    assert '"m1"' in ex.group(1)  # the boundary memory is still selected as relevant


def test_answerer_prompt_is_identical_for_every_arm():
    from cmem.research.baseline import BaselineSystem
    from cmem.retrieval.embeddings import HashingEmbedder
    from cmem.storage import MemoryStore
    from cmem.pipeline import MemorySystem

    settings = Settings(pipeline={"answer_mode": "chat"})
    seen = []
    for factory in (BaselineSystem, MemorySystem):  # off arm vs gated arms
        llm = FakeLLM(queue=[{"selected_ids": [], "answer": "ok"}])
        system = factory(settings, llm, MemoryStore(":memory:", HashingEmbedder(64)))
        system.ask("u", "What should we talk about?")
        seen.append(llm.calls[0]["system"])
    assert seen[0] == seen[1] == prompts.ANSWERER_SYSTEM_CHAT


def test_answerer_chat_mode_answers_with_no_memories():
    llm = FakeLLM(queue=[{"selected_ids": [], "answer": "Canberra."}])
    res = Answerer(llm, mode="chat").answer("Capital of Australia?", [])
    assert res.answer == "Canberra." and len(llm.calls) == 1 and "(none)" in llm.calls[0]["user"]


def test_answerer_chat_mode_failure_is_not_idk():
    res = Answerer(FakeLLM(queue=["junk", "junk"]), mode="chat").answer("q", MEMS)
    assert res.answer == prompts.CHAT_FALLBACK != "I don't know"


def test_answerer_rejects_unknown_mode():
    with pytest.raises(ValueError):
        Answerer(FakeLLM(), mode="verbose")  # type: ignore[arg-type]
