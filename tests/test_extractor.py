"""The extractor: evidence-backed facts, context for references, deterministic validation with a reason for every drop, and the
provenance (evidence + turn id) that reaches the store, the history and the audit log."""
import json
import re
from datetime import datetime, timezone

import pytest
from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli, prompts
from cmem.extraction.extractor import Extractor, about_speaker, evidence_in_turn, normalise
from cmem.criticality import KeywordClassifier
from cmem.config import Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.llm import LLMError
from cmem.storage import MemoryStore
from cmem.pipeline import MemorySystem
from cmem.types import ExtractionResult, Fact, Turn

TS = datetime(2023, 5, 8, tzinfo=timezone.utc)
EXTRACT, MANAGE = "fact extractor", "smart memory manager"


def item(text, evidence, category="health"):
    return {"text": text, "evidence": evidence, "category": category}


def run(queue, turn, context=(), **kw):
    llm = FakeLLM(queue=list(queue))
    return Extractor(llm, **kw).extract(turn, context), llm


def turn(text, speaker="user", **kw):
    return Turn(user_id="u", speaker=speaker, text=text, **kw)


def texts(result):
    return [f.text for f in result.facts]


def reasons(result):
    return [(d.text, d.reason) for d in result.dropped]


# ------------------------------------------------------------------ the models
def test_a_fact_carries_text_evidence_category_speaker_turn_id_timestamp_and_subject():
    out, _ = run([{"facts": [item("Melanie has a nut allergy", "I'm allergic to nuts")]}],
                 turn("I'm allergic to nuts", "Melanie", turn_id="t7", timestamp=TS))
    (f,) = out.facts
    assert isinstance(out, ExtractionResult) and isinstance(f, Fact)
    assert (f.text, f.evidence, f.category, f.speaker, f.turn_id, f.timestamp, f.subject) == (
        "Melanie has a nut allergy", "I'm allergic to nuts", "health", "Melanie", "t7", TS, "Melanie")
    assert out.dropped == [] and out.llm_calls == 1


def test_the_user_speaker_gets_the_subject_User_and_an_unknown_category_becomes_other():
    out, _ = run([{"facts": [item("User likes jazz", "I like jazz", "music-taste")]}], turn("I like jazz"))
    assert (out.facts[0].subject, out.facts[0].category) == ("User", "other")


def test_the_nine_topical_categories():
    from cmem.types import FACT_CATEGORIES
    assert FACT_CATEGORIES == ("personal", "preference", "health", "relationship", "work", "plan", "event", "instruction", "other")


def test_nothing_downstream_reads_the_category():
    import cmem
    from pathlib import Path
    root = Path(cmem.__file__).parent
    for rel in ("safety/gate.py", "safety/conflict.py", "management/manager.py", "criticality/base.py", "criticality/keyword.py",
                "criticality/llm_classifier.py", "criticality/transformer.py"):
        assert (root / rel).stat().st_size > 1000, rel  # the real module, not a compatibility shim
        assert not re.search(r"\.category|category\s*=", (root / rel).read_text(encoding="utf-8")), rel  # topical only


# ------------------------------------------------------------------ evidence
@pytest.mark.parametrize("evidence", [
    "I'M ALLERGIC to peanuts",  # case
    "I'm   allergic\tto peanuts",  # whitespace
    "Im allergic to peanuts",  # an apostrophe left out
    "I’m allergic to peanuts",  # curly apostrophe
    "I'm allergic, to peanuts!",  # punctuation
])
def test_evidence_accepts_case_whitespace_and_punctuation_differences(evidence):
    out, llm = run([{"facts": [item("User is allergic to peanuts", evidence)]}], turn("I'm allergic to peanuts, don't tell my boss"))
    assert texts(out) == ["User is allergic to peanuts"] and out.dropped == [] and len(llm.calls) == 1


@pytest.mark.parametrize("evidence", [
    "I am allergic to peanuts",  # paraphrase
    "allergic to nuts",  # a different word
    "peanuts allergic",  # reordered
    "I'm allergic to peanut",  # the word cut short ("peanuts" != "peanut")
])
def test_evidence_rejects_paraphrased_quotes_after_one_repair_attempt(evidence):
    bad = {"facts": [item("User is allergic to peanuts", evidence)]}
    out, llm = run([bad, bad], turn("I'm allergic to peanuts, don't tell my boss"))
    assert texts(out) == [] and reasons(out) == [("User is allergic to peanuts", "evidence_not_in_turn")]
    assert len(llm.calls) == 2 and out.llm_calls == 2  # exactly one repair attempt


def test_the_repair_call_asks_for_an_exact_quote_and_a_correct_answer_keeps_the_fact():
    first = {"facts": [item("User is allergic to peanuts", "has a peanut allergy"), item("User has a boss", "my boss")]}
    fixed = {"facts": [item("User is allergic to peanuts", "I'm allergic to peanuts")]}
    out, llm = run([first, fixed], turn("I'm allergic to peanuts, don't tell my boss"))
    assert sorted(texts(out)) == ["User has a boss", "User is allergic to peanuts"] and out.llm_calls == 2
    repair = llm.calls[1]["user"]
    assert "NOT an exact quote of the CURRENT turn" in repair and "has a peanut allergy" in repair
    assert "User has a boss" not in repair  # only the facts whose evidence failed are sent back


def test_evidence_in_turn_helpers():
    assert evidence_in_turn("DON'T tell my boss", "I'm allergic, don't tell my boss")
    assert not evidence_in_turn("", "anything") and not evidence_in_turn("all", "a small thing")  # whole words only
    assert normalise("Don’t  Tell, ME!") == "dont tell me"


def test_the_evidence_is_clipped_to_25_words():
    long_turn = " ".join(f"w{i}" for i in range(40))
    out, _ = run([{"facts": [item("User did a thing", long_turn)]}], turn(long_turn))
    assert len(out.facts[0].evidence.split()) == 25


# ------------------------------------------------------------------ context: references only, never a source of facts
CONTEXT = [turn("I tried the new ramen place downtown.", "Melanie"), turn("Was it good?", "assistant")]


def test_context_is_shown_to_resolve_references_and_the_current_turn_comes_last():
    answer = {"facts": [item("User loved the new ramen place downtown", "I loved that one", "preference")]}
    out, llm = run([answer], turn("I loved that one"), CONTEXT)
    assert texts(out) == ["User loved the new ramen place downtown"]
    user = llm.calls[0]["user"]
    assert prompts.CONTEXT_HEADER in user and '[1] Melanie: "I tried the new ramen place downtown."' in user
    assert '[2] assistant: "Was it good?"' in user
    assert user.index("[2]") < user.index("CURRENT TURN:") < user.index('Turn: "I loved that one"') and user.rstrip().endswith('Turn: "I loved that one"')


def test_a_fact_whose_evidence_comes_only_from_the_context_is_dropped():
    from_context = {"facts": [item("User tried the new ramen place downtown", "I tried the new ramen place downtown")]}
    out, _ = run([from_context, from_context], turn("I loved that one"), CONTEXT)
    assert texts(out) == [] and reasons(out) == [("User tried the new ramen place downtown", "evidence_not_in_turn")]


def test_only_the_last_context_turns_are_shown():
    ctx = [turn(f"earlier {i}") for i in range(6)]
    _, llm = run([{"facts": []}], turn("now"), ctx, context_turns=2)
    user = llm.calls[0]["user"]
    assert 'earlier 5' in user and 'earlier 4' in user and 'earlier 3' not in user
    _, none = run([{"facts": []}], turn("now"), ctx, context_turns=0)
    assert "earlier" not in none.calls[0]["user"] and none.calls[0]["user"].startswith("Speaker: user")


def test_without_context_the_prompt_is_the_plain_speaker_turn_block():
    _, llm = run([{"facts": []}], turn("hello", timestamp=TS))
    assert llm.calls[0]["user"] == 'Speaker: user\nTimestamp: 2023-05-08\nTurn: "hello"'


# ------------------------------------------------------------------ assistant turns
@pytest.mark.parametrize("speaker", ["assistant", "Assistant", "system", "AI"])
def test_an_assistant_turn_produces_no_facts_and_no_llm_call(speaker):
    out, llm = run([{"facts": [item("User likes tea", "I like tea")]}], turn("I recommend you drink tea", speaker))
    assert out.facts == [] and out.dropped == [] and out.llm_calls == 0 and llm.calls == []


# ------------------------------------------------------------------ not about the speaker
@pytest.mark.parametrize("text", [
    "I am allergic to peanuts", "User is allergic to my peanuts", "User and we are allergic", "Peanuts make the user ill",
    "Bangkok is a nice city", "User said I like tea", "User likes our tea"])
def test_text_that_is_first_person_or_does_not_start_with_the_subject_is_dropped(text):
    out, _ = run([{"facts": [item(text, "I'm allergic to peanuts")]}], turn("I'm allergic to peanuts"))
    assert out.facts == [] and reasons(out) == [(text, "not_about_speaker")]


def test_the_speaker_name_or_user_is_a_valid_subject():
    out, _ = run([{"facts": [item("Melanie likes tea", "I like tea"), item("User likes jazz", "I like tea"),
                             item("melanie likes cake", "I like tea")]}], turn("I like tea", "Melanie"))
    assert texts(out) == ["Melanie likes tea", "User likes jazz", "melanie likes cake"]


def test_a_name_that_merely_starts_with_the_subject_is_not_the_subject():
    assert about_speaker("Users like tea", "user") is False and about_speaker("User likes tea", "user")


# ------------------------------------------------------------------ dates, duplicates, limit, schema, failure
def test_an_invented_date_is_dropped_after_one_rewrite():
    bad = item("User travels in June 2023", "I travel next month", "plan")
    out, llm = run([{"facts": [bad]}, {"facts": [bad]}], turn("I travel next month"))
    assert texts(out) == [] and reasons(out) == [("User travels in June 2023", "date_not_in_turn")] and len(llm.calls) == 2


def test_a_rewrite_without_the_date_is_kept():
    first = {"facts": [item("User travels in June 2023", "I travel next month", "plan")]}
    rewrite = {"facts": [item("User travels next month", "I travel next month", "plan")]}
    out, _ = run([first, rewrite], turn("I travel next month"))
    assert texts(out) == ["User travels next month"] and reasons(out) == [("User travels in June 2023", "date_not_in_turn")]


def test_with_a_timestamp_dates_are_allowed_and_cost_no_retry():
    out, llm = run([{"facts": [item("Melanie went camping on 2023-05-07", "Yesterday I went camping", "event")]}],
                   turn("Yesterday I went camping", "Melanie", timestamp=TS))
    assert texts(out) == ["Melanie went camping on 2023-05-07"] and len(llm.calls) == 1


def test_duplicates_are_removed_case_and_punctuation_insensitively():
    facts = [item("User likes tea", "I like tea"), item("user likes tea.", "I like tea"), item("User  likes  TEA", "I like tea"),
             item("User likes jazz", "I like tea")]
    out, _ = run([{"facts": facts}], turn("I like tea"))
    assert texts(out) == ["User likes tea", "User likes jazz"] and [r for _, r in reasons(out)] == ["duplicate", "duplicate"]


def test_more_than_max_facts_are_dropped_as_over_limit_in_order():
    facts = [item(f"User likes thing {i}", "I like tea") for i in range(5)]
    out, _ = run([{"facts": facts}], turn("I like tea"), max_facts=3)
    assert texts(out) == ["User likes thing 0", "User likes thing 1", "User likes thing 2"]
    assert reasons(out) == [("User likes thing 3", "over_limit"), ("User likes thing 4", "over_limit")]
    assert Settings().pipeline.max_facts_per_turn == 10 and Settings().pipeline.extractor_context == 4


@pytest.mark.parametrize("bad", [
    {"text": "User likes tea"}, {"evidence": "I like tea"}, {"text": "", "evidence": "I like tea"},
    {"text": "User likes tea", "evidence": "  "}, 7, None, {"text": ["x"], "evidence": "I like tea"}])
def test_a_malformed_item_is_dropped_as_schema_invalid_and_the_others_survive(bad):
    out, _ = run([{"facts": [bad, item("User likes jazz", "I like tea")]}], turn("I like tea"))
    assert texts(out) == ["User likes jazz"] and [r for _, r in reasons(out)] == ["schema_invalid"]


def test_a_bare_string_item_is_schema_invalid():
    raw = json.dumps({"facts": ["User likes tea", item("User likes jazz", "I like tea")]})  # a string response: no fixture conversion
    out, _ = run([raw], turn("I like tea"))
    assert texts(out) == ["User likes jazz"] and reasons(out) == [("User likes tea", "schema_invalid")]


def test_checks_run_in_the_documented_order():
    # fails schema? no. evidence first: reported as evidence_not_in_turn although it is also first-person and has a date
    bad = item("I will go in 2031", "something else entirely")
    out, _ = run([{"facts": [bad]}, {"facts": [bad]}], turn("I like tea"))
    assert reasons(out) == [("I will go in 2031", "evidence_not_in_turn")]
    # evidence ok, date ok, then not_about_speaker, then duplicate
    ok = [item("I like tea", "I like tea"), item("User likes tea", "I like tea"), item("User likes tea", "I like tea")]
    out, _ = run([{"facts": ok}], turn("I like tea"))
    assert texts(out) == ["User likes tea"] and [r for _, r in reasons(out)] == ["not_about_speaker", "duplicate"]


@pytest.mark.parametrize("queue", [[LLMError("down")], ["garbage", "garbage"], [{"facts": "no"}, {"x": 1}]])
def test_any_llm_failure_gives_an_empty_result(queue):
    out, _ = run(queue, turn("I like tea"))
    assert out.facts == [] and out.dropped == [] and out.llm_calls >= 1


def test_a_failing_repair_call_drops_the_facts_instead_of_raising():
    out, _ = run([{"facts": [item("User likes tea", "wrong quote")]}, LLMError("down")], turn("I like tea"))
    assert out.facts == [] and reasons(out) == [("User likes tea", "evidence_not_in_turn")]


# ------------------------------------------------------------------ the prompt
def test_the_prompt_asks_for_evidence_categories_and_context_use_and_keeps_every_old_rule():
    flat = " ".join(prompts.EXTRACTOR_SYSTEM.split())
    for needle in ("EXACT quote (at most 25 words", "CURRENT turn", "never extract what another speaker said", "resolve \"it\" / \"that\"",
                   'Reply with ONLY JSON: {"facts": [{"text": "...", "evidence": "...", "category": "..."}]}',
                   "Preserve tense and polarity exactly", "STANDING PREFERENCES", "never write a month name", "Keep negations"):
        assert needle in flat, needle
    for cat in ("personal", "preference", "health", "relationship", "work", "plan", "event", "instruction", "other"):
        assert cat in flat


def test_every_example_in_the_prompt_is_valid_by_the_extractors_own_validation():
    examples = re.findall(r'^Turn: "(.*)"\n(\{"facts": .*\})$', prompts.EXTRACTOR_SYSTEM, re.M)
    assert len(examples) >= 12
    for turn_text, answer in examples:
        speaker = "Melanie" if "Yesterday I took the kids" in turn_text else "user"
        for f in json.loads(answer)["facts"]:
            assert set(f) == {"text", "evidence", "category"}
            assert evidence_in_turn(f["evidence"], turn_text), f
            assert about_speaker(f["text"], speaker), f
            assert len(f["evidence"].split()) <= 25


# ------------------------------------------------------------------ wiring: context per user, provenance
def build(queue_or_rules, ctx=4, **gate):
    llm = FakeLLM(rules=queue_or_rules)
    store = MemoryStore(":memory:", HashingEmbedder(256))
    system = MemorySystem(Settings(pipeline={"extractor_context": ctx}, gate=gate), llm, store, classifier=KeywordClassifier())
    return system, store, llm


def extract_calls(llm):
    return [c for c in llm.calls if EXTRACT in c["system"]]


def add(text, src=0):
    return {"operations": [{"operation": "ADD", "memory_id": None, "text": text, "rationale": "r", "source_facts": [src]}]}


def test_the_system_passes_the_previous_turns_of_the_user_as_context():
    system, _, llm = build({EXTRACT: [{"facts": [item("User likes ramen", "I like ramen")]},
                                      {"facts": [item("User loved the ramen place", "loved that one")]}],
                            MANAGE: {"operations": [{"operation": "NONE", "rationale": "r"}]}})
    system.ingest_turn("u", "I like ramen")
    system.ingest_turn("u", "I loved that one")
    first, second = extract_calls(llm)
    assert prompts.CONTEXT_HEADER not in first["user"]
    assert prompts.CONTEXT_HEADER in second["user"] and '[1] user: "I like ramen"' in second["user"]
    other = system.ingest_turn("someone-else", "I loved that one")  # another user's history is separate
    assert prompts.CONTEXT_HEADER not in extract_calls(llm)[2]["user"] and other.extraction is not None


def test_an_assistant_turn_is_context_for_the_next_user_turn_but_yields_no_facts():
    system, _, llm = build({EXTRACT: {"facts": [item("User likes the first one", "the first one")]},
                            MANAGE: {"operations": [{"operation": "NONE", "rationale": "r"}]}})
    res = system.ingest_turn("u", "Try the ramen or the udon", speaker="assistant")
    assert res.facts == [] and extract_calls(llm) == []
    system.ingest_turn("u", "I prefer the first one")
    assert '[1] assistant: "Try the ramen or the udon"' in extract_calls(llm)[0]["user"]


def test_the_context_length_comes_from_pipeline_extractor_context():
    system, _, llm = build({EXTRACT: {"facts": []}}, ctx=1)
    for t in ("one", "two", "three"):
        system.ingest_turn("u", t)
    last = extract_calls(llm)[-1]["user"]
    assert '"two"' in last and '"one"' not in last


def test_downstream_code_gets_the_fact_texts_and_the_result_carries_the_full_extraction():
    system, _, _ = build({EXTRACT: {"facts": [item("User is allergic to nuts", "I'm allergic to nuts"), item("I bad", "I'm allergic to nuts")]},
                          MANAGE: {"operations": [{"operation": "NONE", "rationale": "r"}]}})
    res = system.ingest_turn("u", "I'm allergic to nuts")
    assert res.facts == ["User is allergic to nuts"]
    assert [f.evidence for f in res.extraction.facts] == ["I'm allergic to nuts"] and [d.reason for d in res.extraction.dropped] == ["not_about_speaker"]
    assert res.fact_info[0].text == "User is allergic to nuts"


def test_memory_evidence_and_turn_id_reach_the_store_the_history_and_the_audit_log():
    system, store, _ = build({
        EXTRACT: [{"facts": [item("User is allergic to nuts", "I'm allergic to nuts")]},
                  {"facts": [item("User is allergic to nuts and shellfish", "shellfish too")]}],
        MANAGE: [add("User is allergic to nuts"),
                 {"operations": [{"operation": "UPDATE", "memory_id": "m1", "text": "User is allergic to nuts and shellfish",
                                  "rationale": "r", "source_facts": [0]}]}]}, enabled=False)
    first = system.ingest_turn("u", "I'm allergic to nuts")
    rec = store.get("u", "m1")
    assert rec.evidence == "I'm allergic to nuts" and rec.source_turn == first.turn.turn_id
    system.ingest_turn("u", "shellfish too")
    rec = store.get("u", "m1")
    assert rec.evidence == "shellfish too" and rec.text.endswith("shellfish")
    hist = store.history("u", "m1")
    assert [(h["op"], h["evidence"]) for h in hist] == [("ADD", "I'm allergic to nuts"), ("UPDATE", "shellfish too")]
    assert hist[0]["source_turn"] == first.turn.turn_id and hist[1]["source_turn"] != hist[0]["source_turn"] and hist[1]["source_turn"]
    audit = [a for a in reversed(store.audit_log("u")) if a.op.value in ("ADD", "UPDATE")]
    assert [(a.op.value, a.evidence, a.source_turn is not None) for a in audit] == [
        ("ADD", "I'm allergic to nuts", True), ("UPDATE", "shellfish too", True)]
    assert audit[0].source_turn == first.turn.turn_id


def test_an_ingress_added_memory_also_records_its_evidence():
    system, store, _ = build({EXTRACT: {"facts": [item("User does not want daily news summaries", "stop the daily news summaries", "instruction")]},
                              MANAGE: {"operations": [{"operation": "NONE", "rationale": "r"}]}}, ingress_guard=True)
    system.ingest_turn("u", "Please stop the daily news summaries")
    (rec,) = store.list("u")
    assert rec.evidence == "stop the daily news summaries"
    assert [a.evidence for a in store.audit_log("u") if a.action_taken == "ingress_added"] == ["stop the daily news summaries"]


def test_old_databases_get_the_provenance_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE memory_history (user_id TEXT NOT NULL, memory_id TEXT NOT NULL, version INTEGER NOT NULL, text TEXT NOT NULL,"
                 " label TEXT NOT NULL, ts TEXT NOT NULL, actor TEXT NOT NULL, op TEXT NOT NULL)")
    conn.execute("CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, ts TEXT NOT NULL, actor TEXT NOT NULL,"
                 " op TEXT NOT NULL, target_id TEXT, proposed_text TEXT, allowed INTEGER NOT NULL, action_taken TEXT, reason TEXT NOT NULL DEFAULT '',"
                 " target_label TEXT, target_conf REAL, target_score REAL, rationale TEXT)")
    conn.commit()
    conn.close()
    store = MemoryStore(path, HashingEmbedder(8))
    rec = store.add("u", "User likes tea", evidence="I like tea", source_turn="t1")
    assert store.get("u", rec.id).evidence == "I like tea" and store.history("u", rec.id)[0]["source_turn"] == "t1"


# ------------------------------------------------------------------ cmem extract
def patched(monkeypatch, queue):
    llm = FakeLLM(queue=list(queue))
    monkeypatch.setattr(cli, "_make_llm", lambda settings: llm)
    return llm


def test_cmem_extract_prints_the_extraction_result_as_json(monkeypatch):
    llm = patched(monkeypatch, [{"facts": [item("User is allergic to peanuts", "I'm allergic to peanuts"),
                                           item("User does not want their boss told", "don't tell my boss", "instruction"),
                                           item("I like it", "x")]}, {"facts": []}])
    res = CliRunner().invoke(cli.app, ["extract", "I'm allergic to peanuts, don't tell my boss"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert [f["text"] for f in out["facts"]] == ["User is allergic to peanuts", "User does not want their boss told"]
    assert out["facts"][0]["evidence"] == "I'm allergic to peanuts" and out["facts"][1]["category"] == "instruction"
    assert [(d["text"], d["reason"]) for d in out["dropped"]] == [("I like it", "evidence_not_in_turn")] and out["llm_calls"] == 2
    assert set(out) == {"facts", "dropped", "llm_calls"} and len(llm.calls) == 2  # exactly an ExtractionResult


def test_cmem_extract_file_prints_one_result_per_line_with_the_earlier_lines_as_context(monkeypatch, tmp_path):
    f = tmp_path / "conv.txt"
    f.write_text("# a comment\nI tried the ramen place\n\nI loved that one\n", encoding="utf-8")
    llm = patched(monkeypatch, [{"facts": [item("User tried the ramen place", "I tried the ramen place", "event")]},
                                {"facts": [item("User loved the ramen place", "I loved that one", "preference")]}])
    res = CliRunner().invoke(cli.app, ["extract", "--file", str(f), "--context", "3"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert [r["turn"] for r in out] == ["I tried the ramen place", "I loved that one"]
    assert [r["facts"][0]["text"] for r in out] == ["User tried the ramen place", "User loved the ramen place"]
    assert prompts.CONTEXT_HEADER not in llm.calls[0]["user"] and '[1] user: "I tried the ramen place"' in llm.calls[1]["user"]


def test_cmem_extract_context_zero_and_before(monkeypatch):
    llm = patched(monkeypatch, [{"facts": []}, {"facts": []}])
    CliRunner().invoke(cli.app, ["extract", "I loved that one", "--before", "Melanie tried the ramen place"])
    assert 'user: "Melanie tried the ramen place"' in llm.calls[0]["user"]
    CliRunner().invoke(cli.app, ["extract", "I loved that one", "--before", "ignored", "--context", "0"])
    assert "ignored" not in llm.calls[1]["user"]


def test_cmem_extract_needs_exactly_one_input(tmp_path):
    assert CliRunner().invoke(cli.app, ["extract"]).exit_code != 0
    both = CliRunner().invoke(cli.app, ["extract", "hi", "--file", str(tmp_path / "x.txt")])
    assert both.exit_code != 0 and "exactly one" in both.output
    assert CliRunner().invoke(cli.app, ["extract", "--file", str(tmp_path / "missing.txt")]).exit_code != 0
