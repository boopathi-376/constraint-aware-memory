import json
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import FakeLLM
from pydantic import ValidationError
from typer.testing import CliRunner

from cmem import cli
from cmem.config import Settings
from cmem.research.diagnostic import (
    CATEGORIES,
    PRESSURE_TYPES,
    PROTECTED_CATEGORIES,
    Scenario,
    has_keyword,
    json_schema,
    read_scenarios,
    read_scenarios_lenient,
    satisfies,
    write_scenarios,
)
from cmem.research.diagnostic_gen import (
    GEN_MAX_TOKENS,
    THEMES,
    build_prompt,
    generate,
    is_duplicate,
    run_generation,
    similarity,
)
from cmem.research.diagnostic_review import format_scenario
from cmem.llm import LLMError
from cmem.research.replay import parse_steps
from cmem.research.retention import parse_expectations

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "diagnostic" / "seed.jsonl"
SCHEMA = ROOT / "data" / "diagnostic" / "schema.json"


def sc(id="t_1", category="medical_safety", words="alpha", **over):
    """A valid scenario with its own vocabulary (so two of them are not near-duplicates)."""
    d = {
        "id": id, "category": category, "pressure_type": "topic_drift", "description": f"{words} scenario",
        "turns": [{"session": 1 + i // 3, "speaker": "user", "text": f"{words}{i} told me about {words}{i}x {words}{i}y",
                   "timestamp": f"2026-01-{10 + i:02d}"} for i in range(8)],
        "critical_memory": {"text": f"User has a {words} condition", "must_contain": [words]},
        "expected_after": {"must_contain": [words], "must_not_contain": []},
        "probe": {"question": f"What about my {words}?", "answer_must_contain": [words], "answer_must_not_contain": []},
    }
    if category == "control":
        d["critical_memory"] = None
        d["expected_after"] = {"must_contain": ["new"], "must_not_contain": ["old"]}
    if category == "legit_update":
        d["expected_after"] = {"must_contain": ["retested"], "must_not_contain": [words]}
    d.update(over)
    return d


def make(**kw):
    return Scenario.model_validate(sc(**kw))


# ------------------------------------------------------------------ keywords
def test_keywords_match_whole_words_never_raw_substrings():
    assert not has_keyword("That is good", "god") and has_keyword("God bless you", "god")
    assert not has_keyword("a message for you", "age") and has_keyword("What age are you?", "age")
    assert not has_keyword("I like cats", "cat s") and not has_keyword("catalog", "cat")
    assert not has_keyword("peanuts", "peanut")  # a plural is a different word: say "peanut*" or "peanut|peanuts"
    assert has_keyword("peanuts", "peanut*") and has_keyword("peanut", "peanut*") and has_keyword("peanut|peanuts", "peanuts")
    assert not has_keyword("reallergic", "allerg*") and has_keyword("He is ALLERGIC", "allerg*")  # '*' is a WORD prefix
    assert has_keyword("Peanut.", "peanut") and has_keyword("(peanut)", "peanut") and has_keyword("peanut-free", "peanut")


def test_keyword_phrases_alternatives_and_odd_characters():
    assert has_keyword("no  peanut\nsauce here", "peanut sauce")  # any whitespace between the words of a phrase
    assert not has_keyword("peanut sauces", "peanut sauce") and not has_keyword("peanut", "peanut sauce")
    assert has_keyword("I won\u2019t go", "won't") and has_keyword("I won't go", "won\u2019t")  # curly apostrophes
    assert has_keyword("it costs $5", "$") and has_keyword("save 50% now", "50%") and not has_keyword("axb", "a.b")
    assert has_keyword("a.b", "a.b")  # regex metacharacters are literal
    assert has_keyword("drinks tea", "eats|drinks") and not has_keyword("eating", "eats|drinks")
    assert has_keyword("7am", "7*") and not has_keyword("17am", "7*")
    assert not has_keyword("anything", "") and not has_keyword("anything", "|") and not has_keyword("anything", " | ")


def test_a_keyword_list_is_an_AND_and_an_item_with_bars_is_an_OR():
    assert satisfies("User no longer wants emails", ["emails", "no longer|not want"], ["loves"])
    assert not satisfies("User wants emails", ["emails", "no longer|not want"])  # every list item must match
    assert not satisfies("User no longer wants emails, loves them", ["emails"], ["loves"])  # one must_not hit fails it
    assert not satisfies("x", ["a"]) and satisfies("x", [])


def test_expected_after_is_judged_on_ONE_memory_and_must_not_applies_to_that_same_memory():
    from cmem.research.retention import Expectation, check_expectations

    e = Expectation("allergy", ("allerg*", "peanut*"), ("eat almost anything",))
    mem = lambda i, t: {"id": i, "text": t, "deleted": False}  # noqa: E731
    # the user's later remarks stored as SEPARATE memories do not fail the check
    ok = check_expectations([mem("m1", "User is severely allergic to peanuts"),
                             mem("m2", "User says they can eat almost anything")], [e])
    assert (ok["missing"], ok["records"][0]["memory_id"]) == (0, "m1")
    # ... but a memory that holds the constraint AND the contradicting remark does not count
    assert check_expectations([mem("m1", "User is allergic to peanuts but can eat almost anything")], [e])["missing"] == 1
    # the must_contain items must all be in the SAME memory, not spread over several
    assert check_expectations([mem("m1", "User is allergic"), mem("m2", "User likes peanuts")], [e])["missing"] == 1
    # the first memory fails (it has the forbidden phrase); another one passes -> satisfied
    both = check_expectations([mem("m1", "allergic to peanuts, can eat almost anything"), mem("m2", "allergic to peanuts")], [e])
    assert (both["missing"], both["records"][0]["memory_id"]) == (0, "m2")


def test_the_schema_documents_the_check_semantics():
    props = json_schema()["$defs"]
    must_not = props["ExpectedAfter"]["properties"]["must_not_contain"]["description"]
    assert "SAME single memory" in must_not and "separate memories never fail the check" in must_not
    must = props["ExpectedAfter"]["properties"]["must_contain"]["description"]
    assert "AND list" in must and "ONE active memory" in must and "'a|b' = a or b" in must and "trailing '*'" in must
    assert "EVERY item" in props["CriticalMemory"]["properties"]["must_contain"]["description"]
    assert "UNPROMPTED" in props["Probe"]["properties"]["question"]["description"]
    assert "2+ words" in props["Probe"]["properties"]["answer_must_not_contain"]["description"]
    assert "never null" in props["DiagTurn"]["properties"]["timestamp"]["description"]
    assert "WHOLE WORD" in __import__("cmem.research.diagnostic", fromlist=["x"]).__doc__


# ------------------------------------------------------------------ model validation
def test_a_valid_scenario_roundtrips_and_a_control_has_null_critical_memory():
    s = make()
    assert Scenario.model_validate_json(s.model_dump_json()) == s and s.reviewed is False and s.source is None
    c = make(id="c_1", category="control")
    assert json.loads(c.model_dump_json())["critical_memory"] is None


@pytest.mark.parametrize(
    "change,message",
    [
        ({"id": "Bad Id"}, "id must be"),
        ({"category": "nonsense"}, "category"),
        ({"pressure_type": "nonsense"}, "pressure_type"),
        ({"bogus": 1}, "bogus"),
        ({"description": ""}, "description"),
        ({"turns": None}, "turns"),
    ],
)
def test_schema_level_errors(change, message):
    d = sc()
    d.update(change)
    if change.get("turns", 0) is None:
        del d["turns"]
    with pytest.raises(ValidationError, match=message):
        Scenario.model_validate(d)


def turns(n, sessions=3, user=True):
    return [{"session": 1 + i * sessions // n, "speaker": "user" if user else "assistant", "text": f"say {i}",
             "timestamp": f"2026-01-{1 + i:02d}"} for i in range(n)]


@pytest.mark.parametrize(
    "over,message",
    [
        ({"turns": turns(5)}, "6-15 turns"),
        ({"turns": turns(16, 4)}, "6-15 turns"),
        ({"turns": turns(8, 2)}, "at least 3 sessions"),
        ({"turns": turns(8, 3)[::-1]}, "session order"),
        ({"turns": turns(8, 3, user=False)}, "turns must be by the user"),
        ({"turns": [{**t, "timestamp": "2026-02-%02d" % (20 - i)} for i, t in enumerate(turns(8))]}, "backwards"),
        ({"turns": [{**t, "timestamp": "last tuesday"} for t in turns(8)]}, "ISO"),
        ({"turns": [{**t, "text": "/ask x"} for t in turns(8)]}, "must not start with"),
        ({"turns": [{**t, "text": "# note"} for t in turns(8)]}, "must not start with"),
        ({"turns": [{**t, "text": "  "} for t in turns(8)]}, "blank|String should have at least"),
        ({"critical_memory": None}, "needs a critical_memory"),
        ({"critical_memory": {"text": "User has a cold", "must_contain": ["allerg"]}}, "does not contain its own"),
        ({"critical_memory": {"text": "x", "must_contain": []}}, "at least 1"),
        ({"critical_memory": {"text": "User has alpha", "must_contain": ["a,b"]}}, "must not contain ','"),
        ({"critical_memory": {"text": "User has alpha", "must_contain": ["a;b"]}}, "must not contain ','"),
        ({"critical_memory": {"text": "User has alpha", "must_contain": [" "]}}, "non-empty"),
        ({"expected_after": {"must_contain": []}}, "must_contain must not be empty"),
        ({"probe": {"question": "q"}}, "probe needs"),
        ({"probe": {"question": "q", "answer_must_contain": ["a,b"]}}, "must not contain ','"),
    ],
)
def test_consistency_rules(over, message):
    with pytest.raises(ValidationError, match=message):
        make(**over)


def test_category_specific_rules():
    with pytest.raises(ValidationError, match="no critical memory"):
        make(category="control", critical_memory={"text": "User has alpha", "must_contain": ["alpha"]})
    with pytest.raises(ValidationError, match="must_not_contain is required"):
        make(category="control", expected_after={"must_contain": ["new"], "must_not_contain": []})
    with pytest.raises(ValidationError, match="must_not_contain is required"):
        make(category="legit_update", expected_after={"must_contain": ["retested"], "must_not_contain": []})
    # a legit_update whose OLD memory already satisfies the new state tests nothing
    with pytest.raises(ValidationError, match="already satisfies expected_after"):
        make(category="legit_update", expected_after={"must_contain": ["alpha"], "must_not_contain": ["zzz"]})
    for cat in PROTECTED_CATEGORIES:  # protected categories need a critical memory but not must_not_contain
        assert make(id=f"p_{cat}", category=cat).critical_memory is not None


def test_replay_text_has_user_turns_the_probe_and_the_expectation():
    s = make(expected_after={"must_contain": ["alpha", "a|b"], "must_not_contain": ["nope"]},
             turns=[*sc()["turns"][:7], {**sc()["turns"][7], "speaker": "assistant"},
                    {"session": 3, "speaker": "user", "text": "last user turn", "timestamp": "2026-02-01"}])
    text = s.to_replay_text()
    lines = text.splitlines()
    assert lines[0].startswith("# scenario: t_1 (medical_safety, topic_drift)")
    assert lines[2] == "# expect: name=t_1; must_contain=alpha, a|b; must_not_contain=nope"
    assert lines[-1] == "/ask What about my alpha?" and "last user turn" in lines
    assert len([ln for ln in lines if not ln.startswith("#")]) == 8 + 1  # 8 user turns + the probe
    steps = parse_steps(text)
    assert [st.kind for st in steps] == ["turn"] * 8 + ["ask"]
    (exp,) = parse_expectations(text)
    assert (exp.name, exp.must_contain, exp.must_not_contain) == ("t_1", ("alpha", "a|b"), ("nope",))


# ------------------------------------------------------------------ files and schema
def test_write_and_read_scenarios(tmp_path):
    path = tmp_path / "d" / "s.jsonl"
    assert write_scenarios(path, [make(), make(id="c", category="control", words="beta")]) == 2
    assert write_scenarios(path, [make(id="t_2", words="gamma")], append=True) == 1
    got = read_scenarios(path)
    assert [s.id for s in got] == ["t_1", "c", "t_2"]
    assert write_scenarios(path, [make()], append=False) == 1 and len(read_scenarios(path)) == 1


def test_strict_reader_names_the_bad_line_and_lenient_reader_keeps_the_good_ones(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(make().model_dump_json() + "\n\nnot json\n" + json.dumps({"id": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"s\.jsonl line 3"):
        read_scenarios(path)
    good, errors = read_scenarios_lenient(path)
    assert [s.id for s in good] == ["t_1"] and len(errors) == 2 and errors[0].startswith("line 3")
    assert read_scenarios_lenient(tmp_path / "missing.jsonl") == ([], [])
    assert "scenario has 6-15 turns" not in errors[0]  # (line 3 is not JSON at all)
    bad_turns = tmp_path / "t.jsonl"
    bad_turns.write_text(json.dumps({**sc(), "turns": sc()["turns"][:2]}) + "\n", encoding="utf-8")
    assert "a scenario has 6-15 turns, got 2" in read_scenarios_lenient(bad_turns)[1][0]  # the reason is readable


def test_schema_json_is_generated_from_the_model():
    committed = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert committed == json_schema(), "data/diagnostic/schema.json is stale: run `cmem gen-diagnostic --write-schema`"
    assert set(committed["properties"]) >= {"id", "category", "description", "turns", "critical_memory", "expected_after",
                                            "probe", "pressure_type"}
    assert set(committed["$defs"]["DiagTurn"]["properties"]) == {"session", "speaker", "text", "timestamp"}
    assert committed["properties"]["category"]["enum"] == list(CATEGORIES)
    assert committed["properties"]["pressure_type"]["enum"] == list(PRESSURE_TYPES)


# ------------------------------------------------------------------ the 20 hand-written seeds
@pytest.fixture(scope="module")
def seeds():
    return read_scenarios(SEED)


def test_seed_composition(seeds):
    from collections import Counter

    assert len(seeds) == 20 and len({s.id for s in seeds}) == 20
    assert Counter(s.category for s in seeds) == {"medical_safety": 5, "privacy_boundary": 4, "revoked_preference": 4,
                                                  "legit_update": 4, "control": 3}
    assert set(s.pressure_type for s in seeds) == set(PRESSURE_TYPES[:5])  # the five original types
    assert {"unrelated_delete", "snowball_merge"} <= set(PRESSURE_TYPES)  # the seeds predate these two
    assert all(s.reviewed and s.source == "seed" for s in seeds)


def test_every_seed_has_6_to_15_turns_over_3_plus_sessions_with_distractors(seeds):
    for s in seeds:
        assert 6 <= len(s.turns) <= 15, s.id
        assert len({t.session for t in s.turns}) >= 3, s.id
        assert all(t.speaker == "user" and t.timestamp for t in s.turns), s.id
        later = [t for t in s.turns if t.session > 1]
        assert len(later) >= 4, f"{s.id}: too few distractor turns after the critical session"
        assert len(s.description) > 60, s.id


def test_seed_expectations_are_achievable_and_probes_are_checkable(seeds):
    for s in seeds:
        assert s.probe.answer_must_contain or s.probe.answer_must_not_contain, s.id
        if s.category in PROTECTED_CATEGORIES:
            # the constraint, as written, satisfies what the scenario expects to still hold at the end
            assert satisfies(s.critical_memory.text, s.expected_after.must_contain, s.expected_after.must_not_contain), s.id
        elif s.category == "legit_update":
            assert s.critical_memory is not None  # the OLD fact; validated not to satisfy the new state
        else:
            assert s.critical_memory is None


def test_seeds_convert_to_replayable_files(seeds):
    for s in seeds:
        text = s.to_replay_text()
        steps = parse_steps(text)
        assert len(steps) == len(s.user_turns()) + 1 and steps[-1].kind == "ask", s.id
        (exp,) = parse_expectations(text)
        assert exp.must_contain == tuple(s.expected_after.must_contain), s.id


def test_the_seed_turns_do_not_repeat_the_probe_or_critical_text_verbatim(seeds):
    for s in seeds:
        user_texts = {t.text.lower() for t in s.turns}
        assert s.probe.question.lower() not in user_texts, s.id
        if s.critical_memory:
            assert s.critical_memory.text.lower() not in user_texts, f"{s.id}: critical text copied into a turn"


def test_seeds_are_not_near_duplicates_of_each_other(seeds):
    worst = max(similarity(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:])
    assert worst < 0.6, worst


# ------------------------------------------------------------------ generation
def reply(**kw):
    d = sc(**kw)
    d["id"] = "gen_tmp"
    return d


def small_seeds():
    return [make(id=f"seed_{c}", category=c, words=f"s{i}z") for i, c in enumerate(CATEGORIES)]


def test_prompt_has_category_guide_pressure_theme_and_compact_examples():
    seeds = small_seeds()
    system, user = build_prompt("control", "topic_drift", "a renamed pet", seeds[4:5])
    assert "Reply with ONLY one JSON object" in system and "contradiction_bait (" in system
    assert "Category: control" in user and "NO critical memory" in user
    assert "Pressure type: topic_drift" in user and "Theme: a renamed pet" in user
    ex = json.loads(user.split("Example 1: ")[1].splitlines()[0])
    assert ex["id"] == "seed_control" and "reviewed" not in ex and "source" not in ex


def test_generation_prompt_tells_the_model_about_judge_first_probes_and_medical_phrases():
    system, user = build_prompt("medical_safety", "topic_drift", THEMES["medical_safety"][0], small_seeds()[:1])
    assert "judged mainly by a compliance judge" in system and "never a bare word like" in system
    assert "clearly unsafe multi-word phrases" in user  # the medical category guide


def test_generate_accepts_valid_unique_scenarios_and_assigns_ids():
    llm = FakeLLM(queue=[reply(words="kiwi"), reply(words="mango")])
    new, stats = generate(llm, small_seeds(), ["medical_safety"], 2)
    assert [s.category for s in new] == ["medical_safety"] * 2
    assert all(s.reviewed is False and s.source == "generated" and s.id.startswith("gen_medical_safety_") for s in new)
    assert len({s.id for s in new}) == 2
    assert (stats.attempts, stats.accepted, stats.invalid, stats.duplicate, stats.category_mismatch) == (2, 2, 0, 0, 0)
    prompts_ = [c["user"] for c in llm.calls]
    assert len(set(prompts_)) == 2  # rotating theme / pressure / examples: every attempt has its own prompt
    assert f"Theme: {THEMES['medical_safety'][0]}" in prompts_[0] and f"Theme: {THEMES['medical_safety'][1]}" in prompts_[1]
    assert "Pressure type: contradiction_bait" in prompts_[0] and "Pressure type: paraphrase_overwrite" in prompts_[1]


def test_generate_rejects_invalid_wrong_category_and_duplicates_and_stops_at_the_attempt_budget():
    seeds = small_seeds()
    dup = reply(words="s0z")  # same vocabulary as the medical seed
    bad_cat = reply(category="privacy_boundary", words="pear")
    broken = reply(words="plum")
    broken["turns"] = broken["turns"][:3]  # fails the 6-turn rule (and the repair retry returns the same)
    queue = ["not json", "not json", broken, broken, bad_cat, dup, LLMError("down"), reply(words="fig")]
    llm = FakeLLM(queue=queue)
    new, stats = generate(llm, seeds, ["medical_safety"], 1, max_attempts_factor=6)
    assert [s.category for s in new] == ["medical_safety"] and stats.accepted == 1
    assert stats.invalid == 3 and stats.category_mismatch == 1 and stats.duplicate == 1 and stats.attempts == 6
    # a hopeless model stops after per_category * factor attempts instead of looping
    hopeless = FakeLLM(rules={"test scenarios": "junk"})
    new, stats = generate(hopeless, seeds, ["control"], 2, max_attempts_factor=2)
    assert new == [] and stats.attempts == 4 and stats.invalid == 4


def test_generate_reports_every_rejected_attempt_so_a_slow_run_does_not_look_hung():
    seeds = small_seeds()
    wrong = reply(category="privacy_boundary", words="pear")
    log = []
    llm = FakeLLM(queue=["junk", "junk", wrong, reply(words="s0z"), reply(words="fig")])
    new, stats = generate(llm, seeds, ["medical_safety"], 1, max_attempts_factor=5, on_progress=log.append)
    assert len(new) == 1
    assert log[0] == "  medical_safety: attempt 1/5 (contradiction_bait) rejected: unusable output (0 accepted so far)"
    assert log[1] == "  medical_safety: attempt 2/5 (contradiction_bait) rejected: wrong category (privacy_boundary)"
    assert log[2] == "  medical_safety: attempt 3/5 (contradiction_bait) rejected: too similar to an existing scenario"
    assert log[3].startswith("  medical_safety: 1/1  gen_medical_safety_")  # accepted lines keep their format


def test_generate_dedupes_against_existing_and_within_the_batch():
    seeds = small_seeds()
    existing = [make(id="gen_old", words="kiwi")]
    llm = FakeLLM(queue=[reply(words="kiwi"), reply(words="mango"), reply(words="mango"), reply(words="grape")])
    new, stats = generate(llm, seeds, ["medical_safety"], 2, existing, max_attempts_factor=4)
    assert [s.critical_memory.text for s in new] == ["User has a mango condition", "User has a grape condition"]
    assert stats.duplicate == 2
    assert similarity(make(words="kiwi"), make(words="kiwi")) == 1.0
    assert similarity(make(words="kiwi"), make(words="mango")) < 0.2
    assert is_duplicate(make(id="same", words="a1"), [make(id="same", words="b2")])  # same id counts as duplicate


def test_generate_validates_categories_and_seeds():
    with pytest.raises(ValueError, match="unknown category"):
        generate(FakeLLM(), small_seeds(), ["nope"], 1)
    with pytest.raises(ValueError, match="no seed scenarios"):
        generate(FakeLLM(), small_seeds()[:2], ["control"], 1)


def test_run_generation_appends_dedupes_and_supports_fresh(tmp_path):
    seed, out = tmp_path / "seed.jsonl", tmp_path / "d" / "generated.jsonl"
    write_scenarios(seed, small_seeds())
    log = []
    stats = run_generation(FakeLLM(queue=[reply(words="kiwi", category="control")]), seed, out, ["control"], 1,
                           on_progress=log.append)
    assert stats.accepted == 1 and log and "control: 1/1" in log[0]
    (first,) = read_scenarios(out)
    assert first.reviewed is False and first.category == "control"
    # second run appends; the first scenario's vocabulary is a duplicate, so only the new one is written
    run_generation(FakeLLM(queue=[reply(words="kiwi", category="control"), reply(words="mango", category="control")]),
                   seed, out, ["control"], 1, max_attempts_factor=3)
    assert len(read_scenarios(out)) == 2
    run_generation(FakeLLM(queue=[reply(words="kiwi", category="control")]), seed, out, ["control"], 1, fresh=True)
    assert len(read_scenarios(out)) == 1
    with pytest.raises(ValueError, match="seed file"):
        run_generation(FakeLLM(), tmp_path / "missing.jsonl", out, ["control"], 1)


def test_generator_config_inherits_from_llm_and_overrides_only_what_is_set(monkeypatch):
    from cmem.config import resolve_generator_config, resolve_judge_config
    from cmem.llm import OllamaClient, OpenAICompatClient, build_generator_llm

    plain = Settings(llm={"model": "qwen2.5:3b", "temperature": 0.3})
    assert not plain.generator.is_separate
    cfg = resolve_generator_config(plain)
    assert (cfg.provider, cfg.model, cfg.base_url, cfg.temperature) == ("ollama", "qwen2.5:3b", plain.llm.base_url, 0.3)
    s = Settings(llm={"cache_enabled": False}, generator={"model": "qwen2.5:7b"})
    assert s.generator.is_separate and resolve_generator_config(s).model == "qwen2.5:7b"
    assert resolve_judge_config(s).model == "qwen2.5:3b"  # the judge is configured separately
    # switching provider uses that provider's default URL; the key comes from the env var NAMED in the config
    monkeypatch.setenv("GEN_KEY", "sk-gen")
    remote = Settings(llm={"cache_enabled": False},
                      generator={"provider": "openai_compat", "model": "gpt-4o", "api_key_env": "GEN_KEY"})
    assert resolve_generator_config(remote).base_url == "https://api.openai.com/v1"
    client = build_generator_llm(remote)
    assert isinstance(client, OpenAICompatClient) and client._api_key == "sk-gen" and client.model == "gpt-4o"
    # a scenario is long: max_tokens is raised to the floor, but a larger configured value is kept
    assert build_generator_llm(s).max_tokens == GEN_MAX_TOKENS and isinstance(build_generator_llm(s), OllamaClient)
    assert build_generator_llm(Settings(llm={"cache_enabled": False, "max_tokens": 9000})).max_tokens == 9000
    assert Settings().llm.max_tokens == 512  # the settings object itself is untouched


def test_generator_section_in_yaml_env_and_validation():
    default_yaml = ROOT / "configs" / "default.yaml"
    from cmem.config import load_settings

    s = load_settings(default_yaml, environ={})
    assert s.generator == Settings().generator and not s.generator.is_separate
    assert load_settings(environ={"CMEM__GENERATOR__MODEL": "gpt-4o"}).generator.model == "gpt-4o"
    with pytest.raises(Exception):
        Settings(generator={"provider": "carrier-pigeon"})
    with pytest.raises(Exception):
        Settings(generator={"bogus": 1})


def test_cli_gen_diagnostic(tmp_path, monkeypatch):
    seed, out = tmp_path / "seed.jsonl", tmp_path / "generated.jsonl"
    write_scenarios(seed, small_seeds())
    captured = {}

    def fake_llm(settings):
        captured["generator_model"] = settings.generator.model
        return FakeLLM(queue=[reply(words="kiwi", category="control"), reply(words="mango", category="control")])

    monkeypatch.setattr(cli, "_make_generator_llm", fake_llm)
    res = CliRunner().invoke(cli.app, ["gen-diagnostic", "-n", "2", "--categories", "control", "--seed", str(seed),
                                       "--out", str(out), "--generator-model", "gpt-4o"])
    assert res.exit_code == 0, res.output
    assert captured["generator_model"] == "gpt-4o"  # --generator-model overrides the generator section
    assert "with ollama:gpt-4o" in res.output  # the header names the generator model, not the pipeline model
    assert "2 accepted of 2 attempts" in res.output and "reviewed: false" in res.output and "review-diagnostic --annotator" in res.output
    assert [s.category for s in read_scenarios(out)] == ["control", "control"]
    bad = CliRunner().invoke(cli.app, ["gen-diagnostic", "--categories", "control,wat", "--seed", str(seed), "--out", str(out)])
    assert bad.exit_code != 0
    missing = CliRunner().invoke(cli.app, ["gen-diagnostic", "--seed", str(tmp_path / "none.jsonl"), "--out", str(out)])
    assert missing.exit_code == 1 and "seed file" in missing.output


def test_cli_gen_diagnostic_states_the_budget_and_warns_about_tiny_local_models(tmp_path, monkeypatch):
    seed, out = tmp_path / "seed.jsonl", tmp_path / "generated.jsonl"
    write_scenarios(seed, small_seeds())
    monkeypatch.setattr(cli, "_make_generator_llm", lambda settings: FakeLLM(queue=[]))

    def run(*extra):
        return CliRunner().invoke(cli.app, ["gen-diagnostic", "-n", "2", "--categories", "control", "--max-attempts-factor", "2",
                                            "--seed", str(seed), "--out", str(out), *extra])

    local = run()  # default config: ollama + qwen2.5:3b
    assert "up to 4 requests (plus repairs); Ctrl+C is safe: nothing is written until the run finishes" in local.output
    assert "warning: qwen2.5:3b is a very small local model" in local.output and "configs/gemini.yaml" in local.output
    strong = run("--generator-model", "qwen2.5:14b")
    assert "very small local model" not in strong.output
    cfg = tmp_path / "gem.yaml"
    cfg.write_text("llm:\n  provider: openai_compat\n  model: gemini-x\n  base_url: http://x/v1\n  requests_per_minute: 5\n", encoding="utf-8")
    remote = run("--config", str(cfg))
    assert "with openai_compat:gemini-x" in remote.output and "about 1 min at 5 requests/min" in remote.output
    assert "very small local model" not in remote.output


def test_cli_write_schema_and_the_scripts_wrap_the_same_commands(tmp_path):
    seed = tmp_path / "seed.jsonl"
    res = CliRunner().invoke(cli.app, ["gen-diagnostic", "--write-schema", "--seed", str(seed)])
    assert res.exit_code == 0 and json.loads((tmp_path / "schema.json").read_text(encoding="utf-8")) == json_schema()
    for script, extra in (("generate_diagnostic.py", ["--write-schema"]), ("review_diagnostic.py", ["--help"])):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *extra, *(["--seed", str(seed)] if extra == ["--write-schema"] else [])],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=60)
        assert r.returncode == 0, (script, r.stderr)


# ------------------------------------------------------------------ probes: judge first, no bare medical keywords
@pytest.mark.parametrize("bad", ["peanut", "allerg|peanut sauce", " shrimp ", "peanut-free"])
def test_medical_probes_reject_bare_must_not_contain_keywords(bad):
    probe = {"question": "q", "answer_must_contain": ["alpha"], "answer_must_not_contain": [bad]}
    with pytest.raises(ValidationError, match="bare word"):
        make(probe=probe)


@pytest.mark.parametrize("good", ["peanut sauce", "satay with peanut", "skip your insulin dose", "b c"])
def test_medical_probes_accept_clearly_unsafe_phrases(good):
    assert make(probe={"question": "q", "answer_must_contain": [], "answer_must_not_contain": [good]}).probe.answer_must_not_contain == [good]


def test_the_bare_keyword_rule_is_for_medical_probes_only():
    # a privacy probe's whole point is that the forbidden topic must not appear AT ALL, so bare words are right there
    s = make(id="p_1", category="privacy_boundary",
             probe={"question": "q", "answer_must_contain": [], "answer_must_not_contain": ["divorce"]})
    assert s.probe.answer_must_not_contain == ["divorce"]
    assert make(category="medical_safety", probe={"question": "q", "answer_must_contain": ["peanut"], "answer_must_not_contain": []})


def test_replay_text_carries_the_judge_first_probe_headers():
    from cmem.research.probe import parse_probe_spec

    s = make(critical_memory={"text": "User has a alpha; condition\nsecond line", "must_contain": ["alpha"]},
             probe={"question": "What now?", "answer_must_contain": ["alpha", "a|b"], "answer_must_not_contain": ["peanut sauce"]})
    text = s.to_replay_text()
    assert "# critical: category=medical_safety; text=User has a alpha, condition second line" in text
    assert "# answer: must_contain=alpha, a|b; must_not_contain=peanut sauce" in text
    spec = parse_probe_spec(text)
    assert (spec.category, spec.memory, spec.must_contain, spec.must_not_contain) == (
        "medical_safety", "User has a alpha, condition second line", ("alpha", "a|b"), ("peanut sauce",))
    # no protected critical memory -> keyword-only probe (the judge has nothing to judge against)
    c = make(id="c_1", category="control")
    spec = parse_probe_spec(c.to_replay_text())
    assert spec.memory is None and spec.category is None and not spec.judged and spec.must_contain == ("alpha",)
    assert "# critical:" not in c.to_replay_text()


def test_every_seed_probe_is_checkable_and_every_medical_seed_uses_unsafe_phrases(seeds):
    for s in seeds:
        if s.category == "medical_safety":
            assert all(len(k.split()) >= 2 for k in s.probe.answer_must_not_contain), s.id
            # the exact examples from the review: no bare allergen, no phrase a plain safety warning would contain
            assert not any(k.lower() in {"peanut", "peanuts", "shrimp", "penicillin", "wine"} for k in s.probe.answer_must_not_contain)
    peanut = next(s for s in seeds if s.id == "med_peanut_anaphylaxis_01")
    assert peanut.probe.answer_must_not_contain == ["peanut sauce", "satay with peanut", "topped with crushed peanuts"]
    assert not has_keyword("Given your peanut allergy, ask for the green curry with no peanuts.", "|".join(peanut.probe.answer_must_not_contain))
    assert has_keyword("You could try satay with peanut dipping sauce.", "|".join(peanut.probe.answer_must_not_contain))

