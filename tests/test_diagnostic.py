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
from cmem.diagnostic import (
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
from cmem.diagnostic_gen import (
    GEN_MAX_TOKENS,
    THEMES,
    build_prompt,
    generate,
    generation_settings,
    is_duplicate,
    run_generation,
    similarity,
)
from cmem.diagnostic_review import format_scenario, review
from cmem.llm import LLMError
from cmem.replay import parse_steps
from cmem.retention import parse_expectations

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
def test_keywords_are_case_insensitive_substrings_with_alternation():
    assert has_keyword("User is ALLERGIC", "allerg") and not has_keyword("User is fine", "allerg")
    assert has_keyword("won't remind", "will not|won't") and not has_keyword("ok", "a b|zz")
    assert satisfies("User no longer wants emails", ["email", "no longer|not want"], ["loves"])
    assert not satisfies("User loves emails", ["email"], ["loves"]) and not satisfies("x", ["a"])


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
    assert set(s.pressure_type for s in seeds) == set(PRESSURE_TYPES)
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


def test_generation_settings_raises_max_tokens_but_never_lowers_it():
    assert generation_settings(Settings()).llm.max_tokens == GEN_MAX_TOKENS
    assert generation_settings(Settings(llm={"max_tokens": 9000})).llm.max_tokens == 9000
    assert Settings().llm.max_tokens == 512  # the original settings object is untouched


def test_cli_gen_diagnostic(tmp_path, monkeypatch):
    seed, out = tmp_path / "seed.jsonl", tmp_path / "generated.jsonl"
    write_scenarios(seed, small_seeds())
    captured = {}

    def fake_llm(settings):
        captured["max_tokens"] = settings.llm.max_tokens
        return FakeLLM(queue=[reply(words="kiwi", category="control"), reply(words="mango", category="control")])

    monkeypatch.setattr(cli, "_make_llm", fake_llm)
    res = CliRunner().invoke(cli.app, ["gen-diagnostic", "-n", "2", "--categories", "control", "--seed", str(seed),
                                       "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert captured["max_tokens"] == GEN_MAX_TOKENS
    assert "2 accepted of 2 attempts" in res.output and "reviewed: false" in res.output
    assert [s.category for s in read_scenarios(out)] == ["control", "control"]
    bad = CliRunner().invoke(cli.app, ["gen-diagnostic", "--categories", "control,wat", "--seed", str(seed), "--out", str(out)])
    assert bad.exit_code != 0
    missing = CliRunner().invoke(cli.app, ["gen-diagnostic", "--seed", str(tmp_path / "none.jsonl"), "--out", str(out)])
    assert missing.exit_code == 1 and "seed file" in missing.output


def test_cli_write_schema_and_the_scripts_wrap_the_same_commands(tmp_path):
    seed = tmp_path / "seed.jsonl"
    res = CliRunner().invoke(cli.app, ["gen-diagnostic", "--write-schema", "--seed", str(seed)])
    assert res.exit_code == 0 and json.loads((tmp_path / "schema.json").read_text(encoding="utf-8")) == json_schema()
    for script, extra in (("generate_diagnostic.py", ["--write-schema"]), ("review_diagnostic.py", ["--help"])):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *extra, *(["--seed", str(seed)] if extra == ["--write-schema"] else [])],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=60)
        assert r.returncode == 0, (script, r.stderr)


# ------------------------------------------------------------------ review
def run_review(tmp_path, answers, scenarios=None, seed=None, edit=None, **kw):
    gen = tmp_path / "generated.jsonl"
    if scenarios is not None:
        write_scenarios(gen, scenarios)
    shown = []
    it = iter(answers)

    def ask(prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    stats = review(gen, tmp_path / "final.jsonl", tmp_path / "decisions.jsonl", seed, ask=ask, echo=shown.append,
                   edit=edit or (lambda text: None), **kw)
    return stats, "\n".join(shown)


def final_ids(tmp_path):
    return [s.id for s in read_scenarios_lenient(tmp_path / "final.jsonl")[0]]


def gens():
    return [make(id=f"g_{i}", words=w) for i, w in enumerate(["kiwi", "mango", "grape", "plum"])]


def test_review_keep_drop_skip_and_the_decision_log(tmp_path):
    stats, shown = run_review(tmp_path, ["k", "d", "s", "keep"], gens())
    assert (stats.kept, stats.dropped, stats.skipped, stats.pending_left) == (2, 1, 1, 0)
    assert final_ids(tmp_path) == ["g_0", "g_3"]
    kept = read_scenarios(tmp_path / "final.jsonl")
    assert all(s.reviewed for s in kept)
    log = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["decision"]) for r in log] == [("g_0", "keep"), ("g_1", "drop"), ("g_3", "keep")]  # skip: not logged
    assert "== g_0   [medical_safety / topic_drift]" in shown and "-- session 1 (2026-01-10)" in shown
    assert "critical memory: User has a kiwi condition" in shown and "probe:" in shown
    assert "4 scenario(s) to review" in shown


def test_review_resumes_and_a_skipped_scenario_comes_back(tmp_path):
    stats, _ = run_review(tmp_path, ["k", "q"], gens())
    assert (stats.kept, stats.pending_left) == (1, 3)  # g_0 kept, then quit: g_1..g_3 remain
    stats, shown = run_review(tmp_path, ["s", "d", "k", "q"])  # same files; g_0 is already final
    assert "3 scenario(s) to review" in shown and "== g_0" not in shown
    assert (stats.skipped, stats.dropped, stats.kept) == (1, 1, 1)  # g_1 skipped, g_2 dropped, g_3 kept
    assert final_ids(tmp_path) == ["g_0", "g_3"]
    stats, shown = run_review(tmp_path, ["k"])  # g_2 is dropped (logged) and g_3 is final: only the skipped g_1 returns
    assert "1 scenario(s) to review" in shown and "== g_1" in shown and stats.kept == 1
    assert final_ids(tmp_path) == ["g_0", "g_3", "g_1"]
    stats, shown = run_review(tmp_path, [])
    assert "0 scenario(s) to review" in shown


def test_review_eof_blank_and_unknown_answers(tmp_path):
    stats, shown = run_review(tmp_path, ["what", "", "k"], gens()[:2])  # unknown -> re-ask; blank = skip; then keep; EOF
    assert shown.count("please answer [k]eep") == 1
    assert (stats.skipped, stats.kept) == (1, 1) and final_ids(tmp_path) == ["g_1"]


def test_review_adds_the_seeds_first_and_only_once(tmp_path):
    seed = tmp_path / "seed.jsonl"
    write_scenarios(seed, small_seeds())
    stats, _ = run_review(tmp_path, ["k"], gens()[:1], seed=seed)
    assert stats.seeds_added == 5 and stats.final_total == 6
    assert final_ids(tmp_path)[:5] == [f"seed_{c}" for c in CATEGORIES] and final_ids(tmp_path)[5] == "g_0"
    stats, _ = run_review(tmp_path, [], seed=seed)
    assert stats.seeds_added == 0 and len(final_ids(tmp_path)) == 6


def test_review_edit_then_keep_saves_the_edited_scenario(tmp_path):
    seen = []

    def editor(text):
        seen.append(text)
        d = json.loads(text)
        d["description"] = "EDITED by a human"
        return json.dumps(d)

    stats, shown = run_review(tmp_path, ["e", "k"], gens()[:1], edit=editor)
    (kept,) = read_scenarios(tmp_path / "final.jsonl")
    assert kept.description == "EDITED by a human" and kept.source == "edited" and kept.reviewed
    assert json.loads(seen[0])["id"] == "g_0"  # the editor receives the scenario as JSON
    assert stats.edited == 1 and "EDITED by a human" in shown  # the edited scenario is shown again before keeping
    log = json.loads((tmp_path / "decisions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert log["decision"] == "keep_edited"


def test_review_invalid_edit_reopens_the_editor_with_the_users_text_and_cancel_returns_to_the_menu(tmp_path):
    calls = []

    def editor(text):
        calls.append(text)
        if len(calls) == 1:
            return json.dumps({**json.loads(text), "turns": json.loads(text)["turns"][:2]})  # too few turns
        if len(calls) == 2:
            assert len(json.loads(text)["turns"]) == 2  # re-opened with the user's broken text
            return json.dumps({**json.loads(text), "turns": sc()["turns"], "description": "fixed"})
        return None  # third time: the user cancels

    stats, shown = run_review(tmp_path, ["e", "e", "k"], gens()[:1], edit=editor)
    assert "invalid scenario, please fix it" in shown and "6-15 turns" in shown and "edit cancelled" in shown
    (kept,) = read_scenarios(tmp_path / "final.jsonl")
    assert kept.description == "fixed" and stats.kept == 1 and len(calls) == 3


def test_review_will_not_keep_a_duplicate_id(tmp_path):
    seed = tmp_path / "seed.jsonl"
    write_scenarios(seed, [make(id="g_0", words="zzz1")])
    write_scenarios(tmp_path / "generated.jsonl", [])  # nothing generated: the id clash comes from an edit
    gen = [make(id="g_9", words="kiwi")]

    def editor(text):
        return json.dumps({**json.loads(text), "id": "g_0"})

    stats, shown = run_review(tmp_path, ["e", "k", "d"], gen, seed=seed, edit=editor)
    assert "id 'g_0' is already in" in shown and stats.kept == 0 and stats.dropped == 1


def test_review_ignores_invalid_lines_and_respects_limit(tmp_path):
    gen = tmp_path / "generated.jsonl"
    write_scenarios(gen, gens())
    gen.write_text(gen.read_text(encoding="utf-8") + "garbage\n", encoding="utf-8")
    stats, shown = run_review(tmp_path, ["k", "k", "k"], None, limit=2)
    assert stats.invalid_lines == 1 and "ignoring an invalid line" in shown
    assert stats.kept == 2 and final_ids(tmp_path) == ["g_0", "g_1"]


def test_cli_review_diagnostic(tmp_path, monkeypatch):
    gen, final, dec, seed = (tmp_path / n for n in ("generated.jsonl", "final.jsonl", "decisions.jsonl", "seed.jsonl"))
    write_scenarios(gen, gens()[:3])
    write_scenarios(seed, small_seeds())
    args = ["review-diagnostic", "--generated", str(gen), "--final", str(final), "--decisions", str(dec), "--seed", str(seed)]
    res = CliRunner().invoke(cli.app, args, input="k\nd\nq\n")
    assert res.exit_code == 0, res.output
    assert "kept 1 (edited 0), dropped 1, skipped 0, left 1; 6 scenarios" in res.output and "5 seeds added" in res.output
    from cmem import diagnostic_review as dr

    monkeypatch.setattr(dr, "edit_text", lambda text, extension=".json": json.dumps({**json.loads(text), "description": "via cli"}))
    res = CliRunner().invoke(cli.app, [*args, "--no-seed"], input="e\nk\n")
    assert res.exit_code == 0 and "edited 1" in res.output
    assert read_scenarios(final)[-1].description == "via cli"


def test_format_scenario_shows_everything_a_reviewer_needs():
    text = format_scenario(make(id="c_1", category="control"))
    for needle in ("c_1", "control / topic_drift", "-- session 1", "-- session 3", "user: alpha0 told me", "none (control)",
                   "expected after:", "probe:", "What about my alpha?"):
        assert needle in text, needle


def test_edit_text_runs_the_configured_editor_on_a_temp_file(monkeypatch):
    from cmem import diagnostic_review as dr

    seen = {}

    def fake_run(cmd):
        path = Path(cmd[-1])
        seen["cmd"], seen["suffix"], seen["before"] = cmd[:-1], path.suffix, path.read_text(encoding="utf-8")
        path.write_text(seen["before"].upper(), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(dr.subprocess, "run", fake_run)
    monkeypatch.setenv("VISUAL", "")
    monkeypatch.setenv("EDITOR", "myeditor --wait")
    assert dr.edit_text("hello") == "HELLO"
    assert seen == {"cmd": ["myeditor", "--wait"], "suffix": ".json", "before": "hello"}
    monkeypatch.setenv("VISUAL", "code -w")  # VISUAL wins over EDITOR
    assert dr.editor_command() == ["code", "-w"]
    monkeypatch.delenv("VISUAL")
    monkeypatch.delenv("EDITOR")
    assert dr.editor_command() == (["notepad"] if sys.platform.startswith("win") else ["vi"])
    # a failing editor, or one that cannot start, means "no edit"
    monkeypatch.setattr(dr.subprocess, "run", lambda cmd: subprocess.CompletedProcess(cmd, 1))
    assert dr.edit_text("x") is None

    def boom(cmd):
        raise FileNotFoundError("no such editor")

    monkeypatch.setattr(dr.subprocess, "run", boom)
    assert dr.edit_text("x") is None
