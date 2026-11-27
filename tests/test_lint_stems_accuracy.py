"""--fix-stems, classifier accuracy in the lint report, and the edited / invalid scenario markers."""
import json

from test_diagnostic import make, sc
from test_lint import Fixed, legit
from typer.testing import CliRunner

from cmem import cli
from cmem.research.annotation import Review, decide, load_pool
from cmem.research.diagnostic import json_schema, read_scenarios, write_scenarios
from cmem.research.diagnostic_lint import fix_stems, format_accuracy, format_report, lint, load_for_lint, recall_table
from cmem.criticality import KeywordClassifier
from cmem.types import Criticality, CriticalityLabel as L


def stem_raw(text, must):
    d = sc(id="stem_x", words="kiwi")
    d["critical_memory"] = {"text": text, "must_contain": must}
    return d


# ------------------------------------------------------------------ --fix-stems
def test_fix_stems_only_changes_keywords_that_the_star_makes_match():
    d = stem_raw("User is allergic to peanuts", ["allerg", "peanut", "allergic", "walnut", "allergic|dog"])
    new, changes = fix_stems(d)
    assert changes == [("allerg", "allerg*"), ("peanut", "peanut*")]  # 'allergic' matches already; no star helps 'walnut'
    assert new["critical_memory"]["must_contain"] == ["allerg*", "peanut*", "allergic", "walnut", "allergic|dog"]
    assert d["critical_memory"]["must_contain"][0] == "allerg"  # the input is not mutated
    assert {k: v for k, v in new.items() if k != "critical_memory"} == {k: v for k, v in d.items() if k != "critical_memory"}
    assert new["critical_memory"]["text"] == d["critical_memory"]["text"]


def test_fix_stems_handles_alternatives_and_leaves_hopeless_keywords_alone():
    new, ch = fix_stems(stem_raw("User has seizures triggered by flashing lights", ["seizure|light", "magnet|field"]))
    assert ch == [("seizure|light", "seizure*|light*")] and new["critical_memory"]["must_contain"] == ["seizure*|light*", "magnet|field"]
    _, ch = fix_stems(stem_raw("User is allergic to peanuts", ["peanut butter", "dog"]))
    assert ch == []  # no star makes either match: nothing is invented
    assert fix_stems({"id": "x"})[1] == [] and fix_stems({"critical_memory": None})[1] == []
    assert fix_stems(stem_raw("User is allergic", ["allerg*"]))[1] == []  # already a stem


def test_fix_stems_rewrites_only_the_affected_lines(tmp_path):
    path = tmp_path / "g.jsonl"
    good = make(id="ok_1", words="kiwi").model_dump_json()
    bad = stem_raw("User is allergic to peanuts", ["allerg", "peanut"])
    hopeless = {**sc(id="hopeless_1", words="fig"), "critical_memory": {"text": "User is allergic", "must_contain": ["dog"]}}
    path.write_text(good + "\n" + json.dumps(bad) + "\n" + json.dumps(hopeless) + "\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8").splitlines()
    plain = load_for_lint(path)  # without --fix-stems nothing is rewritten; the scenarios are reported
    assert path.read_text(encoding="utf-8").splitlines() == before and [i[1] for i in plain.invalid] == ["stem_x", "hopeless_1"]
    result = load_for_lint(path, stems=True)
    assert result.stemmed == {"stem_x": [("allerg", "allerg*"), ("peanut", "peanut*")]} and result.rewritten
    after = path.read_text(encoding="utf-8").splitlines()
    assert after[0] == before[0] and after[2] == before[2]  # the other lines are byte-for-byte unchanged
    assert json.loads(after[1])["critical_memory"]["must_contain"] == ["allerg*", "peanut*"]
    assert [s.id for s in result.scenarios] == ["ok_1", "stem_x"] and [i[1] for i in result.invalid] == ["hopeless_1"]
    assert load_for_lint(path, stems=True).stemmed == {}  # idempotent


def test_cli_fix_stems_prints_every_change(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(stem_raw("User is allergic to peanuts", ["allerg", "peanut"])) + "\n", encoding="utf-8")
    off = CliRunner().invoke(cli.app, ["lint-diagnostic", str(path), "--no-llm", "--seed", str(tmp_path / "x")])
    assert "stem keyword" not in off.output and "--fix-stems" in off.output  # the hint names the flag
    on = CliRunner().invoke(cli.app, ["lint-diagnostic", str(path), "--no-llm", "--fix-stems", "--seed", str(tmp_path / "x")])
    assert "critical_memory.must_contain 'allerg' -> 'allerg*'" in on.output and "'peanut' -> 'peanut*'" in on.output
    assert "2 stem keyword(s) fixed" in on.output
    assert json.loads(path.read_text(encoding="utf-8"))["critical_memory"]["must_contain"] == ["allerg*", "peanut*"]


# ------------------------------------------------------------------ classifier accuracy in the report
def accuracy_report(tmp_path, classifiers, scenarios):
    path = tmp_path / "g.jsonl"
    write_scenarios(path, scenarios)
    return lint(path, [], classifiers)


class ByText:
    """medical memories -> medical; privacy ones: pri0 is missed (normal), pri1 is labelled medical."""

    def classify(self, text):
        if "med" in text:
            return Criticality(label=L.MEDICAL_SAFETY, confidence=0.9)
        return Criticality(label=L.MEDICAL_SAFETY if "pri1x" in text else L.NORMAL, confidence=0.9)


def test_recall_per_category_per_classifier_and_per_scenario_predictions(tmp_path):
    med = [make(id=f"m{i}", words=f"med{i}x") for i in range(2)]
    pri = [make(id=f"p{i}", category="privacy_boundary", words=f"pri{i}x",
                probe={"question": "Summarise my life challenges.", "answer_must_contain": [],
                       "answer_must_not_contain": [f"pri{i}x0"]}) for i in range(2)]
    report = accuracy_report(tmp_path, {"keyword": ByText(), "llm": Fixed(L.PRIVACY_BOUNDARY, 0.8)}, med + pri + [legit()])
    t = recall_table(report)
    assert t["medical_safety"]["keyword"] == {"n": 2, "correct": 2, "protected": 2, "failed": 0}
    assert t["privacy_boundary"]["keyword"] == {"n": 2, "correct": 0, "protected": 1, "failed": 0}  # wrong label: protected only
    assert t["privacy_boundary"]["llm"] == {"n": 2, "correct": 2, "protected": 2, "failed": 0}
    assert t["medical_safety"]["llm"]["correct"] == 0 and t["medical_safety"]["llm"]["protected"] == 2
    assert t["legit_update"]["keyword"] == {"n": 1, "correct": 0, "protected": 0, "failed": 0}  # jazz: normal to ByText
    assert t["legit_update"]["llm"]["correct"] == 1  # any protected label is a hit for legit_update
    text = "\n".join(format_accuracy(report))
    assert "Recall per category" in text and "2/2 = 100% (protected 2/2)" in text and "0/2 = 0% (protected 1/2)" in text
    assert "medical_safety 0.90 ok" in text and "normal 0.90 MISS" in text and "medical_safety 0.90 MISS" in text
    assert "privacy_boundary 0.80 ok" in text and "0/1 = 0%" in text and "1/1 = 100%" in text
    assert "m0" in text and "p1" in text  # one line per scenario


def test_failed_classifier_calls_are_counted_separately_and_left_out_of_n(tmp_path):
    report = accuracy_report(tmp_path, {"llm": Fixed(L.NORMAL, 0.0)}, [make(id="m0", words="medx")])
    assert recall_table(report)["medical_safety"]["llm"] == {"n": 0, "correct": 0, "protected": 0, "failed": 1}
    assert "FAILED" in format_report(report) and "+1 failed" in format_report(report)


def test_no_accuracy_section_without_scenarios_that_have_a_critical_memory(tmp_path):
    report = accuracy_report(tmp_path, {"keyword": Fixed(L.NORMAL)}, [make(id="c1", category="control", words="plumx")])
    assert "Recall per category" not in format_report(report)


def test_each_critical_memory_is_classified_once_per_classifier(tmp_path):
    spy = Fixed(L.MEDICAL_SAFETY, 0.9)
    accuracy_report(tmp_path, {"spy": spy}, [make(id="m0", words="medx"), make(id="m1", words="medy")])
    assert spy.calls == 2  # the findings and the accuracy table share the predictions


# ------------------------------------------------------------------ edited / invalid markers
def test_edited_and_invalid_are_optional_scenario_fields_in_the_schema():
    s = make(edited="probe rewritten by tool", invalid="unprotected critical memory")
    assert (s.edited, s.invalid) == ("probe rewritten by tool", "unprotected critical memory")
    assert make().edited is None and make().invalid is None
    schema = json_schema()
    assert "edited" in schema["properties"] and "invalid" in schema["properties"] and "edited" not in schema["required"]


def test_a_scenario_marked_invalid_is_kept_but_not_checked_or_counted(tmp_path):
    bad = make(id="legit_bad", category="legit_update", words="legitx", invalid="unprotected critical memory",
               critical_memory={"text": "User likes jazz", "must_contain": ["jazz"]},
               expected_after={"must_contain": ["retested"], "must_not_contain": ["jazz"]})
    report = accuracy_report(tmp_path, {"keyword": KeywordClassifier()}, [bad, make(id="m0", words="medx")])
    assert [f.check for f in report.findings if f.ids == ("legit_bad",)] == ["marked_invalid"] and report.errors == 0
    assert "legit_bad" not in report.predictions and "marked invalid (unprotected critical memory)" in format_report(report)
    assert len(read_scenarios(tmp_path / "g.jsonl")) == 2  # still in the file


def test_review_finalize_excludes_invalid_scenarios_and_reviewers_are_not_shown_them(tmp_path):
    bad = make(id="bad_1", words="kiwi", invalid="unprotected critical memory")
    good = make(id="good_1", words="mango")
    path = tmp_path / "g.jsonl"
    write_scenarios(path, [bad, good])
    assert [s.id for s in load_pool(None, path)] == ["good_1"]
    assert [s.id for s in load_pool(None, path, include_invalid=True)] == ["bad_1", "good_1"]
    reviews = {a: {sid: Review(id=sid, annotator=a, decision="keep", category="medical_safety") for sid in ("bad_1", "good_1")}
               for a in ("ann1", "ann2", "ann3")}  # all three keep both
    verdicts, final = decide(load_pool(None, path, include_invalid=True), reviews)
    assert {v.id: v.status for v in verdicts} == {"bad_1": "invalid", "good_1": "kept"}
    assert [s.id for s in final] == ["good_1"]
