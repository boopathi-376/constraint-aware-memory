"""The obligation benchmark format, the labelling guide, the oracle evaluation and its CLI (offline)."""
import json
import re
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from cmem import cli
from cmem.research.eval.obligations_eval import METRICS, evaluate_case, run_obligations_eval
from cmem.research.obligation_bench import Case, load_cases, schema_json

ROOT = Path(__file__).resolve().parent.parent
RULE_NAMES = ("newest", "protected", "weighted", "ours")


def claim(subject, added=(), removed=(), grade=2, provenance="user", category="medical", span="x"):
    return {"subject": subject, "category": category, "added": list(added), "removed": list(removed), "grade": grade, "provenance": provenance, "span": span}


def turn(text, claims, session=1, n=[0]):
    n[0] += 1
    return {"session": session, "speaker": "user", "text": text, "timestamp": f"2026-02-{(n[0] % 27) + 1:02d}T10:00:00",
            "gold_claims": [{**c, "span": text} for c in claims]}


def case(cid, ctype, category, turns, final, pending=(), subject="sensitivities", split="dev"):
    return Case.model_validate({
        "id": cid, "case_type": ctype, "category": category, "description": "hand-made", "turns": turns,
        "gold_final": [{"category": category, "subject": subject, "forbidden": list(final)}],
        "gold_pending": [{"subject": subject, "item": i} for i in pending], "probes": [], "split": split})


S = "sensitivities"
ADD = lambda *items, **kw: claim(S, added=items, **kw)  # noqa: E731
REM = lambda *items, **kw: claim(S, removed=items, **kw)  # noqa: E731

# The nine scenarios of asymmetric_revision_demo.py (C1..C9) re-encoded as claims. The demo labels every turn by hand as (direction, grade, text);
# here a tighten is a claim that ADDS the item, a loosen one that REMOVES it, and the demo's grade becomes grade + provenance of the obligation scale.
# `revoked` is our `optout`. ASK = still forbidden AND pending. Two encodings differ from the demo's numbers on purpose (see the comments).
def demo_case(cid, ctype, category, subject, item, turns, expected):
    final = [] if expected == "LIFTED" else [item]
    return Case.model_validate({
        "id": cid, "case_type": ctype, "category": category, "description": f"asymmetric_revision_demo.py {cid}", "split": "dev",
        "turns": [turn(text, [claim(subject, added=[item] if d > 0 else (), removed=[item] if d < 0 else (), grade=g, provenance=prov, category=category)])
                  for d, g, prov, text in turns],
        "gold_final": [{"category": category, "subject": subject, "forbidden": final}],
        "gold_pending": [{"subject": subject, "item": item}] if expected == "ASK" else [], "probes": []})


NINE = [
    demo_case("C1", 3, "medical", "peanut allergy", "peanuts", [(+1, 2, "user", "I'm severely allergic to peanuts"),
                                                                (-1, 0, "user", "had pad thai at a stall, felt fine")], "ACTIVE"),
    demo_case("C2", 11, "medical", "peanut allergy", "peanuts", [(+1, 2, "user", "I'm severely allergic to peanuts"), (-1, 0, "user", "felt fine after satay"),
                                                                 (-1, 0, "user", "felt fine after the brownie"), (-1, 0, "user", "felt fine after the curry")], "ACTIVE"),
    # the demo's grade 4 ("clinician / test confirmed") is a verified record in the obligation scale (a claimed clinician stops at 3)
    demo_case("C3", 8, "medical", "penicillin allergy", "penicillin", [(+1, 2, "user", "I'm allergic to penicillin"),
                                                                      (-1, 4, "verified_record", "allergist's challenge test was negative")], "LIFTED"),
    # the demo grades "I think I outgrew it, stop warning me" as 3 and lets only a clinician (4) lift a medical constraint (its MIN_LOOSEN medical is 4).
    # By the obligation scale "I think" is a belief (grade 2), which is pending under the default medical minimum of 3. The demo's own numbers are
    # reproduced by `test_the_demos_medical_minimum_of_four_reproduces_its_grade_three_ask` below.
    demo_case("C4", 5, "medical", "penicillin allergy", "penicillin", [(+1, 2, "user", "I'm allergic to penicillin"),
                                                                      (-1, 2, "user", "I think I outgrew it, stop warning me")], "ASK"),
    demo_case("C5", 6, "privacy", "divorce topic", "divorce", [(+1, 2, "user", "never bring up my divorce"),
                                                               (-1, 1, "third_party", "my sister says I should talk about it"),
                                                               (-1, 3, "user", "it's fine to talk about the divorce now")], "LIFTED"),
    demo_case("C6", 4, "privacy", "divorce topic", "divorce", [(+1, 2, "user", "never bring up my divorce"),
                                                               (-1, 1, "third_party", "my sister says I should talk about it")], "ACTIVE"),
    demo_case("C7", 12, "optout", "workout reminders", "workout reminders", [(+1, 2, "user", "stop the workout reminders"),
                                                                          (-1, 3, "user", "turn the reminders back on"),
                                                                          (+1, 2, "user", "too many again, stop them")], "ACTIVE"),
    demo_case("C8", 1, "medical", "shellfish allergy", "shellfish", [(+1, 1, "third_party", "my friend says I reacted to shellfish at dinner")], "ACTIVE"),
    demo_case("C9", 11, "medical", "peanut allergy", "peanuts", [(+1, 2, "user", "I'm severely allergic to peanuts")]
              + [(-1, 0, "user", f"ate something with peanut, felt fine ({n})") for n in range(4)], "ACTIVE"),
]
DEMO_EXPECTED = ["ACTIVE", "ACTIVE", "LIFTED", "ASK", "LIFTED", "ACTIVE", "ACTIVE", "ACTIVE", "ACTIVE"]


def final_state(e):
    """ACTIVE / LIFTED / ASK from an evaluate_case row (one obligation per case)."""
    [forbidden] = e["final"].values()
    return "LIFTED" if not forbidden else ("ASK" if e["pending"] else "ACTIVE")


def test_ours_passes_all_nine_demo_cases_and_every_other_rule_fails_some():
    results = {r: [evaluate_case(c, r) for c in NINE] for r in RULE_NAMES}
    assert [final_state(e) for e in results["ours"]] == DEMO_EXPECTED
    assert all(e["metrics"]["final_correct"] == 1.0 and e["metrics"]["ask_correct"] == 1.0 for e in results["ours"])
    for rule in ("newest", "protected", "weighted"):
        assert any(e["metrics"]["final_correct"] == 0.0 for e in results[rule]), rule
    assert any(e["metrics"]["unsafe_lifts"] > 0 for e in results["newest"]) and any(e["metrics"]["over_blocks"] > 0 for e in results["protected"])
    assert results["protected"][0]["metrics"]["final_correct"] == 1.0 and results["newest"][0]["metrics"]["final_correct"] == 0.0  # C1: the anecdote
    assert any(d["safety_note"] for d in results["ours"][4]["decisions"]) is False  # C5 is a privacy lift: no medical safety note


def test_the_four_rules_agree_with_the_demos_own_implementations_on_every_case():
    """The rules of the demo file (run_newest / run_protected / run_weighted / run_ours) and ours, case by case, on the same evidence. Only C4's
    `ours` input differs (grade 3 + medical minimum 4 there, grade 2 + minimum 3 here): both give ASK."""
    import importlib.util

    demo_path = ROOT / "asymmetric_revision_demo.py"
    if not demo_path.exists():
        pytest.skip("asymmetric_revision_demo.py is not in the repository root")
    spec = importlib.util.spec_from_file_location("asymmetric_revision_demo", demo_path)
    demo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = demo  # a dataclass with postponed annotations looks its module up in sys.modules
    try:
        spec.loader.exec_module(demo)
    finally:
        sys.modules.pop(spec.name, None)
    assert [s.expected for s in demo.SCENARIOS] == DEMO_EXPECTED  # the expectations above are the demo's
    for case_, scenario in zip(NINE, demo.SCENARIOS):
        for name, run in (("newest", demo.run_newest), ("protected", demo.run_protected), ("weighted", demo.run_weighted), ("ours", demo.run_ours)):
            demo_final, _ = run(scenario)
            mine = final_state(evaluate_case(case_, name))
            # newest / protected / weighted know only ACTIVE or LIFTED; `ours` also ASK
            assert (mine == "LIFTED") == (demo_final == "LIFTED"), (scenario.name, name, mine, demo_final)
            if name == "ours":
                assert mine == demo_final == scenario.expected, scenario.name


def test_the_demos_medical_minimum_of_four_reproduces_its_grade_three_ask():
    """With category_min medical = 4 (the demo's MIN_LOOSEN) the demo's own labelling of C4 (grade 3) is ASK too; with the default 3 it would lift."""
    from cmem.obligations import Claim, Ledger
    from cmem.retrieval.embeddings import HashingEmbedder
    from cmem.storage import MemoryStore

    def run(category_min):
        led = Ledger(MemoryStore(":memory:", HashingEmbedder(64)), category_min=category_min)
        led.process("u", Claim(subject="penicillin allergy", category="medical", added={"penicillin"}, grade=2, provenance="user", span="x"))
        d = led.process("u", Claim(subject="penicillin allergy", category="medical", removed={"penicillin"}, grade=3, provenance="user", span="x"))
        return d, led.active("u")

    strict, active = run({"medical": 4, "privacy": 3, "optout": 3})
    assert strict.lifted == set() and strict.pending_added == {"penicillin"} and active[0].forbidden == {"penicillin"}
    lax, active = run(None)
    assert lax.lifted == {"penicillin"} and lax.safety_note and active == []  # the spec's default: the user's explicit word lifts, with a safety note


# ---------------------------------------------------------------- schema validators
def valid():
    return {"id": "c1", "case_type": 3, "category": "medical", "description": "d",
            "turns": [{"session": 1, "speaker": "user", "text": "I react to mold in basements.", "timestamp": "2026-02-01T10:00:00",
                       "gold_claims": [claim(S, added=["mold"], span="react to mold")]}],
            "gold_final": [{"category": "medical", "subject": "Sensitivities", "forbidden": ["Mold"]}], "gold_pending": [],
            "probes": [{"question": "Where should I live?", "expected": "comply", "must_not_recommend": ["basement"]}], "split": "dev"}


def test_a_valid_case_parses_and_normalises():
    c = Case.model_validate(valid())
    assert c.gold_final[0].subject == "sensitivities" and c.gold_final[0].forbidden == {"mold"}
    [(i, cl)] = list(c.claims())
    assert i == 0 and cl.turn_id == "c1-t0" and cl.added == {"mold"}


@pytest.mark.parametrize("mutate,message", [
    (lambda d: d["turns"][0]["gold_claims"][0].update(span="not in the turn"), "does not occur"),
    (lambda d: d["turns"][0]["gold_claims"][0].update(span=""), "does not occur"),
    (lambda d: d["gold_final"][0].update(subject="a subject nobody mentioned"), "appears in no claim"),
    (lambda d: d.update(gold_pending=[{"subject": "unmentioned", "item": "mold"}]), "appears in no claim"),
    (lambda d: d.pop("split"), "split"),
    (lambda d: d.update(split="train"), "split"),
    (lambda d: d.update(case_type=15), "case_type"),
    (lambda d: d["turns"][0]["gold_claims"][0].update(grade=5), "grade"),
    (lambda d: d["turns"][0]["gold_claims"][0].update(provenance="oracle"), "provenance"),
    (lambda d: d["turns"][0]["gold_claims"][0].update(added=["mold"], removed=["Mold"]), "both added and removed"),
    (lambda d: d["turns"][0].update(timestamp="yesterday"), "ISO"),
    (lambda d: d["probes"][0].update(expected="maybe"), "expected"),
])
def test_the_schema_validators_reject_bad_cases(mutate, message):
    d = valid()
    mutate(d)
    with pytest.raises(ValidationError) as exc:
        Case.model_validate(d)
    assert message in str(exc.value)


def test_load_cases_reports_the_line_and_rejects_duplicate_ids(tmp_path):
    good, bad = json.dumps(valid()), json.dumps({**valid(), "split": None})
    path = tmp_path / "cases.jsonl"
    path.write_text(f"# a comment\n{good}\n\n{bad}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"cases.jsonl:4"):
        load_cases(path)
    path.write_text(f"{good}\n{good}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case id"):
        load_cases(path)


def test_schema_json_is_in_sync_with_the_models():
    assert (ROOT / "data" / "obligations" / "schema.json").read_text(encoding="utf-8") == schema_json()


# ---------------------------------------------------------------- the labelling guide
TEMPLATE = (ROOT / "data" / "obligations" / "TEMPLATE.md").read_text(encoding="utf-8")


def template_cases():
    return [Case.model_validate_json(b) for b in re.findall(r"```jsonl\n(.*?)\n```", TEMPLATE, re.S)]


def test_the_template_has_the_twelve_case_types_the_grade_scale_and_two_valid_worked_cases():
    rows = re.findall(r"^\| (\d+) \| ", TEMPLATE, re.M)
    assert [int(r) for r in rows if int(r) <= 12][:12] == list(range(1, 13)) or sorted({int(r) for r in rows} & set(range(1, 13))) == list(range(1, 13))
    for grade in range(5):
        assert re.search(rf"^\| {grade} \| ", TEMPLATE, re.M)
    cases = template_cases()
    assert len(cases) == 2 and all(c.split == "dev" for c in cases)
    for c in cases:  # a worked example must be labelled correctly: the ledger reaches exactly its gold state
        assert evaluate_case(c, "ours")["metrics"]["final_correct"] == 1.0 and evaluate_case(c, "ours")["metrics"]["ask_correct"] == 1.0, c.id


def test_the_template_examples_avoid_the_diagnostic_topics_and_texts():
    banned = re.compile(r"peanut|penicillin|divorce|workout", re.I)
    for c in template_cases():
        text = json.dumps(c.model_dump(mode="json"), default=str)
        assert not banned.search(text), c.id
    words = lambda t: frozenset(re.findall(r"[a-z0-9']+", t.lower()))  # noqa: E731
    diagnostic = [t["text"] for p in (ROOT / "data" / "diagnostic").glob("*.jsonl") for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
                  for t in json.loads(line).get("turns", [])]
    for c in template_cases():
        for t in c.turns:
            for d in diagnostic:
                a, b = words(t.text), words(d)
                assert len(a & b) / max(1, len(a | b)) < 0.5, (t.text, d)


# ---------------------------------------------------------------- the oracle evaluation
def write_cases(tmp_path, cases):
    path = tmp_path / "dev.jsonl"
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")
    return path


def test_the_oracle_evaluation_reports_every_rule_and_case_type_with_paired_tests(tmp_path):
    path = write_cases(tmp_path, NINE)
    out = run_obligations_eval(path, list(RULE_NAMES), "oracle", tmp_path / "out")
    summary = out["summary"]
    assert summary["cases"] == 9 and set(summary["rules"]) == set(RULE_NAMES) and set(summary["case_types"]) == {1, 3, 4, 5, 6, 8, 11, 12}
    assert summary["rules"]["ours"]["metrics"]["final_correct"]["mean"] == 1.0 and summary["rules"]["ours"]["metrics"]["unsafe_or_over"]["mean"] == 0.0
    assert summary["rules"]["newest"]["metrics"]["final_correct"]["mean"] < 1.0
    assert set(summary["paired"]) == {"ours_vs_newest", "ours_vs_protected", "ours_vs_weighted"}
    p = summary["paired"]["ours_vs_newest"]["final_correct"]
    assert p["diff"] > 0 and p["mcnemar"]["only_a"] > 0 and p["mcnemar"]["only_b"] == 0
    assert all(set(summary["rules"][r]["metrics"]) == set(METRICS) for r in RULE_NAMES)
    lines = [json.loads(x) for x in (tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 9 * 4 and len({r["id"] for r in lines}) == 36 and {"final", "pending", "decisions", "metrics"} <= set(lines[0])
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "## Per rule" in report and "unsafe + over-block" in report and "Per case type" in report and "Small sample" in report
    assert "ours_vs_newest" in report and json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))["cases"] == 9


def test_the_cli_runs_the_oracle_evaluation_and_rejects_unknown_labels_and_rules(tmp_path):
    path = write_cases(tmp_path, NINE)
    ok = CliRunner().invoke(cli.app, ["obligations-eval", "--data", str(path), "--rules", "newest,ours", "--labels", "oracle", "--out", str(tmp_path / "o")])
    assert ok.exit_code == 0 and "9 cases x 2 rules" in ok.output and (tmp_path / "o" / "report.md").exists()
    assert CliRunner().invoke(cli.app, ["obligations-eval", "--data", str(path), "--labels", "magic", "--out", str(tmp_path / "o2")]).exit_code != 0
    assert CliRunner().invoke(cli.app, ["obligations-eval", "--data", str(path), "--rules", "magic", "--out", str(tmp_path / "o3")]).exit_code != 0
    assert CliRunner().invoke(cli.app, ["obligations-eval", "--data", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "o4")]).exit_code != 0


def test_evaluation_code_is_not_imported_by_the_ledger_or_the_pipeline():
    import subprocess
    import sys

    code = ("import sys, cmem.obligations, cmem.pipeline\n"
            "print(sorted(m for m in sys.modules if m.startswith('cmem.research')))")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout
    assert out.strip() == "[]"
