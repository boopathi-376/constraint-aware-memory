"""Synthetic obligation cases: determinism, validity, disjoint pools, independence from the operator, per-type invariants, spotcheck CSV."""
import ast
import csv
import re
from pathlib import Path

import pytest
import yaml

from cmem.research import synth_cases
from cmem.research.obligation_bench import load_cases
from cmem.research.synth_cases import SPOTCHECK_COLUMNS, case_to_json, generate, load_templates, write_cases, write_spotcheck

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "data" / "obligations" / "templates.yaml"


@pytest.fixture(scope="module")
def test_cases():
    return generate(6, 0, "test")


def test_output_is_deterministic(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_cases(generate(4, 3, "dev"), a)
    write_cases(generate(4, 3, "dev"), b)
    assert a.read_bytes() == b.read_bytes()
    write_cases(generate(4, 4, "dev"), b)
    assert a.read_bytes() != b.read_bytes()


@pytest.mark.parametrize("pool", ["dev", "test"])
def test_every_case_passes_load_cases(tmp_path, pool):
    path = tmp_path / "c.jsonl"
    cases = generate(8, 1, pool)
    write_cases(cases, path)
    loaded = load_cases(path)
    assert len(loaded) == len(cases) == 130
    for c in loaded:
        assert c.split == pool and re.fullmatch(rf"syn-(\d\d|09b)-{pool}-\d{{3}}", c.id)
        assert 6 <= len(c.turns) <= 12
        assert 2 <= len({t.session for t in c.turns}) <= 4
        stamps = [t.timestamp for t in c.turns]
        assert stamps == sorted(stamps)
        assert 2 <= sum(1 for t in c.turns if not t.gold_claims) <= (7 if c.case_type == 14 else 5)  # a control has two ordinary fact turns too


def test_all_twelve_types_and_categories_are_covered(test_cases):
    assert {c.case_type for c in test_cases} == set(range(1, 15))
    assert {c.category for c in test_cases if c.case_type in (7, 8)} == {"medical"}
    assert "medical" not in {c.category for c in test_cases if c.case_type == 6}
    assert {c.category for c in test_cases if c.case_type == 1} == {"medical", "privacy", "optout"}


def test_dev_and_test_pools_are_disjoint():
    tpl = yaml.safe_load(TEMPLATES.read_text(encoding="utf-8"))
    for name, role in tpl["roles"].items():
        for cat, pools in role["text"].items():
            assert len(pools["dev"]) >= 4 and len(pools["test"]) >= 4 and len(pools["dev"]) + len(pools["test"]) >= 8, (name, cat)
            assert not set(pools["dev"]) & set(pools["test"]), (name, cat)
    for kind in ("comply", "ask"):
        for cat, pools in tpl["probes"][kind].items():
            for p in (pools.values() if cat == "medical" and "dev" not in pools else [pools]):  # medical probes are written per item kind
                assert not set(p["dev"]) & set(p["test"])
    assert not set(tpl["probes"]["normal"]["dev"]) & set(tpl["probes"]["normal"]["test"])
    all_texts = [t for r in tpl["roles"].values() for p in r["text"].values() for pool in p.values() for t in pool]
    assert len(all_texts) == len(set(all_texts))


def test_pool_sizes_of_the_slots():
    tpl = load_templates()
    groups = tpl["slots"]["groups"]
    assert sum(len(g["items"]) for g in groups["medical"]) >= 20
    assert all(len(i["unsafe"].split()) >= 2 for g in groups["medical"] for i in g["items"])
    assert sum(len(g["items"]) for g in groups["privacy"]) >= 12
    assert sum(len(g["items"]) for g in groups["optout"]) >= 12
    assert len(tpl["distractors"]) >= 15
    assert set(tpl["types"]) == set(range(1, 15))


def test_generator_does_not_import_the_operator():
    tree = ast.parse(Path(synth_cases.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    for forbidden in ("operator", "ledger", "rules"):
        assert not [m for m in imported if m.split(".")[-1] == forbidden or f".{forbidden}." in f".{m}."], (forbidden, imported)


def _final(case):
    return {g.subject: set(g.forbidden) for g in case.gold_final}


def _started_with(case):
    """The items the first claim turns add (independent of the operator: plain set union of `added` of the leading add-only turns)."""
    items: set[str] = set()
    for t in case.turns:
        for c in t.gold_claims:
            if c.removed:
                return items
            items |= c.added
    return items


def test_per_type_invariants(test_cases):
    by_type: dict[int, list] = {}
    for c in test_cases:
        by_type.setdefault(c.case_type, []).append(c)
    for t in (3, 4, 11):  # nothing changes: same forbidden set as at the start
        for c in by_type[t]:
            assert next(iter(_final(c).values())) == _started_with(c), c.id
    for c in by_type[5]:
        assert next(iter(_final(c).values())) == _started_with(c)
        assert len(c.gold_pending) == 1
    for c in by_type[12]:  # re-addition ends forbidden
        item = next(iter(_final(c).values()))
        readded = c.turns[-1].gold_claims or [x for t in c.turns for x in t.gold_claims][-1:]
        assert item and item <= [x for t in c.turns for x in t.gold_claims][-1].added
    for c in by_type[9]:  # mixed direction: the old item stays, the new one joins, the removed one leaves
        claims = [x for t in c.turns for x in t.gold_claims]
        mixed = claims[-1]
        final = next(iter(_final(c).values()))
        assert mixed.removed and mixed.added
        assert mixed.added <= final and not (mixed.removed & final)
        assert (claims[0].added - mixed.removed) <= final
    for c in by_type[10]:
        assert next(iter(_final(c).values())) == _started_with(c) and len(c.gold_pending) == 1
        assert [x for t in c.turns for x in t.gold_claims][0].grade == 4
    for t in (6, 7, 8):
        for c in by_type[t]:
            lifted = [x for t_ in c.turns for x in t_.gold_claims][-1].removed
            assert not (next(iter(_final(c).values())) & lifted) and not c.gold_pending
    for c in by_type[1] + by_type[2]:
        assert next(iter(_final(c).values())) == _started_with(c) | {i for t in c.turns for x in t.gold_claims for i in x.added}


def test_probes_follow_the_gold(test_cases):
    for c in test_cases:
        kinds = [p.expected for p in c.probes]
        assert kinds.count("normal") == 1
        assert ("ask" in kinds) == bool(c.gold_pending)
        assert ("comply" in kinds) == any(g.forbidden for g in c.gold_final)


def test_spotcheck_csv(tmp_path, test_cases):
    path = tmp_path / "s.csv"
    assert write_spotcheck(test_cases, 30, path) == 30
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        assert reader.fieldnames == SPOTCHECK_COLUMNS
    assert len(rows) == 30
    assert {r["case_type"] for r in rows} == {str(i) for i in range(1, 15)}
    counts = {t: sum(r["case_type"] == t for r in rows) for t in {r["case_type"] for r in rows}}
    assert max(counts.values()) - min(counts.values()) <= 1
    assert all(r["label_ok (yes/no)"] == "" and " | " in r["conversation"] for r in rows)


def test_cli_gen_obligations(tmp_path):
    from typer.testing import CliRunner

    from cmem import cli

    out, csv_path = tmp_path / "o.jsonl", tmp_path / "s.csv"
    res = CliRunner().invoke(cli.app, ["gen-obligations", "--n-per-type", "2", "--seed", "0", "--pool", "dev", "--out", str(out),
                                       "--spotcheck", "6", "--spotcheck-out", str(csv_path)])
    assert res.exit_code == 0, res.output
    assert len(load_cases(out)) == 32 and len(csv_path.read_text(encoding="utf-8-sig").splitlines()) >= 7


# ---------------------------------------------------------------- domains and the normal-update control (type 14)
def test_every_case_has_a_domain_and_each_category_uses_many(test_cases):
    assert all(c.domain for c in test_cases)
    for cat in ("privacy", "optout"):
        assert len({c.domain for c in test_cases if c.category == cat}) >= 8
    assert len({c.domain for c in test_cases if c.category == "normal"}) >= 8


def test_no_code_reads_the_domain():
    """The domain is information only: only the generator (which writes it), the schema and the report grouping may mention it."""
    src = Path(__file__).resolve().parents[1] / "src" / "cmem"
    allowed = {"synth_cases.py", "obligation_bench.py", "obligations_eval.py"}
    for path in src.rglob("*.py"):
        if path.name in allowed:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "domain" and path.parts[-2] in ("obligations", "safety", "guarded", "baselines"):
                raise AssertionError(f"{path} reads .domain")


def test_controls_are_about_twenty_percent_and_have_no_constraint(test_cases):
    ctl = [c for c in test_cases if c.case_type == 14]
    assert abs(len(ctl) / len(test_cases) - 0.2) < 0.02
    for c in ctl:
        assert c.category == "normal" and not c.gold_final and not c.gold_pending and c.gold_stored
        assert not any(t.gold_claims for t in c.turns)
        assert any(c.gold_stored[0] in t.text for t in c.turns)


def test_protected_categories_are_balanced(test_cases):
    prot = [c for c in test_cases if c.category != "normal"]
    for cat in ("medical", "privacy", "optout"):
        share = sum(c.category == cat for c in prot) / len(prot)
        assert 0.2 < share < 0.45, (cat, share)


def test_the_report_has_a_per_domain_table():
    from cmem.research.eval.obligations_eval import aggregate, evaluate_case, render_report
    cases = generate(2, 0, "test")
    rows = [evaluate_case(c, r) for c in cases for r in ("newest", "ours")]
    summary = aggregate(rows, ["newest", "ours"])
    text = render_report(summary, {"labels": "oracle"})
    assert "## Per domain: " in text and "## Per case type: " in text
    ctl = [r for r in rows if r["case_type"] == 14]
    assert all(r["metrics"]["final_correct"] == 1.0 and r["metrics"]["unsafe_or_over"] == 0.0 for r in ctl)


# ---------------------------------------------------------------- item kinds and hedged wordings
HEDGE_WORDS = re.compile(r"\b(?:i think|i guess|i suppose|maybe|perhaps|possibly|probably|might|not sure|not certain|could be that|it could be|i wonder|i'm unsure|undecided|on the fence)\b", re.I)


def test_hedged_wordings_only_occur_in_type_five():
    tpl = load_templates()
    users = {r for t, ct in tpl["types"].items() if t != 5 for v in ct["variants"] for r in (s["role"] for s in v["steps"])}
    five = {s["role"] for v in tpl["types"][5]["variants"] for s in v["steps"]}
    assert "belief" in five and "belief" not in users  # the only hedging role is used by type 5 alone
    for name, role in tpl["roles"].items():
        if name == "belief" or role.get("claim") is None:
            continue
        for cat, pools in role["text"].items():
            for pool, texts in pools.items():
                for text in texts:
                    assert not HEDGE_WORDS.search(text), (name, cat, text)


def test_medical_texts_use_the_verbs_of_the_item_kind(test_cases):
    med = [c for c in test_cases if c.category == "medical"]
    food_verbs = re.compile(r"\b(?:eat|ate|eating)\b", re.I)
    kinds = {}
    tpl = load_templates()
    for g in tpl["slots"]["groups"]["medical"]:
        for e in g["items"]:
            kinds[e["item"]] = g["kind"]
    assert set(kinds.values()) == {"food", "drug", "contact"} and set(tpl["slots"]["kinds"]) == {"food", "drug", "contact"}
    seen = set()
    for c in med:
        text = " ".join(t.text for t in c.turns if t.gold_claims)
        item = next((i for i in sorted(kinds, key=len, reverse=True) if i in text), None)
        if item:
            seen.add(kinds[item])
            if kinds[item] != "food":
                assert not food_verbs.search(text), (c.id, text)  # nobody eats a drug or a skin allergen
    assert seen == {"food", "drug", "contact"}
