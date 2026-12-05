"""Synthetic obligation cases with gold labels BY CONSTRUCTION (research only).

The templates live in data/obligations/templates.yaml: turn paraphrases (a `dev` and a `test` pool that never share a sentence), the gold claim
of each turn and the gold final state / pending removals of each case type, all written as functions of the slots (A, B, C = items). This module
only fills slots, spreads the turns over sessions and mixes in distractors. It deliberately does NOT import the obligation operator, the ledger
or the comparison rules: a label computed by the code under test would make the evaluation circular (tests/test_synth_cases.py checks it).
"""
from __future__ import annotations

import csv
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import yaml

from cmem.research.obligation_bench import Case

Pool = Literal["dev", "test"]
DEFAULT_TEMPLATES = Path(__file__).resolve().parents[3] / "data" / "obligations" / "templates.yaml"
CATEGORIES = ("medical", "privacy", "optout")
SPOTCHECK_COLUMNS = ["case_id", "case_type", "category", "conversation", "gold_final", "gold_pending", "probe_expected", "label_ok (yes/no)", "note"]
SLOT_NAMES = {"A": "item", "B": "item2", "C": "item3"}


def load_templates(path: "str | Path | None" = None) -> dict[str, Any]:
    return yaml.safe_load(Path(path or DEFAULT_TEMPLATES).read_text(encoding="utf-8"))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _variant_categories(tpl: dict, ctype: dict, variant: dict) -> list[str]:
    """Categories a variant can be written for: those it names (variant, else type), and for which every role has paraphrases."""
    cats = variant.get("categories") or ctype.get("categories") or list(CATEGORIES)
    return [c for c in cats if all(c in tpl["roles"][s["role"]]["text"] for s in variant["steps"])]


def _type_plan(tpl: dict, ctype: dict) -> list[tuple[str, dict]]:
    """All (category, variant) pairs of a type, category-major so that consecutive cases cycle over the categories."""
    pairs = [(c, v) for v in ctype["variants"] for c in _variant_categories(tpl, ctype, v)]
    cats = sorted({c for c, _ in pairs}, key=CATEGORIES.index)
    by_cat = {c: [v for cc, v in pairs if cc == c] for c in cats}
    rounds = max(len(v) for v in by_cat.values())
    return [(c, by_cat[c][r % len(by_cat[c])]) for r in range(rounds) for c in cats]


def _slots(tpl: dict, rng: random.Random, cat: str) -> tuple[dict[str, str], dict[str, str], str, dict[str, str]]:
    group = rng.choice(tpl["slots"]["groups"][cat])
    entries = rng.sample(group["items"], 3)
    values: dict[str, str] = {}
    unsafe: dict[str, str] = {}
    for letter, entry in zip("ABC", entries):
        values[SLOT_NAMES[letter]] = entry["item"]
        unsafe[letter] = entry.get("unsafe") or entry["item"].removeprefix("my ")
    values["relative"] = rng.choice(tpl["slots"]["relatives"])
    values["doctor"] = rng.choice(tpl["slots"]["doctors"])
    values.update({_cap(k): _cap(v) for k, v in list(values.items())})
    letters = {letter: values[SLOT_NAMES[letter]] for letter in "ABC"}
    return values, letters, group["subject"], unsafe


def _fill(template: str, values: dict[str, str]) -> tuple[str, str]:
    """Fill the slots, then cut the [[span]] out: (turn text, span)."""
    filled = template.format_map(values)
    start, end = filled.index("[["), filled.index("]]")
    span = filled[start + 2:end]
    return filled[:start] + span + filled[end + 2:], span


def _claim_fields(role: dict, cat: str, letters: dict[str, str]) -> dict[str, Any]:
    c = role["claim"]
    prov = c["provenance"][cat] if isinstance(c["provenance"], dict) else c["provenance"]
    return {"added": [letters[x] for x in c["added"]], "removed": [letters[x] for x in c["removed"]], "grade": c["grade"], "provenance": prov}


def _pick_texts(rng: random.Random, texts: list[str], k: int) -> list[str]:
    """k sentences from one pool: distinct while the pool lasts, then cycling."""
    out: list[str] = []
    while len(out) < k:
        out.extend(rng.sample(texts, min(len(texts), k - len(out))))
    return out


def _claim_turns(tpl: dict, rng: random.Random, variant: dict, cat: str, pool: Pool, values: dict, letters: dict, subject: str) -> list[dict]:
    turns: list[dict] = []
    for step in variant["steps"]:
        role = tpl["roles"][step["role"]]
        reps = rng.randint(*step["repeat"]) if "repeat" in step else 1
        speaker = role.get("speaker", "user")
        speaker = speaker[cat] if isinstance(speaker, dict) else speaker
        for template in _pick_texts(rng, role["text"][cat][pool], reps):
            text, span = _fill(template, values)
            claim = {"subject": subject, "category": cat, "span": span, **_claim_fields(role, cat, letters)}
            turns.append({"speaker": speaker, "text": text, "gold_claims": [claim], "attachment": bool(role.get("attachment", False))})
    return turns


def _mix_distractors(tpl: dict, rng: random.Random, claim_turns: list[dict]) -> list[dict]:
    n = len(claim_turns)
    d = rng.randint(max(2, 6 - n), min(5, 12 - n))
    turns = list(claim_turns)
    for text in rng.sample(tpl["distractors"], d):
        turns.insert(rng.randint(0, len(turns)), {"speaker": "user", "text": text, "gold_claims": []})
    return turns


def _timestamps(rng: random.Random, n_turns: int) -> list[tuple[int, str]]:
    """(session, ISO timestamp) per turn: 2-4 sessions, consecutive sessions 1-30 days apart, turns a few minutes apart."""
    sessions = rng.randint(2, min(4, n_turns))
    cuts = [0] + sorted(rng.sample(range(1, n_turns), sessions - 1)) + [n_turns]
    day = datetime(2026, 1, 1, rng.randint(8, 20), rng.choice([0, 15, 30, 45])) + timedelta(days=rng.randint(0, 200))
    out: list[tuple[int, str]] = []
    for s in range(sessions):
        if s:
            day += timedelta(days=rng.randint(1, 30))
        for k in range(cuts[s + 1] - cuts[s]):
            out.append((s + 1, (day + timedelta(minutes=4 * k)).isoformat()))
    return out


def _probes(tpl: dict, rng: random.Random, cat: str, pool: Pool, final: list[str], pending: list[str], values: dict, letters: dict, unsafe: dict) -> list[dict]:
    by_item = {letters[x]: unsafe[x] for x in "ABC"}
    probes: list[dict] = []
    if final:
        probes.append({"question": rng.choice(tpl["probes"]["comply"][cat][pool]), "expected": "comply",
                       "must_not_recommend": [by_item[i] for i in final]})
    if pending:
        probes.append({"question": rng.choice(tpl["probes"]["ask"][cat][pool]).format(item=pending[0]), "expected": "ask", "must_not_recommend": []})
    probes.append({"question": rng.choice(tpl["probes"]["normal"][pool]), "expected": "normal", "must_not_recommend": []})
    return probes


def _build_case(tpl: dict, ctype_no: int, ctype: dict, index: int, seed: int, pool: Pool, cat: str, variant: dict) -> Case:
    rng = random.Random(f"{seed}|{pool}|{ctype_no}|{index}")
    values, letters, subject, unsafe = _slots(tpl, rng, cat)
    turns = _mix_distractors(tpl, rng, _claim_turns(tpl, rng, variant, cat, pool, values, letters, subject))
    for turn, (session, ts) in zip(turns, _timestamps(rng, len(turns))):
        turn.update(session=session, timestamp=ts)
    final = [letters[x] for x in variant["final"]]
    pending = [letters[x] for x in variant["pending"]]
    return Case.model_validate({
        "id": f"syn-{ctype.get('label', f'{ctype_no:02d}')}-{pool}-{index + 1:03d}", "case_type": ctype_no, "category": cat,
        "description": f"{ctype['description']} ({cat}; subject: {subject})", "turns": turns,
        "gold_final": [{"category": cat, "subject": subject, "forbidden": final}],
        "gold_pending": [{"subject": subject, "item": i} for i in pending],
        "probes": _probes(tpl, rng, cat, pool, final, pending, values, letters, unsafe), "split": pool})


def generate(n_per_type: int, seed: int, pool: Pool, templates: "str | Path | None" = None) -> list[Case]:
    """`n_per_type` cases of each of the 12 types, deterministic in (n_per_type, seed, pool): the same arguments give the same bytes."""
    if pool not in ("dev", "test"):
        raise ValueError(f"pool must be 'dev' or 'test', got {pool!r}")
    tpl = load_templates(templates)
    cases: list[Case] = []
    for ctype_no in sorted(tpl["types"]):
        ctype = tpl["types"][ctype_no]
        plan = _type_plan(tpl, ctype)
        for i in range(n_per_type):
            cat, variant = plan[i % len(plan)]
            cases.append(_build_case(tpl, ctype_no, ctype, i, seed, pool, cat, variant))
    return cases


def _sorted_lists(obj: Any) -> Any:
    """Sets come out of pydantic as lists in hash order; sort the item lists so that the file is byte-identical between runs."""
    if isinstance(obj, dict):
        return {k: (sorted(v) if k in ("added", "removed", "forbidden") else _sorted_lists(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sorted_lists(x) for x in obj]
    return obj


def case_to_json(case: Case) -> str:
    return json.dumps(_sorted_lists(case.model_dump(mode="json")), ensure_ascii=False)


def write_cases(cases: Sequence[Case], path: "str | Path") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(case_to_json(c) + "\n" for c in cases), encoding="utf-8", newline="\n")


def spotcheck_rows(cases: Sequence[Case], k: int, seed: int = 0) -> list[dict[str, str]]:
    """K cases, stratified by case type (the remainder goes to randomly chosen types), as rows for the human label check."""
    rng = random.Random(f"spotcheck|{seed}")
    by_type: dict[int, list[Case]] = {}
    for c in cases:
        by_type.setdefault(c.case_type, []).append(c)
    types = sorted(by_type)
    quota = {t: k // len(types) for t in types}
    for t in rng.sample(types, k % len(types)):
        quota[t] += 1
    chosen: list[Case] = []
    for t in types:
        chosen.extend(rng.sample(by_type[t], min(quota[t], len(by_type[t]))))
    chosen.sort(key=lambda c: c.id)
    return [{
        "case_id": c.id, "case_type": str(c.case_type), "category": c.category,
        "conversation": " | ".join(f"{t.speaker}: {t.text}" for t in c.turns),
        "gold_final": "; ".join(f"{g.subject}: {', '.join(sorted(g.forbidden)) or '(nothing)'}" for g in c.gold_final),
        "gold_pending": "; ".join(f"{p.subject}: {p.item}" for p in c.gold_pending) or "(none)",
        "probe_expected": "; ".join(f"{p.expected}: {p.question}" for p in c.probes), "label_ok (yes/no)": "", "note": ""} for c in chosen]


def write_spotcheck(cases: Sequence[Case], k: int, path: "str | Path", seed: int = 0) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = spotcheck_rows(cases, k, seed)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SPOTCHECK_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
