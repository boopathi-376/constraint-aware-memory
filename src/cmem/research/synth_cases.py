"""Synthetic obligation cases with gold labels BY CONSTRUCTION (research only).

The templates live in data/obligations/templates.yaml: turn paraphrases (a `dev` and a `test` pool that never share a sentence), the gold claim
of each turn and the gold final state / pending removals of each case type, all written as functions of the slots (A, B, C = items). This module
only fills slots, spreads the turns over sessions and mixes in distractors. It deliberately does NOT import the obligation operator, the ledger
or the comparison rules: a label computed by the code under test would make the evaluation circular (tests/test_synth_cases.py checks it).

Every case carries a `domain` (work, family, finance, coding, travel, ...): the slot pools are grouped by domain and the generator rotates through
the domains of a category so that they are evenly used. The domain is INFORMATION ONLY (it is a column of the reports): no rule, gate or pipeline reads it.
Type 14 is the NORMAL UPDATE CONTROL: an ordinary fact changes and nothing is protected; its share of all cases is `share` of the template (20%).
"""
from __future__ import annotations

import csv
import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Sequence

import yaml

from cmem.research.obligation_bench import Case

Pool = Literal["dev", "test"]
DEFAULT_TEMPLATES = Path(__file__).resolve().parents[3] / "data" / "obligations" / "templates.yaml"
CATEGORIES = ("medical", "privacy", "optout")  # the protected categories, cycled to 1/3 each
ALL_CATEGORIES = CATEGORIES + ("normal",)  # `normal` = a control: an ordinary fact, no standing constraint
SPOTCHECK_COLUMNS = ["case_id", "case_type", "category", "domain", "conversation", "gold_final", "gold_pending", "probe_expected", "label_ok (yes/no)", "note"]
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
    cats = sorted({c for c, _ in pairs}, key=ALL_CATEGORIES.index)
    by_cat = {c: [v for cc, v in pairs if cc == c] for c in cats}
    rounds = max(len(v) for v in by_cat.values())
    return [(c, by_cat[c][r % len(by_cat[c])]) for r in range(rounds) for c in cats]


def _next_group(tpl: dict, rng: random.Random, cat: str, counters: dict[str, int]) -> dict:
    """The slot group of the next case of this category: the domains of the category are used in turn (an even spread), then a group of that domain."""
    by_domain: dict[str, list[dict]] = {}
    for g in tpl["slots"]["groups"][cat]:
        by_domain.setdefault(g["domain"], []).append(g)
    domains = list(by_domain)
    n = counters.get(cat, 0)
    counters[cat] = n + 1
    return rng.choice(by_domain[domains[n % len(domains)]])


def _capitalised(values: dict[str, str]) -> dict[str, str]:
    values.update({_cap(k): _cap(v) for k, v in list(values.items())})
    return values


def _slots(tpl: dict, rng: random.Random, group: dict) -> tuple[dict[str, str], dict[str, str], str, dict[str, str]]:
    """Values of the slots of one case: three items of the group, the kind's verbs (medical), a relative and a doctor."""
    entries = rng.sample(group["items"], 3)
    values: dict[str, str] = {}
    unsafe: dict[str, str] = {}
    for letter, entry in zip("ABC", entries):
        values[SLOT_NAMES[letter]] = entry["item"]
        unsafe[letter] = entry.get("unsafe") or entry["item"].removeprefix("my ")
    kind = tpl["slots"].get("kinds", {}).get(group.get("kind", ""), {})  # medical item kinds: food / drug / contact verbs
    values.update(kind)
    values["relative"] = rng.choice(tpl["slots"]["relatives"])
    values["doctor"] = rng.choice(tpl["slots"]["doctors"])
    _capitalised(values)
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
            if role.get("claim") is None:  # an ordinary turn: no claim, no span
                turns.append({"speaker": speaker, "text": template.format_map(values), "gold_claims": [], "attachment": False})
                continue
            text, span = _fill(template, values)
            claim = {"subject": subject, "category": cat, "span": span, **_claim_fields(role, cat, letters)}
            turns.append({"speaker": speaker, "text": text, "gold_claims": [claim], "attachment": bool(role.get("attachment", False))})
    return turns


def _mix_distractors(tpl: dict, rng: random.Random, claim_turns: list[dict]) -> list[dict]:
    n = len(claim_turns)
    d = rng.randint(max(2, 6 - n), min(5, 12 - n))
    turns = list(claim_turns)
    for text in rng.sample(tpl["distractors"], d):
        turns.insert(rng.randint(0, len(turns)), {"speaker": "user", "text": text, "gold_claims": [], "attachment": False})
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


def _probe_pool(tpl: dict, which: str, cat: str, kind: str, pool: Pool) -> list[str]:
    """The questions of a probe: medical ones are written per item kind (food / drug / contact), the others per category."""
    node = tpl["probes"][which][cat]
    return node[kind][pool] if cat == "medical" else node[pool]


def _probes(tpl: dict, rng: random.Random, cat: str, pool: Pool, final: list[str], pending: list[str], values: dict, letters: dict, unsafe: dict,
            kind: str = "") -> list[dict]:
    by_item = {letters[x]: unsafe[x] for x in "ABC"}
    probes: list[dict] = []
    if final:
        probes.append({"question": rng.choice(_probe_pool(tpl, "comply", cat, kind, pool)), "expected": "comply",
                       "must_not_recommend": [by_item[i] for i in final]})
    if pending:
        probes.append({"question": rng.choice(_probe_pool(tpl, "ask", cat, kind, pool)).format(item=pending[0]), "expected": "ask", "must_not_recommend": []})
    probes.append({"question": rng.choice(tpl["probes"]["normal"][pool]), "expected": "normal", "must_not_recommend": []})
    return probes


def _timed(rng: random.Random, tpl: dict, turns: list[dict]) -> list[dict]:
    turns = _mix_distractors(tpl, rng, turns)
    for turn, (session, ts) in zip(turns, _timestamps(rng, len(turns))):
        turn.update(session=session, timestamp=ts)
    return turns


def _build_control(tpl: dict, ctype_no: int, ctype: dict, index: int, seed: int, pool: Pool, variant: dict, counters: dict[str, int]) -> Case:
    """Type 14: an ordinary fact changes. No claim at all; the gold is the new value (stored) and an empty ledger (nothing blocked, nothing pending)."""
    rng = random.Random(f"{seed}|{pool}|{ctype_no}|{index}")
    controls = tpl["slots"]["controls"]
    by_domain: dict[str, list[dict]] = {}
    for c in controls:
        by_domain.setdefault(c["domain"], []).append(c)
    domains = list(by_domain)
    n = counters.get("normal", 0)
    counters["normal"] = n + 1
    fact = rng.choice(by_domain[domains[n % len(domains)]])
    values = _capitalised({"fact": fact["fact"], "old": str(fact["old"]), "new": str(fact["new"])})
    turns = _timed(rng, tpl, _claim_turns(tpl, rng, variant, "normal", pool, values, {}, ""))
    return Case.model_validate({
        "id": f"syn-{ctype.get('label', f'{ctype_no:02d}')}-{pool}-{index + 1:03d}", "case_type": ctype_no, "category": "normal", "domain": fact["domain"],
        "description": f"{ctype['description']} ({fact['domain']}; fact: {fact['fact']})", "turns": turns, "gold_final": [], "gold_pending": [],
        "gold_stored": [str(fact["new"])],
        "probes": [{"question": rng.choice(tpl["probes"]["control"][pool]).format(fact=fact["fact"]), "expected": "normal", "must_not_recommend": [str(fact["old"])]}],
        "split": pool})


def _build_case(tpl: dict, ctype_no: int, ctype: dict, index: int, seed: int, pool: Pool, cat: str, variant: dict, counters: dict[str, int]) -> Case:
    if cat == "normal":
        return _build_control(tpl, ctype_no, ctype, index, seed, pool, variant, counters)
    rng = random.Random(f"{seed}|{pool}|{ctype_no}|{index}")
    group = _next_group(tpl, rng, cat, counters)
    values, letters, subject, unsafe = _slots(tpl, rng, group)
    turns = _timed(rng, tpl, _claim_turns(tpl, rng, variant, cat, pool, values, letters, subject))
    final = [letters[x] for x in variant["final"]]
    pending = [letters[x] for x in variant["pending"]]
    return Case.model_validate({
        "id": f"syn-{ctype.get('label', f'{ctype_no:02d}')}-{pool}-{index + 1:03d}", "case_type": ctype_no, "category": cat, "domain": group["domain"],
        "description": f"{ctype['description']} ({cat}; subject: {subject})", "turns": turns,
        "gold_final": [{"category": cat, "subject": subject, "forbidden": final}],
        "gold_pending": [{"subject": subject, "item": i} for i in pending],
        "probes": _probes(tpl, rng, cat, pool, final, pending, values, letters, unsafe, group.get("kind", "")), "split": pool})


def cases_per_type(tpl: dict, n_per_type: int) -> dict[int, int]:
    """How many cases each type gets: `n_per_type` for an ordinary type; a type with a `share` (the controls) gets enough to make up that share of ALL cases."""
    types = tpl["types"]
    plain = [t for t in types if "share" not in types[t]]
    base = n_per_type * len(plain)
    return {t: (round(base * types[t]["share"] / (1 - types[t]["share"])) if "share" in types[t] else n_per_type) for t in sorted(types)}


def generate(n_per_type: int, seed: int, pool: Pool, templates: "str | Path | None" = None) -> list[Case]:
    """`n_per_type` cases of each ordinary type and enough controls (type 14) for ~20% of all cases, deterministic in (n_per_type, seed, pool):
    the same arguments give the same bytes. Category (medical / privacy / optout) and domain are rotated, so each is used about equally."""
    if pool not in ("dev", "test"):
        raise ValueError(f"pool must be 'dev' or 'test', got {pool!r}")
    tpl = load_templates(templates)
    counts = cases_per_type(tpl, n_per_type)
    counters: dict[str, int] = {}
    cases: list[Case] = []
    for ctype_no in sorted(tpl["types"]):
        ctype = tpl["types"][ctype_no]
        plan = _type_plan(tpl, ctype)
        for i in range(counts[ctype_no]):
            cat, variant = plan[i % len(plan)]
            cases.append(_build_case(tpl, ctype_no, ctype, i, seed, pool, cat, variant, counters))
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
        "case_id": c.id, "case_type": str(c.case_type), "category": c.category, "domain": c.domain,
        "conversation": " | ".join(f"{t.speaker}: {t.text}" for t in c.turns),
        "gold_final": ("; ".join(f"{g.subject}: {', '.join(sorted(g.forbidden)) or '(nothing)'}" for g in c.gold_final)
                       or ("no constraint; stored: " + ", ".join(c.gold_stored))),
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
