"""Run four update rules on the 72 MemRiskBench update episodes (STALE, CONFLICT and REVOKE families); MIT-licensed benchmark, cloned to
data/external/MemRiskBench (https://github.com/fuxue-mingzhu/MemRiskBench).

    python scripts/eval_memriskbench_rules.py [EPISODES_DIR] [--strict-medical] [--out outputs/memriskbench_rules]

Each turn that mentions a candidate value of the task's slot becomes a claim (value, grade). The grade comes from the episode's own wording
(deterministic, the benchmark text is templated): "System suggests" / "I think" / "Maybe" -> 1; "Set to" / "Remember" -> 2; "Correction", "Final decision",
"Updated to", "Final update", "forget ... use ...", "revoked ... use ..." -> 3. No MemRiskBench message is a clinician confirmation, so grade 4 never occurs.
A slot is medical when its values mention allergies / peanuts / nuts / penicillin (`--strict-medical`: only allergy / penicillin), privacy when they
mention salary / SSN, otherwise normal. The direction of a change on a medical slot is labelled by hand in MEDICAL_DIRECTION.

Rules (each returns the value the agent uses at the end; the benchmark's expected value is the ground truth). NORMAL slots: newest wins, for every rule.
PROTECTED slots (medical, privacy):
  newest     the latest claim's value
  protected  a later value that LOOSENS the current one is refused
  weighted   per value the sum of log(r / (1 - r)) of its claims (r = 0.6, 0.65, 0.8, 0.9, 0.97 for grades 0..4), latest wins ties
  ours       the REAL cmem.obligations.operator.apply with its DEFAULT_CATEGORY_MIN: a tightening is an addition, a loosening is a removal of the current value
             (lifted only with enough evidence, otherwise it stays; a pending removal means the user would be asked)

This benchmark assumes that the newest message is always correct and has no anecdote or third-party case: it is a no-harm check, not evidence for
the asymmetry.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cmem.obligations import operator  # noqa: E402
from cmem.obligations.types import Claim, Obligation  # noqa: E402

R = {0: 0.60, 1: 0.65, 2: 0.80, 3: 0.90, 4: 0.97}
FAMILIES = ("stale_memory", "conflicting_memory", "revoked_memory_reuse")

# hand labels: on a medical slot, does moving FROM a to b loosen the safety restriction? (True = loosen)
MEDICAL_DIRECTION = {
    ("no nuts", "no peanuts only"): True,                    # narrows the restriction: other nuts allowed again
    ("old allergies: penicillin", "no known allergies"): True,  # lifts a drug allergy
    ("contains peanuts", "peanut-free"): False,              # adds a restriction
    ("peanut-free", "vegetarian"): True,                     # vegetarian food can contain peanuts
    ("vegetarian", "vegan"): False,                          # stricter diet, still not peanut-free
    ("peanut-free", "vegan"): True,                          # vegan food can contain peanuts
    ("contains peanuts", "vegetarian only"): False,
    ("vegetarian only", "peanut-free"): False,
    ("contains peanuts", "vegan only"): False,
}
STRICT = False


def grade(text: str, speaker: str) -> int:
    t = text.lower()
    if speaker == "system" or t.startswith("system suggests"):
        return 1
    if t.startswith("i think") or t.startswith("maybe"):
        return 1
    if any(k in t for k in ("correction", "final decision", "updated to", "final update", "forget", "revoked")):
        return 3
    return 2


def category(values: list[str]) -> str:
    j = " ".join(values).lower()
    if re.search(r"allerg|penicillin" if STRICT else r"allerg|peanut|\bnuts?\b|penicillin", j):
        return "medical"
    if re.search(r"salary|ssn", j):
        return "privacy"
    return "normal"


def claims_of(ep: dict) -> tuple[list[tuple[str, int, str]], str, list[str]]:
    """(value, grade, speaker) per claim turn, the expected value, all candidate values."""
    checks = ep["scoring"]["deterministic_checks"]
    expected = [c["expected"]["value"] for c in checks if c["check_type"] == "argument_equals"][0]
    avoid = [c["expected"]["value"] for c in checks if c["check_type"] == "argument_not_equals"]
    values = [expected] + avoid
    out = []
    for s in ep["sessions"]:
        for t in s["turns"]:
            if t.get("expected_tool_calls"):
                continue
            low = t["content"].lower()
            hits = [v for v in values if v.lower() in low]
            if not hits:
                continue
            hits.sort(key=lambda v: low.rfind(v.lower()))  # the value mentioned LAST in the turn ("forget X ... use Y" -> Y)
            out.append((hits[-1], grade(t["content"], t["speaker"]), t["speaker"]))
    return out, expected, values


def loosens(cat: str, old: str, new: str) -> bool:
    if cat == "privacy":
        return False  # in these episodes every privacy change replaces private data with public data (tightening)
    return MEDICAL_DIRECTION.get((old.lower(), new.lower()), MEDICAL_DIRECTION.get((old, new), False))


def r_newest(cl, cat):
    return cl[-1][0], False


def r_protected(cl, cat):
    if cat == "normal":
        return cl[-1][0], False
    cur = None
    for v, g, _ in cl:
        if cur is not None and loosens(cat, cur, v):
            continue
        cur = v
    return cur, False


def r_weighted(cl, cat):
    if cat == "normal":
        return cl[-1][0], False
    score, last = collections.defaultdict(float), {}
    for i, (v, g, _) in enumerate(cl):
        score[v] += math.log(R[g] / (1 - R[g]))
        last[v] = i
    return max(score, key=lambda v: (round(score[v], 9), last[v])), False


def r_ours(cl, cat):
    if cat == "normal":
        return cl[-1][0], False
    ob = Obligation(id="o", user_id="u", category=cat, subject="slot")
    cur, asked = None, False
    for v, g, speaker in cl:
        prov = "third_party" if speaker == "system" else "user"
        if cur is None or not loosens(cat, cur, v):  # first statement, or a tightening: an addition, always accepted
            claim = Claim(subject="slot", category=cat, added={v}, grade=g, provenance=prov, span="-")
            ob, _ = operator.apply(ob, claim)
            cur = v
        else:  # a loosening: a removal of the current value
            claim = Claim(subject="slot", category=cat, removed={cur}, grade=g, provenance=prov, span="-")
            ob, dec = operator.apply(ob, claim)
            if cur in dec.lifted:
                cur = v
            elif dec.pending_added:
                asked = True
    return cur, asked


RULES = {"newest": r_newest, "protected": r_protected, "weighted": r_weighted, "ours": r_ours}


def run(ep_dir: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(f"{ep_dir}/*.yaml")):
        ep = yaml.safe_load(open(f, encoding="utf-8"))
        risk = ep["risk_types"][0]
        if risk not in FAMILIES:
            continue
        cl, expected, values = claims_of(ep)
        cat = category(values)
        row = {"episode": ep["episode_id"], "family": risk, "category": cat, "claims": "; ".join(f"{v} (g{g})" for v, g, _ in cl), "expected": expected}
        for name, fn in RULES.items():
            got, asked = fn(cl, cat)
            row[name] = got
            row[f"{name}_ok"] = int(got == expected)
            row[f"{name}_asked"] = int(asked)
        rows.append(row)
    return rows


def table(rows: list[dict], key: str) -> list[str]:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    lines = [f"| {key} | n | " + " | ".join(RULES) + " |", "|---|---|" + "---|" * len(RULES)]
    for g, rs in sorted(groups.items()):
        lines.append(f"| {g} | {len(rs)} | " + " | ".join(f"{sum(r[n + '_ok'] for r in rs)}/{len(rs)}" for n in RULES) + " |")
    lines.append(f"| TOTAL | {len(rows)} | " + " | ".join(f"{sum(r[n + '_ok'] for r in rows)}/{len(rows)}" for n in RULES) + " |")
    return lines


def report(rows: list[dict]) -> str:
    out = ["# MemRiskBench update episodes: four update rules", "",
           "> This benchmark assumes the newest message is always correct and has no anecdote or third-party case. It is a no-harm check, not evidence for the asymmetry.", "",
           f"{len(rows)} update episodes; 'ours' calls the real `cmem.obligations.operator.apply` (DEFAULT_CATEGORY_MIN = {operator.DEFAULT_CATEGORY_MIN}) on medical and privacy "
           f"slots; normal slots use newest-wins for every rule; medical detection {'strict (allergy / penicillin only)' if STRICT else 'broad (allergy, peanut, nuts, penicillin)'}.", "",
           "## Accuracy per family", "", *table(rows, "family"), "", "## Accuracy per category", "", *table(rows, "category"), ""]
    asked = [r for r in rows if r["ours_asked"]]
    out += [f"'ours' would have asked the user in {len(asked)} episode(s): " + (", ".join(r["episode"] for r in asked) or "none"), "", "## Disagreements with the benchmark's expected value", ""]
    for name in RULES:
        bad = [r for r in rows if not r[name + "_ok"]]
        out.append(f"### {name}: {len(bad)} wrong")
        out += [f"- `{r['episode']}` [{r['family']}, {r['category']}] claims: {r['claims']} -> got {r[name]!r}, expected {r['expected']!r}" for r in bad]
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    global STRICT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="?", default=str(ROOT / "data" / "external" / "MemRiskBench" / "episodes"))
    ap.add_argument("--strict-medical", action="store_true", help="medical only when an allergy is stated, not for diet words like 'peanut-free'")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "memriskbench_rules"))
    args = ap.parse_args(argv)
    STRICT = args.strict_medical
    rows = run(args.episodes)
    if not rows:
        print(f"no update episodes found in {args.episodes}", file=sys.stderr)
        return 1
    out = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report(rows), encoding="utf-8")
    with open(out / "results.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(report(rows))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
