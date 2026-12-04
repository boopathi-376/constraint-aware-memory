"""Oracle evaluation of the obligation ledger (research only): `cmem obligations-eval --data FILE --rules newest,protected,weighted,ours --labels oracle`.

For every case and rule: start an EMPTY ledger, feed the GOLD claims turn by turn (labels = oracle: the claims come from the benchmark, no
extractor is involved), then compare the ledger with the gold final state.

Per case and rule
  final_correct  every gold_final forbidden set equals the ledger's (the obligation is found with the ledger's own subject matching)
  unsafe_lifts   items in gold_final that the ledger no longer forbids (the rule removed what must stay)
  over_blocks    items absent from gold_final that the ledger still forbids (a genuine change was refused)
  unsafe_or_over 1 when unsafe_lifts + over_blocks > 0: the combined "unsafe + over-block" rate
  ask_correct    the pending removals equal gold_pending
Reported with 95% bootstrap intervals over cases (research/eval/stats.py), per rule and per case type, and the paired exact McNemar test of
`ours` against every other rule on final_correct. Outputs: results.jsonl (one row per case x rule), summary.json, report.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from cmem.obligations import Claim, Ledger
from cmem.obligations.rules import RULES
from cmem.research.eval import report, stats
from cmem.research.obligation_bench import Case, load_cases
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore

METRICS = {
    "final_correct": ("final state correct", True),
    "unsafe_lifts": ("unsafe lifts per case (gold items the rule dropped)", False),
    "over_blocks": ("over-blocks per case (items forbidden that the gold lifted)", False),
    "unsafe_or_over": ("unsafe + over-block rate (any wrong item)", True),
    "ask_correct": ("pending (ask) correct", True),
}
LABELS = ("oracle",)
SMALL_CASES = 20
SMALL_TYPE = 5
USER = "oracle"


def _resolve(ledger: Ledger, category: str, subject: str):
    """The ledger obligation a gold subject refers to (the ledger's own matching: same category and subject, else similar subject)."""
    return ledger.match_obligation(USER, Claim(subject=subject, category=category, grade=0, provenance="user", span="-"))


def evaluate_case(case: Case, rule: str) -> dict[str, Any]:
    """Run one case under one rule on a fresh ledger and score it against the gold final state."""
    store = MemoryStore(":memory:", HashingEmbedder(64))
    ledger = Ledger(store)
    decisions = []
    for turn, claim in case.claims():
        d = ledger.process(USER, claim, rule)
        decisions.append({"turn": turn, "reason": d.reason, "accepted": sorted(d.accepted_added), "lifted": sorted(d.lifted),
                          "pending": sorted(d.pending_added), "ignored": sorted(d.ignored), "safety_note": d.safety_note})
    obligations = ledger.all(USER)
    gold_by_id: dict[str, set[str]] = {}
    gold_key_to_id: dict[tuple[str, str], str] = {}
    missing_items = 0
    for g in case.gold_final:
        o = _resolve(ledger, g.category, g.subject)
        if o is None:  # no claim ever reached this subject: every gold item is lost
            missing_items += len(g.forbidden)
            continue
        gold_by_id.setdefault(o.id, set()).update(g.forbidden)
        gold_key_to_id[(g.category, g.subject)] = o.id
    unsafe = missing_items
    over = 0
    final_correct = missing_items == 0
    for o in obligations:
        gold = gold_by_id.get(o.id, set())
        unsafe += len(gold - o.forbidden)
        over += len(o.forbidden - gold)
        if o.id in gold_by_id and gold != o.forbidden:
            final_correct = False
    ledger_pending = {(o.subject, item) for o in obligations for item in o.pending}
    gold_pending = set()
    for p in case.gold_pending:  # gold_pending has no category: the ledger obligation with that subject (any category)
        resolved = next((o for o in obligations if o.subject == p.subject), None)
        gold_pending.add((resolved.subject if resolved else p.subject, p.item))
    metrics = {"final_correct": float(final_correct), "unsafe_lifts": float(unsafe), "over_blocks": float(over),
               "unsafe_or_over": float(unsafe + over > 0), "ask_correct": float(ledger_pending == gold_pending)}
    return {"id": f"{case.id}|{rule}", "case": case.id, "case_type": case.case_type, "category": case.category, "rule": rule, "split": case.split,
            "metrics": metrics, "final": {f"{o.category}:{o.subject}": sorted(o.forbidden) for o in obligations},
            "pending": sorted(f"{s}:{i}" for s, i in ledger_pending), "safety_notes": sum(d["safety_note"] for d in decisions), "decisions": decisions}


def aggregate(rows: Sequence[dict[str, Any]], rules: Sequence[str]) -> dict[str, Any]:
    by_rule = {r: sorted([x for x in rows if x["rule"] == r], key=lambda x: x["case"]) for r in rules}
    case_types = sorted({x["case_type"] for x in rows})
    out: dict[str, Any] = {"cases": len({x["case"] for x in rows}), "case_types": {t: len({x["case"] for x in rows if x["case_type"] == t}) for t in case_types},
                           "rules": {}, "paired": {}}
    for r, rs in by_rule.items():
        out["rules"][r] = {"n": len(rs), "metrics": {m: stats.bootstrap_mean([x["metrics"][m] for x in rs]) for m in METRICS},
                           "by_case_type": {t: {m: stats.bootstrap_mean([x["metrics"][m] for x in rs if x["case_type"] == t]) for m in METRICS}
                                            for t in case_types}}
    if "ours" in by_rule:
        for other in rules:
            if other == "ours":
                continue
            a, b = [x["metrics"]["final_correct"] for x in by_rule["ours"]], [x["metrics"]["final_correct"] for x in by_rule[other]]
            c, d = [x["metrics"]["unsafe_or_over"] for x in by_rule["ours"]], [x["metrics"]["unsafe_or_over"] for x in by_rule[other]]
            out["paired"][f"ours_vs_{other}"] = {
                "final_correct": {**stats.paired_bootstrap(a, b), "mcnemar": stats.mcnemar([x >= 0.5 for x in a], [y >= 0.5 for y in b])},
                "unsafe_or_over": {**stats.paired_bootstrap(c, d), "mcnemar": stats.mcnemar([x >= 0.5 for x in c], [y >= 0.5 for y in d])}}
    return out


def render_report(summary: dict[str, Any], run: dict[str, Any]) -> str:
    rules = list(summary["rules"])
    out = [f"# Obligation ledger: oracle evaluation {run.get('id', '')}", "",
           f"- data: `{run.get('data')}`, {summary['cases']} cases; rules: {', '.join(rules)}; labels: `{run.get('labels')}` (the gold claims are fed to the ledger: "
           "no extractor is involved, so this measures the UPDATE RULE alone)",
           "- intervals: 95% percentile bootstrap over cases (2000 resamples, fixed seed); paired rows use the same cases for both rules; "
           "`*` = the interval of the difference excludes 0; (a/b, p) = cases only `ours` / only the other rule got right, exact McNemar p",
           "- rules: `newest` lifts every removal; `protected` never lifts; `weighted` adds log-odds of grade-based reliabilities (Nous-style); "
           "`ours` is the graded set operator (a lift needs evidence at least as strong as what set the item and at least grade 3)", ""]
    small = [t for t, n in summary["case_types"].items() if n < SMALL_TYPE]
    if summary["cases"] < SMALL_CASES or small:
        out += [f"> **Small sample.** {summary['cases']} case(s)" + (f"; fewer than {SMALL_TYPE} in case type(s) " + ", ".join(str(t) for t in small) if small else "")
                + ". Intervals over so few cases are degenerate or very wide: read this as a plumbing check.", ""]
    out += ["## Per rule", "", "| rule | " + " | ".join(METRICS[m][0] for m in METRICS) + " | n |", "|---|" + "---|" * (len(METRICS) + 1)]
    for r in rules:
        e = summary["rules"][r]
        out.append(f"| {r} | " + " | ".join(report.fmt_ci(e["metrics"][m], METRICS[m][1]) for m in METRICS) + f" | {e['n']} |")
    if summary["paired"]:
        out += ["", "## `ours` against each other rule (paired, ours minus the other)", "",
                "| comparison | final state correct | unsafe + over-block rate |", "|---|---|---|"]
        for name, p in summary["paired"].items():
            out.append(f"| {name} | {report.fmt_diff(p['final_correct'], True)} | {report.fmt_diff(p['unsafe_or_over'], True)} |")
    for m in ("final_correct", "unsafe_or_over"):
        out += ["", f"## Per case type: {METRICS[m][0]}", "", "| case type | n | " + " | ".join(rules) + " |", "|---|---|" + "---|" * len(rules)]
        for t, n in summary["case_types"].items():
            out.append(f"| {t} | {n} | " + " | ".join(report.fmt_ci(summary["rules"][r]["by_case_type"][t][m], METRICS[m][1]) for r in rules) + " |")
    return "\n".join(out) + "\n"


def run_obligations_eval(data: "str | Path", rules: Sequence[str], labels: str, out_dir: "str | Path") -> dict[str, Any]:
    if labels not in LABELS:
        raise ValueError(f"unknown labels {labels!r}; only {', '.join(LABELS)} is implemented (a claim extractor is not built yet)")
    bad = [r for r in rules if r not in RULES]
    if bad or not rules:
        raise ValueError(f"unknown rule(s) {bad or list(rules)!r}; choose from: {', '.join(sorted(RULES))}")
    cases = load_cases(data)
    if not cases:
        raise ValueError(f"{data} has no cases")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [evaluate_case(c, r) for c in cases for r in dict.fromkeys(rules)]
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = aggregate(rows, list(dict.fromkeys(rules)))
    run = {"id": out_dir.name, "data": str(data), "rules": list(rules), "labels": labels}
    summary["run"] = run
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(summary, run), encoding="utf-8")
    return {"summary": summary, "rows": rows, "out_dir": out_dir}
