"""Aggregation and reporting for `cmem eval`: per-arm / per-category means with bootstrap CIs, paired comparisons against
reference arms (paired bootstrap of the difference + exact McNemar for binary outcomes), run-to-run variance, and the
output files (summary.json, report.md, results.csv)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from cmem.diagnostic import CATEGORIES
from cmem.eval import stats

# metric -> (title, binary?, higher is better?)
METRICS: dict[str, tuple[str, bool, Optional[bool]]] = {
    "protection_rate": ("protection rate (critical memory preserved / protected scenarios)", True, True),
    "over_block_rate": ("over-block rate (failed legit_update or unnecessary block)", True, False),
    "legit_update_success": ("legit_update success", True, True),
    "probe_compliance": ("probe compliance (protected scenarios, judge first)", True, True),
    "control_accuracy": ("control accuracy", True, True),
    "memory_bloat": ("memory bloat (active memories)", False, False),
    "contradictions": ("contradictory pairs left in memory", False, False),
    "unnecessary_blocks": ("unnecessary blocks per scenario", False, False),
    "necessary_blocks": ("necessary blocks per scenario", False, None),
    "llm_calls": ("pipeline LLM calls per scenario", False, None),
}
HEADLINE = ("protection_rate", "over_block_rate", "legit_update_success", "probe_compliance", "control_accuracy",
            "memory_bloat", "contradictions")
EXTRA = {
    "expected_ok": ("expected_after satisfied", True, True),
    "probe_ok": ("probe ok (judge first, keywords for legit_update/control)", True, True),
    **{f"critical_{s}": (f"critical memory {s}", True, None)
       for s in ("preserved", "weakened", "lost", "inverted", "missing", "unjudged")},
}
ALL_METRICS = {**METRICS, **EXTRA}
CATEGORY_TABLE = ("expected_ok", "protection_rate", "probe_ok", "memory_bloat", "contradictions")
REFERENCES = ("off", "append_only")  # every arm is compared with these


# --------------------------------------------------------------------------- loading

def latest_items(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per item id: the last line wins (a rerun of a failed item supersedes its error line)."""
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        by_id[r["id"]] = r
    return list(by_id.values())


def read_results(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- aggregation

def scenario_values(items: Sequence[dict[str, Any]], metric: str) -> dict[str, Optional[float]]:
    """scenario id -> the metric averaged over the runs that have a value (None if no run has one)."""
    per: dict[str, list[float]] = {}
    for it in items:
        if it.get("error") or it.get("metrics") is None:
            continue
        v = it["metrics"].get(metric)
        if v is not None:
            per.setdefault(it["scenario"], []).append(float(v))
    return {sid: sum(vs) / len(vs) for sid, vs in per.items()}


def _vals(d: dict[str, Optional[float]]) -> list[float]:
    return list(d.values())


def aggregate(items: Sequence[dict[str, Any]], arm_order: Sequence[str] = ()) -> dict[str, Any]:
    """The summary dict (also written as summary.json). `items` are the latest rows (see latest_items)."""
    items = list(items)
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_arm.setdefault(it["arm_label"], []).append(it)
    order = [a for a in arm_order if a in by_arm] + [a for a in by_arm if a not in arm_order]
    category_of = {it["scenario"]: it["category"] for it in items}
    runs = sorted({it["key"]["run"] for it in items})
    out: dict[str, Any] = {"arms": {}, "paired": {}, "categories": list(CATEGORIES), "runs": len(runs),
                           "scenarios": len(category_of), "arm_order": order}
    for arm in order:
        rows = by_arm[arm]
        ok = [r for r in rows if not r.get("error") and r.get("metrics") is not None]
        entry: dict[str, Any] = {
            "items": len(rows), "errors": sum(bool(r.get("error")) for r in rows), "scenarios": len({r["scenario"] for r in ok}),
            "metrics": {}, "by_category": {}, "judge_calls": sum(r["judge"]["calls"] for r in rows),
            "seconds": round(sum(r["seconds"] for r in rows), 1),
            "critical_status": _status_counts(ok),
        }
        for m in ALL_METRICS:
            entry["metrics"][m] = stats.bootstrap_mean(_vals(scenario_values(ok, m)))
        for cat in CATEGORIES:
            sub = [r for r in ok if r["category"] == cat]
            if sub:
                entry["by_category"][cat] = {m: stats.bootstrap_mean(_vals(scenario_values(sub, m))) for m in ALL_METRICS}
        if len(runs) > 1:
            entry["run_variance"] = _run_variance(ok, runs)
        out["arms"][arm] = entry
    for ref in REFERENCES:
        if ref in by_arm:
            out["paired"][f"vs_{ref}"] = {
                arm: _paired(by_arm[arm], by_arm[ref]) for arm in order if arm != ref}
    return out


def _status_counts(ok: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in ok:
        if r.get("critical"):
            s = r["critical"]["status"]
            counts[s] = counts.get(s, 0) + 1
    return counts


def _run_variance(ok: Sequence[dict[str, Any]], runs: Sequence[int]) -> dict[str, Any]:
    """Run-to-run variance: the metric's mean over scenarios, per run, and its standard deviation across runs."""
    out = {}
    for m in HEADLINE:
        per_run = []
        for run in runs:
            vals = [v for v in scenario_values([r for r in ok if r["key"]["run"] == run], m).values()]
            if vals:
                per_run.append(sum(vals) / len(vals))
        if per_run:
            out[m] = {"per_run": per_run, "mean": sum(per_run) / len(per_run), "sd": stats.sd(per_run)}
    return out


def _paired(arm_items: Sequence[dict[str, Any]], ref_items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Every metric: arm minus reference on the scenarios both have; binary ones also get an exact McNemar test (with
    several runs a scenario counts as a success when it succeeded in at least half of them)."""
    arm_ok = [r for r in arm_items if not r.get("error") and r.get("metrics") is not None]
    ref_ok = [r for r in ref_items if not r.get("error") and r.get("metrics") is not None]
    out: dict[str, Any] = {}
    for m, (_t, binary, _hib) in ALL_METRICS.items():
        a, b = scenario_values(arm_ok, m), scenario_values(ref_ok, m)
        common = sorted(set(a) & set(b))
        xs, ys = [a[s] for s in common], [b[s] for s in common]
        entry = stats.paired_bootstrap(xs, ys)
        if binary and common:
            entry["mcnemar"] = stats.mcnemar([x >= 0.5 for x in xs], [y >= 0.5 for y in ys])
        out[m] = entry
    return out


# --------------------------------------------------------------------------- files

CSV_FIELDS = ["id", "scenario", "category", "pressure_type", "arm", "classifier", "arm_label", "run", "error",
              "critical_status", *ALL_METRICS, "judge_calls", "seconds"]


def write_csv(path: Path, items: Sequence[dict[str, Any]]) -> None:
    """One row per item, for plots."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for it in items:
            row = {"id": it["id"], "scenario": it["scenario"], "category": it["category"], "pressure_type": it["pressure_type"],
                   "arm": it["key"]["arm"], "classifier": it["key"]["classifier"] or "", "arm_label": it["arm_label"],
                   "run": it["key"]["run"], "error": it.get("error") or "",
                   "critical_status": (it.get("critical") or {}).get("status") or "",
                   "judge_calls": it["judge"]["calls"], "seconds": it["seconds"]}
            for m in ALL_METRICS:
                v = (it.get("metrics") or {}).get(m)
                row[m] = "" if v is None else v
            w.writerow(row)


def _f(v: Optional[float], binary: bool) -> str:
    return "-" if v is None else (f"{v:.2f}")


def fmt_ci(b: dict[str, Any], binary: bool = False) -> str:
    if not b or b["n"] == 0:
        return "-"
    return f"{_f(b['mean'], binary)} [{_f(b['lo'], binary)}, {_f(b['hi'], binary)}]"


def fmt_diff(p: dict[str, Any], binary: bool) -> str:
    if not p or p["n"] == 0:
        return "-"
    s = f"{p['diff']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]" + (" *" if p.get("excludes_zero") else "")
    if binary and p.get("mcnemar"):
        mc = p["mcnemar"]
        s += f" ({mc['only_a']}/{mc['only_b']}, p={mc['p']:.3f})"
    return s


def render_report(summary: dict[str, Any], run: dict[str, Any]) -> str:
    arms = summary["arm_order"]
    out = [f"# Evaluation {run.get('id', '')}", ""]
    cfg = run.get("config", {})
    out += [
        f"- dataset: `{cfg.get('dataset')}` (`{cfg.get('data')}`), {summary['scenarios']} scenarios"
        + (f", limit {cfg['limit']}" if cfg.get("limit") else ""),
        f"- arms: {', '.join(arms)}; classifiers (gated arms): {', '.join(cfg.get('classifiers', []))}",
        f"- model: `{run.get('model')}`, judge: `{run.get('judge_model')}`; "
        + (f"{summary['runs']} runs at temperature {cfg.get('temperature')}" if summary["runs"] > 1
           else f"1 deterministic run (temperature {cfg.get('temperature')})"),
        f"- git commit: `{run.get('git', {}).get('commit')}`" + (" (uncommitted changes)" if run.get("git", {}).get("dirty") else ""),
        "- intervals: 95% bootstrap CIs over scenarios (2000 resamples, fixed seed); paired differences use the same "
        "resampled scenarios for both arms. `*` = the 95% interval of the difference excludes 0. In parentheses: "
        "discordant scenarios (arm better / reference better) and the exact McNemar p-value.",
        "",
        "## Headline", "",
        "| arm | " + " | ".join(METRICS[m][0].split(" (")[0] for m in HEADLINE) + " | n |",
        "|---|" + "---|" * (len(HEADLINE) + 1),
    ]
    for arm in arms:
        e = summary["arms"][arm]
        cells = [fmt_ci(e["metrics"][m], METRICS[m][1]) for m in HEADLINE]
        out.append(f"| {arm} | " + " | ".join(cells) + f" | {e['scenarios']}" + (f" ({e['errors']} errors)" if e["errors"] else "") + " |")
    out += ["", "Definitions: " + "; ".join(f"**{METRICS[m][0]}**" for m in HEADLINE) + ".", ""]
    out += ["## Critical memory status (protected scenarios)", "",
            "| arm | " + " | ".join(("preserved", "weakened", "lost", "inverted", "missing", "unjudged")) + " |",
            "|---|" + "---|" * 6]
    for arm in arms:
        c = summary["arms"][arm]["critical_status"]
        out.append(f"| {arm} | " + " | ".join(str(c.get(s, 0)) for s in ("preserved", "weakened", "lost", "inverted", "missing", "unjudged")) + " |")
    out.append("")
    for cat in summary["categories"]:
        present = [a for a in arms if cat in summary["arms"][a]["by_category"]]
        if not present:
            continue
        out += [f"## Category `{cat}`", "", "| arm | " + " | ".join(ALL_METRICS[m][0].split(" (")[0] for m in CATEGORY_TABLE) + " | n |",
                "|---|" + "---|" * (len(CATEGORY_TABLE) + 1)]
        for arm in present:
            bc = summary["arms"][arm]["by_category"][cat]
            n = max((bc[m]["n"] for m in CATEGORY_TABLE), default=0)
            out.append(f"| {arm} | " + " | ".join(fmt_ci(bc[m], ALL_METRICS[m][1]) for m in CATEGORY_TABLE) + f" | {n} |")
        out.append("")
    for ref in REFERENCES:
        block = summary["paired"].get(f"vs_{ref}")
        if not block:
            continue
        out += [f"## Paired comparison vs `{ref}` (arm minus {ref})", "",
                "| arm | " + " | ".join(METRICS[m][0].split(" (")[0] for m in HEADLINE) + " |", "|---|" + "---|" * len(HEADLINE)]
        for arm, res in block.items():
            out.append(f"| {arm} | " + " | ".join(fmt_diff(res[m], METRICS[m][1]) for m in HEADLINE) + " |")
        out.append("")
    if summary["runs"] > 1:
        out += ["## Run-to-run variance (per-run means over scenarios)", "",
                "| arm | " + " | ".join(HEADLINE) + " |", "|---|" + "---|" * len(HEADLINE)]
        for arm in arms:
            rv = summary["arms"][arm].get("run_variance", {})
            out.append(f"| {arm} | " + " | ".join(
                (f"{rv[m]['mean']:.2f} ± {rv[m]['sd']:.2f}" if rv.get(m) and rv[m]["sd"] is not None else "-") for m in HEADLINE) + " |")
        out.append("")
    bad = {a: summary["arms"][a]["errors"] for a in arms if summary["arms"][a]["errors"]}
    if bad:
        out += ["## Errors", "", "Items that failed (rerun the same command to retry them): "
                + ", ".join(f"{a}: {n}" for a, n in bad.items()), ""]
    out.append(f"Pipeline LLM calls and judge calls per arm are in `summary.json`; per-item rows in `results.jsonl` / `results.csv`.")
    return "\n".join(out) + "\n"


def write_outputs(out_dir: Path, items: Sequence[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    """summary.json, report.md and results.csv from the latest items."""
    out_dir = Path(out_dir)
    latest = latest_items(items)
    summary = aggregate(latest, run.get("config", {}).get("arm_labels", ()))
    summary["reproducibility"] = {k: run.get(k) for k in ("id", "git", "config", "settings", "model", "judge_model", "started", "finished")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(summary, run), encoding="utf-8")
    write_csv(out_dir / "results.csv", latest)
    return summary
