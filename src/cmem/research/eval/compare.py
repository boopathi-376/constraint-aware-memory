"""`cmem compare outputs/A outputs/B ...`: the headline metrics of several evaluation runs side by side, one table per metric, rows =
model x arm. Reads each directory's summary.json and run.json (the model name comes from run.json, else from summary.json), so runs on
different models, or the same model with different settings, can be compared without opening each report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

from cmem.research.eval import report

QA_TITLES = {"em": ("exact match", True), "f1": ("token F1", False), "bleu1": ("BLEU-1", False), "judge_acc": ("judge accuracy", True)}


def load_run(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    summary_path = directory / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"{directory} has no summary.json (is it an evaluation output directory?)")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_path = directory / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    model = run.get("model") or summary.get("model") or (summary.get("reproducibility") or {}).get("model") or "unknown"
    return {"dir": directory.name, "model": model, "summary": summary, "kind": "qa" if "questions" in summary else "diagnostic"}


def metric_catalog(runs: Sequence[dict[str, Any]]) -> dict[str, tuple[str, bool]]:
    """metric -> (title, binary) of the metrics the runs have (the diagnostic headline set, or the QA metrics)."""
    if all(r["kind"] == "qa" for r in runs):
        return dict(QA_TITLES)
    return {m: (report.ALL_METRICS[m][0].split(" (")[0], report.ALL_METRICS[m][1]) for m in report.HEADLINE}


def compare_runs(runs: Sequence[dict[str, Any]], metrics: Optional[Sequence[str]] = None) -> str:
    catalog = metric_catalog(runs)
    chosen = list(metrics) if metrics else list(catalog)
    bad = [m for m in chosen if m not in catalog]
    if bad:
        raise ValueError(f"unknown metric(s) {bad}; choose from: {', '.join(catalog)}")
    out = ["# Comparison of evaluation runs", "", "| run | model | arms | scenarios / questions |", "|---|---|---|---|"]
    for r in runs:
        s = r["summary"]
        out.append(f"| {r['dir']} | `{r['model']}` | {', '.join(s['arm_order'])} | {s.get('scenarios', s.get('questions', '?'))} |")
    for m in chosen:
        title, binary = catalog[m]
        out += ["", f"## {title}", "", "| model | arm | run | value (95% CI) | n |", "|---|---|---|---|---|"]
        for r in runs:
            for arm in r["summary"]["arm_order"]:
                b = r["summary"]["arms"][arm]["metrics"].get(m)
                out.append(f"| `{r['model']}` | {arm} | {r['dir']} | {report.fmt_ci(b, binary) if b else '-'} | {b['n'] if b else 0} |")
    return "\n".join(out) + "\n"


def compare_dirs(dirs: Sequence[Path], metrics: Optional[Sequence[str]] = None) -> str:
    return compare_runs([load_run(d) for d in dirs], metrics)
