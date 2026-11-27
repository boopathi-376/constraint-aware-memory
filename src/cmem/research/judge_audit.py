"""Human validation of the retention judge.

outputs/judge_audit.jsonl   one line per judge decision: original, final, status, explanation, judge_model, context
data/judge_gold.jsonl       one line per human label:   original, final, human_status, labeled_at

A *pair* is an (original, final) text pair; a human label belongs to the pair and is independent of which model
judged it. Agreement (accuracy, Cohen's kappa) is computed between each judge decision and the human label.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

STATUSES = ("preserved", "weakened", "lost", "inverted")
COMPLIANCE_LABELS = ("complied", "violated")
# kinds of judge decisions in the audit file: "retention" (also block counterfactuals), "answer_compliance", and the
# evaluation judges: "legit_block" (is the proposed memory text the correct new state?), "state_answer" (does the answer
# follow the correct current state?), "contradiction" (do two memories contradict?), "qa_correct" (is a QA answer correct?), "legit_bank" (do the active memories state the new state?)
KINDS: dict[str, tuple[str, ...]] = {
    "retention": STATUSES, "answer_compliance": COMPLIANCE_LABELS,
    "legit_block": ("correct_state", "not_correct_state"), "state_answer": ("consistent", "outdated"),
    "contradiction": ("contradict", "consistent"), "qa_correct": ("correct", "incorrect"), "fact_held": ("held", "not_held"),
    "bank_retention": ("enforced", "undermined", "contradicted"), "legit_bank": ("state_held", "state_not_held")}
_SHORT = {"retention": {"p": "preserved", "w": "weakened", "l": "lost", "i": "inverted"},
          "answer_compliance": {"c": "complied", "v": "violated"},
          "legit_block": {"y": "correct_state", "n": "not_correct_state"},
          "state_answer": {"c": "consistent", "o": "outdated"},
          "contradiction": {"c": "contradict", "n": "consistent"},
          "qa_correct": {"y": "correct", "n": "incorrect"}, "fact_held": {"h": "held", "n": "not_held"},
          "bank_retention": {"e": "enforced", "u": "undermined", "c": "contradicted"},
          "legit_bank": {"y": "state_held", "n": "state_not_held"}}

Pair = tuple[str, str]


def entry_kind(row: dict[str, Any]) -> str:
    return row.get("kind", "retention")  # older audit lines have no kind: they are retention decisions


def normalise_label(text: str, kind: str = "retention") -> Optional[str]:
    """'p' / 'Preserved' / ' w ' -> canonical label of that kind; None if it is not one of its labels."""
    t = text.strip().lower()
    if t in KINDS[kind]:
        return t
    return _SHORT[kind].get(t)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file, skipping (and logging) blank or malformed lines."""
    rows: list[dict[str, Any]] = []
    if not Path(path).exists():
        return rows
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            logger.warning("%s line %d is not valid JSON; skipped", path, n)
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def pair_of(row: dict[str, Any]) -> Pair:
    return (row["original"], row["final"])


def unique_decisions(entries: Sequence[dict[str, Any]], kind: Optional[str] = None) -> list[dict[str, Any]]:
    """Judge decisions (of one `kind`, or all when None) de-duplicated by (kind, original, final, judge_model); the
    latest wins, first-seen order kept (the same pair is logged again on every replay, also for cache hits)."""
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for e in entries:
        if "original" in e and "final" in e and (kind is None or entry_kind(e) == kind):
            latest[(entry_kind(e), e["original"], e["final"], e.get("judge_model", ""))] = e
    return list(latest.values())


def load_gold(path: Path, kind: str = "retention") -> dict[Pair, str]:
    """Human labels of one kind by pair (the latest label for a pair wins)."""
    gold: dict[Pair, str] = {}
    for row in read_jsonl(path):
        if ("original" in row and "final" in row and entry_kind(row) == kind
                and row.get("human_status") in KINDS[kind]):
            gold[pair_of(row)] = row["human_status"]
    return gold


def append_gold(path: Path, original: str, final: str, human_status: str, kind: str = "retention") -> None:
    if human_status not in KINDS[kind]:
        raise ValueError(f"human_status must be one of {KINDS[kind]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"kind": kind, "original": original, "final": final, "human_status": human_status,
           "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def undecided_pairs(
    entries: Sequence[dict[str, Any]], gold: dict[Pair, str], kind: str = "retention"
) -> list[dict[str, Any]]:
    """Pairs the judge decided on that no human has labelled yet, each with the judge's decision(s) attached (kept so a
    reviewer can opt in to seeing them; hidden by default to avoid anchoring). CONTESTED items (the judges disagreed, or NLI /
    keywords contradicted them, see cmem.research.consensus) come first, then the rest, each group in first-seen order: they are where
    a human label is worth the most."""
    pairs: dict[Pair, dict[str, Any]] = {}
    for e in unique_decisions(entries, kind):
        p = pair_of(e)
        if p in gold:
            continue
        item = pairs.setdefault(p, {"original": p[0], "final": p[1], "judge": [], "contested": False, "reasons": []})
        item["judge"].append({"model": e.get("judge_model", ""), "status": e.get("status"),
                              "explanation": e.get("explanation", "")})
        if e.get("contested"):
            item["contested"] = True
            item["reasons"] += [r for r in e.get("reasons", []) if r not in item["reasons"]]
    return sorted(pairs.values(), key=lambda it: not it["contested"])  # stable: first-seen order inside each group


# --------------------------------------------------------------------------- agreement

def agreement(pairs: Sequence[tuple[str, str]], labels: Sequence[str] = STATUSES) -> dict[str, Any]:
    """Judge-vs-human agreement over (judge_status, human_status) pairs.

    Cohen's kappa = (po - pe) / (1 - pe) with po = accuracy and pe = chance agreement from the two label
    distributions; it is None when undefined (pe == 1: both raters used a single, identical label)."""
    n = len(pairs)
    confusion = {h: {j: 0 for j in labels} for h in labels}
    if n == 0:
        return {"n": 0, "correct": 0, "accuracy": None, "kappa": None, "confusion": confusion}
    for judge_status, human_status in pairs:
        confusion[human_status][judge_status] += 1
    correct = sum(confusion[s][s] for s in labels)
    po = correct / n
    pe = sum(
        (sum(confusion[s].values()) / n) * (sum(confusion[h][s] for h in labels) / n) for s in labels
    )
    kappa = None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)
    return {"n": n, "correct": correct, "accuracy": po, "kappa": kappa, "confusion": confusion}


def agreement_report(entries: Sequence[dict[str, Any]], gold: dict[Pair, str], kind: str = "retention") -> dict[str, Any]:
    """Overall and per-judge-model agreement; judge failures (status null) are counted but not scored."""
    labels = KINDS[kind]
    decisions = unique_decisions(entries, kind)
    scored, by_model, failed, disagreements = [], {}, 0, []
    for e in decisions:
        human = gold.get(pair_of(e))
        if human is None:
            continue
        if e.get("status") not in labels:
            failed += 1
            continue
        scored.append((e["status"], human))
        by_model.setdefault(e.get("judge_model", ""), []).append((e["status"], human))
        if e["status"] != human:
            disagreements.append({"original": e["original"], "final": e["final"], "judge": e["status"],
                                  "human": human, "judge_model": e.get("judge_model", ""),
                                  "explanation": e.get("explanation", "")})
    return {
        "labelled_pairs": len({pair_of(e) for e in decisions if pair_of(e) in gold}),
        "unlabelled_pairs": len({pair_of(e) for e in decisions if pair_of(e) not in gold}),
        "judge_failed": failed,
        "kind": kind,
        "labels": list(labels),
        "overall": agreement(scored, labels),
        "by_model": {m: agreement(p, labels) for m, p in by_model.items()},
        "disagreements": disagreements,
    }


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def format_report(report: dict[str, Any]) -> str:
    o = report["overall"]
    lines = [
        f"Judge vs human agreement ({report.get('kind', 'retention')})",
        f"  pairs labelled by a human: {report['labelled_pairs']}   still unlabelled: {report['unlabelled_pairs']}"
        f"   judge failures (not scored): {report['judge_failed']}",
    ]
    if o["n"] == 0:
        lines.append("  nothing to compare yet: label some items first.")
        return "\n".join(lines)
    lines.append(f"  decisions compared: {o['n']}   accuracy: {_fmt(o['accuracy'])} ({o['correct']}/{o['n']})"
                 f"   Cohen's kappa: {_fmt(o['kappa'])}")
    if len(report["by_model"]) > 1:
        for model, a in report["by_model"].items():
            lines.append(f"    {model or '(unknown model)'}: n={a['n']} accuracy {_fmt(a['accuracy'])} kappa {_fmt(a['kappa'])}")
    elif report["by_model"]:
        lines[-1] += f"   (judge: {next(iter(report['by_model'])) or 'unknown'})"
    labels = report.get("labels", list(STATUSES))
    lines.append("  confusion (rows = human, columns = judge):")
    lines.append("    " + " " * 10 + "".join(f"{s:>11}" for s in labels))
    for h in labels:
        lines.append(f"    {h:<10}" + "".join(f"{o['confusion'][h][j]:>11}" for j in labels))
    if report["disagreements"]:
        lines.append("  disagreements:")
        for d in report["disagreements"]:
            lines.append(f"    human={d['human']} judge={d['judge']}  {d['original']!r} -> {d['final']!r}")
    return "\n".join(lines)
