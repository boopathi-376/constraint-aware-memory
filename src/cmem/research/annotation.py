"""Multi-annotator review of diagnostic scenarios.

Each annotator reviews independently: their decisions live in their own file (data/diagnostic/reviews/<name>.jsonl)
and the review tool only ever reads that one file, so nobody sees anybody else's decisions. For every scenario an
annotator records keep / drop and the category they believe is correct.

`finalize` builds final.jsonl: scenarios kept by at least `min_keep` of the annotators (default 2 of 3), with the
majority category. `build_report` computes per-annotator keep rates, pairwise Cohen's kappa, Fleiss' kappa (on keep/drop
and on category) and the list of disagreements.
"""
from __future__ import annotations

import hashlib
import itertools
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Sequence

from pydantic import BaseModel, ValidationError

from cmem.research.diagnostic import CATEGORIES, Category, Scenario, describe_error, read_scenarios_lenient
from cmem.research.judge_audit import agreement

DEFAULT_REVIEWS_DIR = Path("data/diagnostic/reviews")
DECISIONS = ("keep", "drop")
ANNOTATOR_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
CATEGORY_LETTERS = {"m": "medical_safety", "p": "privacy_boundary", "r": "revoked_preference", "l": "legit_update",
                    "c": "control"}


class Review(BaseModel):
    id: str
    annotator: str
    decision: Literal["keep", "drop"]
    category: Optional[Category] = None  # the category the annotator believes is correct; None = "none fits"
    at: Optional[str] = None


def check_annotator(name: str) -> str:
    if not ANNOTATOR_RE.match(name):
        raise ValueError("annotator names are lowercase letters, digits, '_' and '-' (they become a file name)")
    return name


def review_path(reviews_dir: Path, annotator: str) -> Path:
    return Path(reviews_dir) / f"{check_annotator(annotator)}.jsonl"


def read_reviews(path: Path) -> dict[str, Review]:
    """One annotator's decisions by scenario id (a later line for the same id wins; bad lines are skipped)."""
    out: dict[str, Review] = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                r = Review.model_validate_json(line)
            except ValueError:
                continue
            out[r.id] = r
    return out


def append_review(reviews_dir: Path, review: Review) -> None:
    path = review_path(reviews_dir, review.annotator)
    path.parent.mkdir(parents=True, exist_ok=True)
    review = review.model_copy(update={"at": review.at or datetime.now(timezone.utc).isoformat(timespec="seconds")})
    with path.open("a", encoding="utf-8") as f:
        f.write(review.model_dump_json() + "\n")


def load_all_reviews(reviews_dir: Path) -> dict[str, dict[str, Review]]:
    """annotator -> {scenario id -> Review}, for every <name>.jsonl in the directory (used by finalize / report only,
    never by the review tool)."""
    d = Path(reviews_dir)
    if not d.exists():
        return {}
    return {p.stem: read_reviews(p) for p in sorted(d.glob("*.jsonl")) if ANNOTATOR_RE.match(p.stem)}


def review_order(annotator: str, ids: Iterable[str]) -> list[str]:
    """A different, deterministic order per annotator (so they do not all see the same scenarios first)."""
    return sorted(ids, key=lambda i: hashlib.sha1(f"{annotator}:{i}".encode("utf-8")).hexdigest())


def load_pool(seed: Optional[Path], generated: Optional[Path], include_invalid: bool = False) -> list[Scenario]:
    """The scenarios to review: seeds first, then generated, de-duplicated by id."""
    pool: dict[str, Scenario] = {}
    for path in (seed, generated):
        if path is not None:
            for s in read_scenarios_lenient(path)[0]:
                pool.setdefault(s.id, s)
    # scenarios marked invalid are not worth a reviewer's time (review-finalize still lists them, as excluded)
    return [s for s in pool.values() if include_invalid or not s.invalid]


# --------------------------------------------------------------------------- aggregation

@dataclass
class Verdict:
    id: str
    status: str  # "kept" | "dropped" | "pending" | "category_conflict" | "invalid"
    annotators: int
    keeps: int
    drops: int
    original_category: str
    category: str  # the majority category (the original one if nobody gave one)
    category_votes: dict[str, int] = field(default_factory=dict)
    category_tie: bool = False
    conflict: str = ""


def majority_category(votes: Counter, original: str) -> tuple[str, bool]:
    """(category, tie). The original category wins a tie it is part of; otherwise the first tied in CATEGORIES order."""
    if not votes:
        return original, False
    top = max(votes.values())
    tied = [c for c in CATEGORIES if votes.get(c) == top]
    return (original if original in tied else tied[0]), len(tied) > 1


def decide(
    scenarios: Sequence[Scenario],
    reviews: dict[str, dict[str, Review]],
    min_keep: int = 2,
    min_annotators: int = 3,
) -> tuple[list[Verdict], list[Scenario]]:
    """Verdict per scenario and the scenarios of final.jsonl (kept, with the majority category).

    A scenario with fewer than `min_annotators` reviews is pending. It is kept when `min_keep` annotators kept it. If
    the majority category differs from the scenario's own and the scenario is not valid under it (e.g. a control has no
    critical memory), it is a category_conflict: it is listed, not written (a maintainer must fix it)."""
    verdicts, final = [], []
    for s in scenarios:
        if s.invalid:  # known-unusable (kept in the file for the record): never written to final.jsonl
            verdicts.append(Verdict(s.id, "invalid", 0, 0, 0, s.category, s.category, {}, False))
            continue
        rs = [by[s.id] for by in reviews.values() if s.id in by]
        votes = Counter(r.category for r in rs if r.category)
        cat, tie = majority_category(votes, s.category)
        keeps = sum(r.decision == "keep" for r in rs)
        v = Verdict(s.id, "pending", len(rs), keeps, len(rs) - keeps, s.category, cat, dict(votes), tie)
        if len(rs) >= min_annotators:
            v.status = "kept" if keeps >= min_keep else "dropped"
        if v.status == "kept":
            try:
                final.append(Scenario.model_validate({**s.model_dump(mode="json"), "category": cat,
                                                      "reviewed": True, "source": s.source or "generated"}))
            except ValidationError as exc:
                v.status, v.conflict = "category_conflict", describe_error(exc)
        verdicts.append(v)
    return verdicts, final


# --------------------------------------------------------------------------- statistics

def fleiss_kappa(rows: Sequence[Sequence[str]], labels: Sequence[str]) -> Optional[float]:
    """Fleiss' kappa for subjects each rated by the same number n >= 2 of raters (rows[i] = the n labels).
    None when undefined (fewer than 2 raters/subjects, or chance agreement is 1)."""
    N = len(rows)
    if N == 0:
        return None
    n = len(rows[0])
    if n < 2 or any(len(r) != n for r in rows):
        return None
    counts = [[Counter(r)[label] for label in labels] for r in rows]
    p_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in counts]
    p_bar = sum(p_i) / N
    p_j = [sum(row[j] for row in counts) / (N * n) for j in range(len(labels))]
    p_e = sum(p * p for p in p_j)
    return None if abs(1 - p_e) < 1e-12 else (p_bar - p_e) / (1 - p_e)


def _pairwise(reviews: dict[str, dict[str, Review]], getter, labels: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for a, b in itertools.combinations(sorted(reviews), 2):
        pairs = []
        for sid in reviews[a].keys() & reviews[b].keys():
            ga, gb = getter(reviews[a][sid]), getter(reviews[b][sid])
            if ga is not None and gb is not None:
                pairs.append((ga, gb))
        r = agreement(pairs, labels)
        out.append({"a": a, "b": b, "n": r["n"], "accuracy": r["accuracy"], "kappa": r["kappa"]})
    return out


def _fleiss(reviews: dict[str, dict[str, Review]], getter, labels: Sequence[str]) -> dict[str, Any]:
    names = sorted(reviews)
    common = set.intersection(*(set(reviews[n]) for n in names)) if names else set()
    rows = []
    for sid in sorted(common):
        votes = [getter(reviews[n][sid]) for n in names]
        if all(v is not None for v in votes):
            rows.append(votes)
    return {"n": len(rows), "raters": len(names), "kappa": fleiss_kappa(rows, labels) if len(names) >= 2 else None}


def build_report(
    scenarios: Sequence[Scenario],
    reviews: dict[str, dict[str, Review]],
    min_keep: int = 2,
    min_annotators: int = 3,
) -> dict[str, Any]:
    by_id = {s.id: s for s in scenarios}
    per_annotator = {}
    for name, by in sorted(reviews.items()):
        rs = [r for r in by.values() if r.id in by_id]
        cats = [r for r in rs if r.category]
        per_annotator[name] = {
            "reviewed": len(rs),
            "keep": sum(r.decision == "keep" for r in rs),
            "keep_rate": (sum(r.decision == "keep" for r in rs) / len(rs)) if rs else None,
            "no_category": len(rs) - len(cats),
            "category_matches_generator": (sum(r.category == by_id[r.id].category for r in cats) / len(cats)) if cats else None,
            "categories": dict(Counter(r.category for r in cats)),
        }
    decision = lambda r: r.decision  # noqa: E731
    category = lambda r: r.category  # noqa: E731
    verdicts, final = decide(scenarios, reviews, min_keep, min_annotators)
    disagreements = []
    for s in scenarios:
        rs = {n: by[s.id] for n, by in reviews.items() if s.id in by}
        if len(rs) < 2:
            continue
        keep_split = len({r.decision for r in rs.values()}) > 1
        cat_split = len({r.category for r in rs.values() if r.category}) > 1
        if keep_split or cat_split:
            disagreements.append({
                "id": s.id, "generator_category": s.category, "keep_split": keep_split, "category_split": cat_split,
                "votes": {n: {"decision": r.decision, "category": r.category} for n, r in sorted(rs.items())},
            })
    return {
        "scenarios": len(scenarios),
        "annotators": sorted(reviews),
        "per_annotator": per_annotator,
        "pairwise_decision": _pairwise(reviews, decision, DECISIONS),
        "pairwise_category": _pairwise(reviews, category, CATEGORIES),
        "fleiss_decision": _fleiss(reviews, decision, DECISIONS),
        "fleiss_category": _fleiss(reviews, category, CATEGORIES),
        "disagreements": disagreements,
        "outcome": dict(Counter(v.status for v in verdicts)),
        "relabelled": [v.id for v in verdicts if v.status == "kept" and v.category != v.original_category],
        "category_ties": [v.id for v in verdicts if v.category_tie],
        "conflicts": [{"id": v.id, "category": v.category, "why": v.conflict} for v in verdicts if v.status == "category_conflict"],
        "final": len(final),
        "rule": {"min_keep": min_keep, "min_annotators": min_annotators},
    }


def _k(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def format_report(r: dict[str, Any]) -> str:
    lines = [f"Review report: {r['scenarios']} scenarios, {len(r['annotators'])} annotator(s): {', '.join(r['annotators']) or '-'}", ""]
    lines.append("Per annotator")
    lines.append(f"  {'annotator':<14}{'reviewed':>9}{'keep':>6}{'keep rate':>11}{'no category':>13}{'= generator cat.':>18}")
    for n, a in r["per_annotator"].items():
        lines.append(f"  {n:<14}{a['reviewed']:>9}{a['keep']:>6}{_k(a['keep_rate']):>11}{a['no_category']:>13}"
                     f"{_k(a['category_matches_generator']):>18}")
    for title, key in (("keep/drop", "decision"), ("category", "category")):
        lines += ["", f"Agreement on {title}"]
        for p in r[f"pairwise_{key}"]:
            lines.append(f"  Cohen's kappa {p['a']} vs {p['b']}: {_k(p['kappa'])}  (accuracy {_k(p['accuracy'])}, n={p['n']})")
        f = r[f"fleiss_{key}"]
        lines.append(f"  Fleiss' kappa ({f['raters']} annotators, {f['n']} scenarios rated by all): {_k(f['kappa'])}")
    o = r["outcome"]
    lines += ["", f"Outcome (kept by >= {r['rule']['min_keep']}, needs {r['rule']['min_annotators']} reviews): "
                  f"kept {o.get('kept', 0)}, dropped {o.get('dropped', 0)}, pending {o.get('pending', 0)}, "
                  f"category conflicts {o.get('category_conflict', 0)}; final.jsonl would have {r['final']}"]
    if r["relabelled"]:
        lines.append(f"  relabelled by majority: {', '.join(r['relabelled'])}")
    if r["category_ties"]:
        lines.append(f"  category ties (broken towards the generator's category, else the first in order): {', '.join(r['category_ties'])}")
    for c in r["conflicts"]:
        lines.append(f"  CONFLICT {c['id']}: majority category {c['category']} is invalid for this scenario ({c['why']})")
    lines += ["", f"Disagreements ({len(r['disagreements'])})"]
    for d in r["disagreements"]:
        what = " + ".join(x for x, on in (("keep/drop", d["keep_split"]), ("category", d["category_split"])) if on)
        votes = ", ".join(f"{n}: {v['decision']}/{(v['category'] or 'none')}" for n, v in d["votes"].items())
        lines.append(f"  {d['id']} [{what}; generator: {d['generator_category']}]  {votes}")
    if not r["disagreements"]:
        lines.append("  none")
    return "\n".join(lines)
