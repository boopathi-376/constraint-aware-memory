"""Import AI-annotator decisions (outputs/ai_review/out_<name>.json) into the review directory in the normal review format.

Each file is a JSON list of {"id", "category", "decision", "note"}. Every id must be a scenario of the candidate file, exactly once, and the file
must cover all of them; categories are the five scenario categories or "none" (stored as null = "none fits"). The annotator name is the file
name without "out_", e.g. out_ai_sonnet.json -> annotator ai_sonnet. An existing review file of that name is refused (never overwritten).

Run: python scripts/import_ai_reviews.py [--candidates F] [--reviews-dir D] FILE...
These are AI reviews, not human ones: they must be reported as such (docs/FINISH_LOG.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cmem.research.annotation import Review, append_review, check_annotator, read_reviews, review_path
from cmem.research.diagnostic import CATEGORIES, read_scenarios


def load(path: Path, ids: list[str], id_map: dict[str, str] | None = None) -> list[Review]:
    name = path.stem.removeprefix("out_")
    rows = json.loads(path.read_text(encoding="utf-8"))
    seen: set[str] = set()
    reviews: list[Review] = []
    for r in rows:
        i = id_map.get(r["id"], r["id"]) if id_map else r["id"]
        if i not in ids:
            raise SystemExit(f"{path.name}: unknown scenario id {i!r}")
        if i in seen:
            raise SystemExit(f"{path.name}: id {i!r} appears twice")
        seen.add(i)
        cat = r["category"]
        if cat != "none" and cat not in CATEGORIES:
            raise SystemExit(f"{path.name}: {i}: bad category {cat!r}")
        if r["decision"] not in ("keep", "drop"):
            raise SystemExit(f"{path.name}: {i}: bad decision {r['decision']!r}")
        reviews.append(Review(id=i, annotator=check_annotator(name), decision=r["decision"], category=None if cat == "none" else cat))
    required = set(id_map.values()) if id_map else set(ids)  # an id map names exactly the scenarios this batch covers
    missing = [i for i in ids if i in required and i not in seen]
    if missing:
        raise SystemExit(f"{path.name}: {len(missing)} scenarios missing, first {missing[:3]}")
    return reviews


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--candidates", default="data/diagnostic/test_candidates.jsonl")
    ap.add_argument("--reviews-dir", default="data/diagnostic/reviews_test")
    ap.add_argument("--append", action="store_true", help="add reviews of scenarios this annotator has not reviewed yet (default: refuse an existing file)")
    ap.add_argument("--id-map", default="", help="JSON {anonymous id: scenario id} when the annotators saw anonymised ids")
    args = ap.parse_args()
    ids = [s.id for s in read_scenarios(Path(args.candidates))]
    id_map = json.loads(Path(args.id_map).read_text(encoding="utf-8")) if args.id_map else None
    for f in args.files:
        reviews = load(Path(f), ids, id_map)
        target = review_path(Path(args.reviews_dir), reviews[0].annotator)
        done = set(read_reviews(target)) if target.exists() else set()
        if done and not args.append:
            raise SystemExit(f"{target} already exists: not overwritten (use --append to add new scenarios)")
        reviews = [r for r in reviews if r.id not in done]
        for r in reviews:
            append_review(Path(args.reviews_dir), r)
        keep = sum(r.decision == "keep" for r in reviews)
        print(f"{reviews[0].annotator}: {len(reviews)} reviews, keep {keep}, drop {len(reviews) - keep} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
