"""Report turns that share a 5-gram (lowercase words) with a turn of another file.

    python scripts/check_overlap.py A.jsonl B.jsonl [C ...] [--n 5] [--ignore-distractors] [--ignore-slots templates.yaml]

The FIRST file is checked against all the others. Files: cases JSONL (every turn text and probe question), diagnostic scenarios JSONL (turn
texts), or any text/Markdown file (every line; for the labelling guide the ```jsonl blocks are read as cases). --ignore-distractors skips the
turns of the first file that carry no gold claim (ordinary chatter, shared by design). --ignore-slots drops n-grams made only of slot values
(item / relative / doctor names of the templates). Exit code 1 when an overlap is found.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _from_obj(obj: dict, with_claims_only: bool = False) -> list[tuple[str, bool]]:
    """(text, has_claim) of every turn / probe question / critical memory in one JSON object."""
    out: list[tuple[str, bool]] = []
    for t in obj.get("turns", []):
        if isinstance(t, dict) and t.get("text"):
            out.append((t["text"], bool(t.get("gold_claims"))))
    for p in obj.get("probes", []) or []:
        if isinstance(p, dict) and p.get("question"):
            out.append((p["question"], True))
    return out


def texts_of(path: Path) -> list[tuple[str, bool]]:
    raw = path.read_text(encoding="utf-8")
    out: list[tuple[str, bool]] = []
    if path.suffix == ".jsonl":
        for line in raw.splitlines():
            if line.strip() and not line.startswith("#"):
                out.extend(_from_obj(json.loads(line)))
        return out
    for block in re.findall(r"```jsonl\n(.*?)```", raw, flags=re.S):
        for line in block.splitlines():
            if line.strip():
                out.extend(_from_obj(json.loads(line)))
    out.extend((line, True) for line in raw.splitlines() if line.strip() and not line.startswith("{"))
    return out


def slot_words(templates: Path) -> set[str]:
    tpl = yaml.safe_load(templates.read_text(encoding="utf-8"))
    vals = list(tpl["slots"]["relatives"]) + list(tpl["slots"]["doctors"])
    for groups in tpl["slots"]["groups"].values():
        for g in groups:
            vals.append(g["subject"])
            for it in g["items"]:
                vals.extend([it["item"], it.get("unsafe", "")])
    return {w for v in vals for w in words(v)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--ignore-distractors", action="store_true")
    ap.add_argument("--min-free", type=int, default=1, help="with --ignore-slots: an n-gram counts only if it has this many non-slot words (default 3 when slots are given)")
    ap.add_argument("--ignore-slots", type=Path, default=None)
    args = ap.parse_args(argv)
    slots = slot_words(args.ignore_slots) | {"my"} if args.ignore_slots else set()
    if args.ignore_slots and args.min_free == 1:
        args.min_free = 3
    first = [(t, c) for t, c in texts_of(args.files[0]) if c or not args.ignore_distractors]
    found = 0
    for other in args.files[1:]:
        index: dict[tuple[str, ...], str] = {}
        for text, _ in texts_of(other):
            for g in ngrams(text, args.n):
                index.setdefault(g, text)
        reported: set[str] = set()
        for text, _ in first:
            shared = [g for g in ngrams(text, args.n) if g in index and sum(w not in slots for w in g) >= args.min_free]
            if shared and text not in reported:
                reported.add(text)
                found += 1
                print(f"{args.files[0].name} vs {other.name}: {' '.join(shared[0])!r}\n    A: {text}\n    B: {index[shared[0]]}")
    print(f"{found} overlapping turn(s) of {args.files[0].name}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
