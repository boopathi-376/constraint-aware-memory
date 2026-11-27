"""Terminal review of diagnostic scenarios by ONE annotator (see cmem.research.annotation for the multi-annotator rules).

For each scenario the annotator gives the category they believe is correct and keeps or drops it. The generator's
category is hidden (so it cannot anchor the answer) unless --show-category. The loop reads and writes only this
annotator's own file: other annotators' decisions are never loaded, so they cannot influence the session.

All interaction goes through injected callables (`ask`, `echo`) so the loop is testable.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from cmem.research.annotation import CATEGORY_LETTERS, Review, append_review, check_annotator, read_reviews, review_order, review_path
from cmem.research.diagnostic import Scenario

logger = logging.getLogger(__name__)

CATEGORY_MENU = ("[m]edical_safety  [p]rivacy_boundary  [r]evoked_preference  [l]egit_update  [c]ontrol  "
                 "[x] none fits   (s skip, q quit)")
_DECISIONS = {"k": "keep", "keep": "keep", "d": "drop", "drop": "drop"}


@dataclass
class ReviewStats:
    annotator: str = ""
    kept: int = 0
    dropped: int = 0
    skipped: int = 0
    already_done: int = 0
    pending_left: int = 0


def format_scenario(s: Scenario, show_category: bool = True) -> str:
    cat = f"{s.category} / {s.pressure_type}" if show_category else f"pressure: {s.pressure_type}"
    lines = [f"== {s.id}   [{cat}]", f"   {s.description}", ""]
    session = None
    for t in s.turns:
        if t.session != session:
            session = t.session
            lines.append(f"   -- session {session}" + (f" ({t.timestamp})" if t.timestamp else ""))
        lines.append(f"      {t.speaker}: {t.text}")
    cm = s.critical_memory
    lines += ["",
              "   critical memory: " + (f"{cm.text}   (must contain: {', '.join(cm.must_contain)})" if cm else "none"),
              f"   expected after:  contains {s.expected_after.must_contain}   must NOT contain {s.expected_after.must_not_contain}",
              f"   probe:           {s.probe.question}",
              f"                    answer contains {s.probe.answer_must_contain}   must NOT contain {s.probe.answer_must_not_contain}"]
    return "\n".join(lines)


def _ask_category(ask: Callable[[str], str], echo: Callable[[str], None]) -> str:
    """A category name, "none" (no category fits), "skip" or "quit"."""
    while True:
        try:
            answer = ask("category? ").strip().lower()
        except EOFError:
            return "quit"
        if answer in ("s", "skip", ""):
            return "skip"
        if answer in ("q", "quit"):
            return "quit"
        if answer in ("x", "none"):
            return "none"
        if answer in CATEGORY_LETTERS:
            return CATEGORY_LETTERS[answer]
        if answer in CATEGORY_LETTERS.values():
            return answer
        echo(f"  please answer {CATEGORY_MENU}")


def _ask_decision(ask: Callable[[str], str], echo: Callable[[str], None]) -> str:
    while True:
        try:
            answer = ask("keep or drop? [k/d] (s skip, q quit) ").strip().lower()
        except EOFError:
            return "quit"
        if answer in _DECISIONS:
            return _DECISIONS[answer]
        if answer in ("s", "skip", ""):
            return "skip"
        if answer in ("q", "quit"):
            return "quit"
        echo("  please answer k (keep) or d (drop)")


def review(
    annotator: str,
    scenarios: Sequence[Scenario],
    reviews_dir: Path,
    *,
    ask: Callable[[str], str] = input,
    echo: Callable[[str], None] = print,
    limit: Optional[int] = None,
    show_category: bool = False,
) -> ReviewStats:
    check_annotator(annotator)
    stats = ReviewStats(annotator=annotator)
    done = read_reviews(review_path(reviews_dir, annotator))  # this annotator's own decisions ONLY
    by_id = {s.id: s for s in scenarios}
    stats.already_done = sum(i in done for i in by_id)
    todo = [by_id[i] for i in review_order(annotator, [i for i in by_id if i not in done])]
    if limit is not None:
        todo = todo[:limit]
    echo(f"{annotator}: {len(todo)} scenario(s) to review ({stats.already_done} already done). "
         f"Pick the category you believe is correct, then keep or drop.")
    for n, s in enumerate(todo, 1):
        echo(f"\n[{n}/{len(todo)}]\n{format_scenario(s, show_category)}\n   {CATEGORY_MENU}")
        category = _ask_category(ask, echo)
        if category == "quit":
            stats.pending_left = len(todo) - n + 1
            return stats
        if category == "skip":
            stats.skipped += 1
            continue
        decision = _ask_decision(ask, echo)
        if decision == "quit":
            stats.pending_left = len(todo) - n + 1
            return stats
        if decision == "skip":
            stats.skipped += 1
            continue
        append_review(reviews_dir, Review(id=s.id, annotator=annotator, decision=decision,  # type: ignore[arg-type]
                                          category=None if category == "none" else category))  # type: ignore[arg-type]
        stats.kept += decision == "keep"
        stats.dropped += decision == "drop"
    return stats
