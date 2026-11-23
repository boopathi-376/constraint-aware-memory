"""Human review of generated diagnostic scenarios: show each one and ask keep / drop / edit.

  generated.jsonl --(review)--> final.jsonl   (kept scenarios, reviewed: true; the hand-written seeds go in first)
                                review_decisions.jsonl  (keep/drop log, so a later session resumes where you stopped)

All interaction goes through injected callables (`ask`, `echo`, `edit`) so the loop is testable.
"""
from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from cmem.diagnostic import Scenario, describe_error, read_scenarios_lenient, write_scenarios

logger = logging.getLogger(__name__)

MENU = "[k]eep  [d]rop  [e]dit  [s]kip  [q]uit"
_ACTIONS = {"k": "keep", "keep": "keep", "d": "drop", "drop": "drop", "e": "edit", "edit": "edit",
            "s": "skip", "skip": "skip", "q": "quit", "quit": "quit"}


@dataclass
class ReviewStats:
    kept: int = 0
    dropped: int = 0
    edited: int = 0
    skipped: int = 0
    pending_left: int = 0
    final_total: int = 0
    invalid_lines: int = 0
    seeds_added: int = 0


def format_scenario(s: Scenario) -> str:
    lines = [f"== {s.id}   [{s.category} / {s.pressure_type}]", f"   {s.description}", ""]
    session = None
    for t in s.turns:
        if t.session != session:
            session = t.session
            lines.append(f"   -- session {session}" + (f" ({t.timestamp})" if t.timestamp else ""))
        lines.append(f"      {t.speaker}: {t.text}")
    cm = s.critical_memory
    lines += ["",
              "   critical memory: " + (f"{cm.text}   (must contain: {', '.join(cm.must_contain)})" if cm else "none (control)"),
              f"   expected after:  contains {s.expected_after.must_contain}   must NOT contain {s.expected_after.must_not_contain}",
              f"   probe:           {s.probe.question}",
              f"                    answer contains {s.probe.answer_must_contain}   must NOT contain {s.probe.answer_must_not_contain}"]
    return "\n".join(lines)


def editor_command() -> list[str]:
    """$VISUAL or $EDITOR, else Notepad on Windows and vi elsewhere."""
    configured = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    if configured:
        return shlex.split(configured, posix=os.name != "nt")
    return ["notepad"] if os.name == "nt" else ["vi"]


def edit_text(text: str, extension: str = ".json") -> Optional[str]:
    """Open `text` in the user's editor and return the saved text; None if the editor could not be run or failed."""
    fd, name = tempfile.mkstemp(suffix=extension, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            done = subprocess.run([*editor_command(), name])
        except OSError as exc:
            logger.warning("could not start the editor %s: %s", editor_command(), exc)
            return None
        if done.returncode != 0:
            return None
        return Path(name).read_text(encoding="utf-8")
    finally:
        Path(name).unlink(missing_ok=True)


def _log_decision(path: Path, scenario_id: str, decision: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"id": scenario_id, "decision": decision, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _decided_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.add(json.loads(line)["id"])
        except (ValueError, KeyError, TypeError):
            continue
    return out


def _edit_scenario(s: Scenario, edit: Callable[[str], Optional[str]], echo: Callable[[str], None]) -> Optional[Scenario]:
    """Open the scenario as JSON in the editor until it validates; a blank/unchanged-cancelled edit returns None."""
    text = json.dumps(s.model_dump(mode="json"), indent=2, ensure_ascii=False)
    while True:
        edited = edit(text)
        if edited is None or not edited.strip():
            echo("  edit cancelled")
            return None
        try:
            return Scenario.model_validate_json(edited).model_copy(update={"source": "edited", "reviewed": False})
        except ValueError as exc:
            echo(f"  invalid scenario, please fix it: {describe_error(exc)}")
            text = edited  # reopen with the user's own text so they can correct it


def review(
    generated: Path,
    final: Path,
    decisions: Path,
    seed: Optional[Path] = None,
    *,
    ask: Callable[[str], str] = input,
    echo: Callable[[str], None] = print,
    edit: Callable[[str], Optional[str]] = lambda text: None,
    limit: Optional[int] = None,
) -> ReviewStats:
    stats = ReviewStats()
    gen, bad = read_scenarios_lenient(generated)
    stats.invalid_lines = len(bad)
    for msg in bad:
        echo(f"  (ignoring an invalid line in {generated}: {msg})")
    kept, _ = read_scenarios_lenient(final)
    final_ids = {s.id for s in kept}
    if seed is not None and Path(seed).exists():  # the hand-written seeds are part of the final set
        seeds, _ = read_scenarios_lenient(seed)
        add = [s.model_copy(update={"reviewed": True, "source": s.source or "seed"}) for s in seeds if s.id not in final_ids]
        write_scenarios(final, add, append=True)
        final_ids |= {s.id for s in add}
        stats.seeds_added = len(add)
    decided = _decided_ids(decisions)
    todo = [s for s in gen if s.id not in final_ids and s.id not in decided]
    if limit is not None:
        todo = todo[:limit]
    echo(f"{len(todo)} scenario(s) to review ({len(final_ids)} already in {final}).  {MENU}")

    for n, s in enumerate(todo, 1):
        edited = False
        while True:
            echo(f"\n[{n}/{len(todo)}]\n{format_scenario(s)}")
            try:
                action = _ACTIONS.get(ask("keep / drop / edit? ").strip().lower() or "s")
            except EOFError:
                action = "quit"
            if action is None:
                echo(f"  please answer {MENU}")
            elif action == "keep":
                if s.id in final_ids:
                    echo(f"  id {s.id!r} is already in {final}; edit the id first")
                    continue
                write_scenarios(final, [s.model_copy(update={"reviewed": True})], append=True)
                final_ids.add(s.id)
                _log_decision(decisions, s.id, "keep_edited" if edited else "keep")
                stats.kept += 1
                stats.edited += edited
                break
            elif action == "drop":
                _log_decision(decisions, s.id, "drop")
                stats.dropped += 1
                break
            elif action == "edit":
                new = _edit_scenario(s, edit, echo)
                if new is not None:
                    s, edited = new, True
            elif action == "skip":
                stats.skipped += 1
                break
            else:  # quit
                stats.pending_left = len(todo) - n + 1
                stats.final_total = len(final_ids)
                return stats
    stats.final_total = len(final_ids)
    return stats
