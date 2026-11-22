"""Typer CLI."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer

from cmem.baseline import BaselineSystem
from cmem.config import Settings, load_settings
from cmem.types import AuditEntry, OperationOutcome, OpType

app = typer.Typer(help="Constraint-aware memory management for LLM agents.", no_args_is_help=True)

DEFAULT_CONFIG = Path("configs/default.yaml")
CHAT_DB = "data/chat.sqlite"
_COLORS = {OpType.ADD: "green", OpType.UPDATE: "yellow", OpType.DELETE: "red", OpType.NOOP: "bright_black"}
HELP = "/ask <question> | /mem | /log | /reset | /quit  (anything else is a user turn)"


@app.callback()
def main() -> None:
    """cmem command line interface."""


def _settings(config: Optional[Path], overrides: Optional[dict] = None) -> Settings:
    path = config or (DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else None)
    return load_settings(path, overrides=overrides)


def _build_baseline(config: Optional[Path], db: str) -> BaselineSystem:  # patched in tests
    settings = _settings(config, overrides={"pipeline": {"answer_mode": "chat"}})  # chat = helpful mode
    return BaselineSystem.from_settings(settings, db_path=db)


def _fmt_score(score: Optional[float]) -> str:
    return f" [sim {score:.2f}]" if score is not None else ""


def _say(text: str, op: Optional[OpType] = None) -> None:
    typer.secho(text, fg=_COLORS[op] if op else None)


def _show_outcome(o: OperationOutcome) -> None:
    op = o.operation
    why = f"  ({op.reason})" if op.reason else ""
    if not o.applied and op.op != OpType.NOOP:
        _say(f"  {op.op.value} failed: {o.detail}", OpType.NOOP)
    elif op.op == OpType.ADD:
        _say(f"  ADD    {o.memory_id}: {op.text}", op.op)
    elif op.op == OpType.UPDATE:
        _say(f"  UPDATE {o.memory_id}{_fmt_score(o.retrieval_score)}: '{o.detail}' -> '{op.text}'", op.op)
    elif op.op == OpType.DELETE:
        _say(f"  DELETE {o.memory_id}{_fmt_score(o.retrieval_score)}: '{o.detail}'", op.op)
    else:
        _say(f"  NOOP{why}", op.op)


def _show_turn(system: BaselineSystem, user: str, line: str) -> None:
    result = system.ingest_turn(user, line)
    if not result.facts:
        _say("  (no facts extracted)", OpType.NOOP)
        return
    for fact in result.facts:
        typer.echo(f"- {fact}")
    for outcome in result.outcomes:  # one manager call per turn: operations are not tied to one fact
        _show_outcome(outcome)


def _show_memories(system: BaselineSystem, user: str) -> None:
    records = system.store.list(user, include_deleted=True)
    if not records:
        _say("(no memories)", OpType.NOOP)
    for r in records:
        flag = "deleted" if r.deleted else "active"
        _say(f"{r.id:<5} v{r.version:<3} {flag:<8} {r.text}", OpType.DELETE if r.deleted else None)


def _show_log(system: BaselineSystem, user: str) -> None:
    entries: list[AuditEntry] = list(reversed(system.store.audit_log(user, limit=10_000)))
    if not entries:
        _say("(no operations yet)", OpType.NOOP)
    for e in entries:
        text = f"  {e.proposed_text}" if e.proposed_text else ""
        _say(
            f"#{e.id:<3} {e.timestamp:%H:%M:%S} {e.op.value:<6} {e.memory_id or '-':<5} "
            f"{e.action_taken or '-'}{_fmt_score(e.retrieval_score)}{text}",
            e.op,
        )


def _handle(system: BaselineSystem, user: str, line: str) -> bool:
    """Process one input line. Returns False to quit."""
    cmd, _, rest = line.partition(" ")
    if line in ("/quit", "/exit"):
        return False
    if cmd == "/ask":
        if not rest.strip():
            _say("usage: /ask <question>", OpType.NOOP)
        else:
            res = system.ask(user, rest.strip())
            typer.echo(f"{res.answer}   [used: {', '.join(res.selected_ids) or 'none'}]")
    elif line == "/mem":
        _show_memories(system, user)
    elif line == "/log":
        _show_log(system, user)
    elif line == "/reset":
        system.store.reset_user(user)
        _say(f"cleared all data for user '{user}'", OpType.NOOP)
    elif line == "/help" or line.startswith("/"):
        _say(HELP, OpType.NOOP)
    else:
        _show_turn(system, user, line)
    return True


@app.command()
def chat(
    user: str = typer.Option(..., "--user", "-u", help="User id whose memory to use."),
    db: str = typer.Option(CHAT_DB, help="SQLite file for the baseline chat store."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """Baseline chat: extractor -> manager -> store. NO gate, NO classifier."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    system = _build_baseline(config, db)
    typer.echo(f"cmem baseline chat (no gate) - user '{user}', db {db}\n{HELP}")
    while True:
        try:
            line = typer.prompt("you", default="", show_default=False, prompt_suffix="> ").strip()
        except (typer.Abort, EOFError):
            break
        if not line:
            continue
        if not _handle(system, user, line):
            break
    system.store.close()


if __name__ == "__main__":
    app()
