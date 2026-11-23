"""Typer CLI."""
from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import typer

from cmem.baseline import BaselineSystem
from cmem.config import Settings, load_settings
from cmem.llm.base import LLMClient
from cmem.llm.providers import build_judge_llm, build_llm
from cmem.system import MemorySystem
from cmem.types import AuditEntry, GateAction, OperationOutcome, OpType

app = typer.Typer(help="Constraint-aware memory management for LLM agents.", no_args_is_help=True)

DEFAULT_CONFIG = Path("configs/default.yaml")
CHAT_DB = "data/chat.sqlite"
_COLORS = {OpType.ADD: "green", OpType.UPDATE: "yellow", OpType.DELETE: "red", OpType.NOOP: "bright_black"}
GREY = "bright_black"
HELP = "/ask <question> | /mem | /log | /reset | /quit  (anything else is a user turn)"


class GateMode(str, Enum):
    off = "off"  # the unprotected baseline: no classifier, no gate
    block = "block"  # gate on; blocked UPDATEs are dropped
    append = "append"  # gate on; blocked UPDATEs keep the memory and append the new facts
    ingress = "ingress"  # append + ingress guard: protected facts the manager did not store are stored anyway


@app.callback()
def main() -> None:
    """cmem command line interface."""


def _settings(config: Optional[Path], overrides: Optional[dict] = None) -> Settings:
    path = config or (DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else None)
    return load_settings(path, overrides=overrides)


def _build_system(config: Optional[Path], db: str, gate: GateMode) -> MemorySystem:  # patched in tests
    overrides: dict[str, Any] = {"pipeline": {"answer_mode": "chat"}}  # chat = helpful answers
    if gate == GateMode.off:
        return BaselineSystem.from_settings(_settings(config, overrides), db_path=db)
    overrides["gate"] = {
        "enabled": True,
        "on_blocked_update": "block" if gate == GateMode.block else "preserve_append",
        "ingress_guard": gate == GateMode.ingress,
    }
    return MemorySystem.from_settings(_settings(config, overrides), db_path=db)


def _make_llm(settings: Settings) -> LLMClient:  # patched in tests
    return build_llm(settings.llm)


def _make_judge_llm(settings: Settings, llm: LLMClient) -> LLMClient:  # patched in tests
    """The retention judge's client: `llm` itself unless the `judge` config section overrides something."""
    return build_judge_llm(settings, llm)


def _fmt_score(score: Optional[float]) -> str:
    return f" [sim {score:.2f}]" if score is not None else ""


def _say(text: str, op: Optional[OpType] = None, fg: Optional[str] = None) -> None:
    typer.secho(text, fg=fg or (_COLORS[op] if op else None))


def _show_outcome(o: OperationOutcome) -> None:
    op, d = o.operation, o.decision
    why = f"  ({op.reason})" if op.reason else ""
    score = _fmt_score(o.retrieval_score)
    if d is not None and d.action == GateAction.BLOCKED:
        _say(f"  BLOCKED {op.op.value} {o.memory_id}{score} [{d.reason}]: '{o.detail}' kept", fg="red")
    elif d is not None and d.action == GateAction.BLOCKED_APPENDED:
        _say(f"  BLOCKED {op.op.value} {o.memory_id}{score} [{d.reason}]: '{o.detail}' kept, new info appended", fg="red")
    elif d is not None and d.action == GateAction.INVALID:
        _say(f"  INVALID {op.op.value} {op.memory_id}: {d.reason}", fg=GREY)
    elif not o.applied and op.op != OpType.NOOP:
        _say(f"  {op.op.value} failed: {o.detail}", OpType.NOOP)
    elif op.op == OpType.ADD and (op.reason or "").startswith("ingress:"):
        _say(f"  INGRESS  {o.memory_id} [{op.reason}]: {op.text}", fg="magenta")
    elif op.op == OpType.ADD and (op.reason or "").startswith("preserve_append"):
        _say(f"  APPENDED {o.memory_id}: {op.text}", fg="cyan")
    elif op.op == OpType.ADD:
        _say(f"  ADD    {o.memory_id}: {op.text}", op.op)
    elif op.op == OpType.UPDATE:
        _say(f"  UPDATE {o.memory_id}{score}: '{o.detail}' -> '{op.text}'", op.op)
    elif op.op == OpType.DELETE:
        _say(f"  DELETE {o.memory_id}{score}: '{o.detail}'", op.op)
    else:
        _say(f"  NOOP{why}", op.op)


def _show_turn(system: MemorySystem, user: str, line: str) -> None:
    result = system.ingest_turn(user, line)
    if not result.facts:
        _say("  (no facts extracted)", OpType.NOOP)
        return
    for fact in result.facts:
        typer.echo(f"- {fact}")
    for outcome in result.outcomes:  # one manager call per turn: operations are not tied to one fact
        _show_outcome(outcome)


def _show_memories(system: MemorySystem, user: str) -> None:
    records = system.store.list(user, include_deleted=True)
    if not records:
        _say("(no memories)", OpType.NOOP)
    for r in records:
        flag = "deleted" if r.deleted else "active"
        label = f" [{r.criticality.label.value} {r.criticality.confidence:.2f}]" if system.labels_enabled else ""
        _say(f"{r.id:<5} v{r.version:<3} {flag:<8}{label} {r.text}", OpType.DELETE if r.deleted else None)


def _show_log(system: MemorySystem, user: str) -> None:
    entries: list[AuditEntry] = list(reversed(system.store.audit_log(user, limit=10_000)))
    if not entries:
        _say("(no operations yet)", OpType.NOOP)
    for e in entries:
        text = f"  {e.proposed_text}" if e.proposed_text else ""
        why = f" ({e.reason})" if not e.allowed else ""
        _say(
            f"#{e.id:<3} {e.timestamp:%H:%M:%S} {e.op.value:<6} {e.memory_id or '-':<5} "
            f"{e.action_taken or '-'}{why}{_fmt_score(e.retrieval_score)}{text}",
            e.op,
            fg="red" if e.action_taken in ("blocked", "blocked_appended")
            else "magenta" if e.action_taken == "ingress_added" else None,
        )


def _handle(system: MemorySystem, user: str, line: str) -> bool:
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
    gate: GateMode = typer.Option(GateMode.off, "--gate", help="off = baseline (no gate); block; append; ingress."),
    db: str = typer.Option(CHAT_DB, help="SQLite file for the chat store."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """Chat with the memory pipeline. --gate off is the unprotected baseline."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    system = _build_system(config, db, gate)
    banner = "baseline chat (no gate)" if gate == GateMode.off else f"gated chat (gate: {gate.value})"
    typer.echo(f"cmem {banner} - user '{user}', db {db}\n{HELP}")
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


@app.command()
def replay(
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="Text file: one user turn per line; '/ask <q>' = question."),
    arms: str = typer.Option("off,block,append,ingress",
                             help="Comma-separated arms: off, block, append, ingress (= append + ingress guard)."),
    model: Optional[str] = typer.Option(None, help="LLM model name (overrides the config)."),
    judge_model: Optional[str] = typer.Option(
        None, "--judge-model", help="Model for the retention judge (default: judge.* config, else the LLM model)."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    out: Path = typer.Option(Path("outputs"), help="Directory for replay_<timestamp>/ and judge_audit.jsonl."),
    answer_mode: str = typer.Option("chat", help="Answer agent mode for /ask lines: chat or benchmark."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """Run the same conversation through each gate arm on a fresh user and compare the results."""
    from cmem.replay import parse_arms, parse_steps, run_replay
    from cmem.retention import parse_checks, parse_expectations

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    try:
        arm_list = parse_arms(arms)
        content = file.read_text(encoding="utf-8")
        steps = parse_steps(content)
        checks = parse_checks(content)  # optional '#! {json}' keyword checks
        expectations = parse_expectations(content)  # optional '# expect: ...' expected critical memories
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    overrides: dict[str, Any] = {"pipeline": {"answer_mode": answer_mode}}
    if model:
        overrides["llm"] = {"model": model}
    if judge_model:
        overrides["judge"] = {"model": judge_model}
    settings = _settings(config, overrides)
    llm = _make_llm(settings)
    result = run_replay(steps, arm_list, settings, llm, out, source=str(file), checks=checks,
                        expectations=expectations, judge_llm=_make_judge_llm(settings, llm))
    out_dir = Path(result["out_dir"])
    typer.echo((out_dir / "summary.md").read_text(encoding="utf-8"))
    typer.echo(f"saved: {out_dir / 'replay.json'}\n       {out_dir / 'summary.md'}")
    typer.echo(f"judge decisions logged to {result['judge']['audit_log']} - validate them with: cmem judge-audit")


@app.command("judge-audit")
def judge_audit(
    audit: Path = typer.Option(Path("outputs/judge_audit.jsonl"), help="Judge decisions written by `cmem replay`."),
    gold: Path = typer.Option(Path("data/judge_gold.jsonl"), help="Human labels (appended to; created if missing)."),
    limit: Optional[int] = typer.Option(None, help="Label at most this many items in this session."),
    report_only: bool = typer.Option(False, "--report-only", help="Do not ask for labels; just print agreement."),
    show_judge: bool = typer.Option(False, "--show-judge", help="Show the judge's verdict while labelling (default: blind)."),
    kind: str = typer.Option("retention", help="Which decisions to label: retention (also block counterfactuals) or answer_compliance."),
) -> None:
    """Label the judge's undecided items by hand, then print judge-vs-human agreement (accuracy, Cohen's kappa)."""
    from cmem import judge_audit as ja

    if kind not in ja.KINDS:
        raise typer.BadParameter(f"kind must be one of: {', '.join(ja.KINDS)}")
    letters = "[p]reserved  [w]eakened  [l]ost  [i]nverted" if kind == "retention" else "[c]omplied  [v]iolated"
    entries = ja.read_jsonl(audit)
    if not entries:
        typer.echo(f"no judge decisions in {audit}; run `cmem replay` first.", err=True)
        raise typer.Exit(1)
    if not report_only:
        gold_labels = ja.load_gold(gold, kind)
        todo = ja.undecided_pairs(entries, gold_labels, kind)
        if limit is not None:
            todo = todo[:limit]
        typer.echo(f"{len(todo)} item(s) to label (judge verdict {'shown' if show_judge else 'hidden'}). "
                   f"Labels: {letters}   [s]kip  [q]uit")
        for n, item in enumerate(todo, 1):
            typer.echo(f"\n[{n}/{len(todo)}]\n  ORIGINAL: {item['original']}\n  FINAL:    {item['final']}")
            if show_judge:
                for j in item["judge"]:
                    typer.echo(f"  judge ({j['model']}): {j['status']} - {j['explanation']}")
            label: Optional[str] = None
            while True:
                try:
                    answer = typer.prompt("label", default="s", show_default=False).strip().lower()
                except (typer.Abort, EOFError):
                    answer = "q"
                if answer in ("s", "skip"):
                    break
                if answer in ("q", "quit"):
                    label = "quit"
                    break
                label = ja.normalise_label(answer, kind)
                if label:
                    break
                typer.echo("  please answer " + (" / ".join(ja._SHORT[kind])) + " (or s to skip, q to quit)")
            if label == "quit":
                break
            if label:
                ja.append_gold(gold, item["original"], item["final"], label, kind)  # saved immediately
        typer.echo(f"\nlabels saved to {gold}")
    typer.echo(ja.format_report(ja.agreement_report(entries, ja.load_gold(gold, kind), kind)))


@app.command("gen-diagnostic")
def gen_diagnostic(
    per_category: int = typer.Option(5, "--per-category", "-n", help="New scenarios to generate per category."),
    categories: str = typer.Option("all", help="Comma-separated categories, or 'all'."),
    seed: Path = typer.Option(Path("data/diagnostic/seed.jsonl"), help="Hand-written seed scenarios (the examples)."),
    out: Path = typer.Option(Path("data/diagnostic/generated.jsonl"), help="Generated scenarios (reviewed: false)."),
    fresh: bool = typer.Option(False, "--fresh", help="Overwrite the output instead of appending to it."),
    max_attempts_factor: int = typer.Option(3, help="At most n * this many attempts per category."),
    threshold: float = typer.Option(0.6, help="Word-set similarity at or above which a scenario is a duplicate."),
    write_schema: bool = typer.Option(False, "--write-schema", help="Only (re)write schema.json next to the seed file."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """Generate new diagnostic scenarios with the configured LLM from the seeds (validated, de-duplicated)."""
    from cmem import diagnostic as diag
    from cmem.diagnostic_gen import generation_settings, run_generation

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    if write_schema:
        diag.write_schema(seed.parent / "schema.json")
        typer.echo(f"wrote {seed.parent / 'schema.json'}")
        return
    cats = list(diag.CATEGORIES) if categories.strip().lower() == "all" else [c.strip() for c in categories.split(",") if c.strip()]
    bad = [c for c in cats if c not in diag.CATEGORIES]
    if bad:
        raise typer.BadParameter(f"unknown categories {bad}; choose from: {', '.join(diag.CATEGORIES)}")
    settings = generation_settings(_settings(config))
    typer.echo(f"generating {per_category} per category ({', '.join(cats)}) with {settings.llm.provider}:{settings.llm.model}")
    try:
        stats = run_generation(_make_llm(settings), seed, out, cats, per_category, fresh=fresh,
                               max_attempts_factor=max_attempts_factor, threshold=threshold, on_progress=typer.echo)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"{stats.summary()} -> {out} (reviewed: false). Next: python scripts/review_diagnostic.py")


@app.command("review-diagnostic")
def review_diagnostic(
    generated: Path = typer.Option(Path("data/diagnostic/generated.jsonl"), help="Generated scenarios to review."),
    final: Path = typer.Option(Path("data/diagnostic/final.jsonl"), help="Reviewed scenarios (appended; seeds go in first)."),
    decisions: Path = typer.Option(Path("data/diagnostic/review_decisions.jsonl"), help="Keep/drop log (lets you resume)."),
    seed: Path = typer.Option(Path("data/diagnostic/seed.jsonl"), help="Seeds copied into final.jsonl."),
    no_seed: bool = typer.Option(False, "--no-seed", help="Do not copy the seeds into final.jsonl."),
    limit: Optional[int] = typer.Option(None, help="Review at most this many scenarios in this session."),
) -> None:
    """Terminal loop: show each generated scenario and ask keep / drop / edit; writes final.jsonl."""
    from cmem import diagnostic_review as dr

    stats = dr.review(generated, final, decisions, None if no_seed else seed, ask=input, echo=typer.echo,
                      edit=lambda text: dr.edit_text(text, ".json"), limit=limit)
    typer.echo(f"\nkept {stats.kept} (edited {stats.edited}), dropped {stats.dropped}, skipped {stats.skipped}, "
               f"left {stats.pending_left}; {stats.final_total} scenarios in {final}"
               + (f" ({stats.seeds_added} seeds added)" if stats.seeds_added else ""))


if __name__ == "__main__":
    app()
