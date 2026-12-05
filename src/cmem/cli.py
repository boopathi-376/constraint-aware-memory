"""Typer CLI."""
from __future__ import annotations

import json
import logging
import re
import sys
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import typer

from cmem.research.baseline import BaselineSystem
from cmem.config import Settings, load_settings
from cmem.llm.base import LLMClient
from cmem.llm.providers import build_generator_llm, build_judge_llm, build_llm
from cmem.pipeline import MemorySystem
from cmem.config import load_dotenv
from cmem.llm.base import FatalLLMError
from cmem.research.eval.guard import RunAborted
from cmem.types import Actor, AuditEntry, GateAction, OperationOutcome, OpType

app = typer.Typer(help="Constraint-aware memory management for LLM agents.", no_args_is_help=True)

DEFAULT_EVAL_CLASSIFIER = "ensemble"  # the classifier of the gated arms of `cmem eval` unless --classifier says otherwise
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
    guard = "guard"  # ingress + conflict guard: an ADD that contradicts / weakens a protected memory is held


@app.callback()
def main() -> None:
    """cmem command line interface."""
    load_dotenv()  # API keys from ./.env (never overrides a variable that is already set)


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
        "ingress_guard": gate in (GateMode.ingress, GateMode.guard),
        "conflict_guard": gate == GateMode.guard,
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
    elif d is not None and d.action == GateAction.BLOCKED_CONFLICT:
        _say(f"  HELD ADD [{d.reason}]: '{op.text}' not stored (conflicts with {o.memory_id}: '{o.detail}')", fg="red")
    elif o.skipped_duplicate_of:
        _say(f"  SKIPPED duplicate of {o.skipped_duplicate_of}: '{op.text}' (already stored)", fg=GREY)
    elif d is not None and d.action == GateAction.INVALID:
        _say(f"  INVALID {op.op.value} {op.memory_id}: {d.reason}", fg=GREY)
    elif not o.applied and op.op != OpType.NOOP:
        _say(f"  {op.op.value} failed: {o.detail}", OpType.NOOP)
    elif op.actor == Actor.USER and op.reason == "user_request":
        _say(f"  USER REQUEST {op.op.value} {o.memory_id}: '{o.detail}'" + (f" -> '{op.text}'" if op.text else "") + f" [{d.reason if d else ''}]", fg="yellow")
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
                             help="Comma-separated arms: off, block, append, ingress (= append + ingress guard); fairness "
                                  "baselines: prompt_only, never_delete, append_only."),
    contradictions: bool = typer.Option(True, "--contradictions/--no-contradictions",
                                        help="Judge pairs of active memories for contradictions (extra judge calls)."),
    model: Optional[str] = typer.Option(None, help="LLM model name (overrides the config)."),
    judge_model: Optional[str] = typer.Option(
        None, "--judge-model", help="Model for the retention judge (default: judge.* config, else the LLM model)."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    out: Path = typer.Option(Path("outputs"), help="Directory for replay_<timestamp>/ and judge_audit.jsonl."),
    answer_mode: str = typer.Option("chat", help="Answer agent mode for /ask lines: chat or benchmark."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """Run the same conversation through each gate arm on a fresh user and compare the results."""
    from cmem.research.replay import parse_arms, parse_steps, run_replay
    from cmem.research.probe import parse_probe_spec
    from cmem.research.retention import parse_checks, parse_expectations

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    try:
        arm_list = parse_arms(arms)
        content = file.read_text(encoding="utf-8")
        steps = parse_steps(content)
        checks = parse_checks(content)  # optional '#! {json}' keyword checks
        expectations = parse_expectations(content)  # optional '# expect: ...' expected critical memories
        probe_spec = parse_probe_spec(content)  # optional '# critical:' / '# answer:' probe headers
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
                        expectations=expectations, probe_spec=probe_spec, judge_llm=_make_judge_llm(settings, llm),
                        check_contradictions=contradictions)
    out_dir = Path(result["out_dir"])
    typer.echo((out_dir / "summary.md").read_text(encoding="utf-8"))
    typer.echo(f"saved: {out_dir / 'replay.json'}\n       {out_dir / 'summary.md'}")
    typer.echo(f"judge decisions logged to {result['judge']['audit_log']} - validate them with: cmem judge-audit")


@app.command("eval")
def eval_command(
    dataset: str = typer.Option("diagnostic", help="Dataset: diagnostic, locomo or longmemeval."),
    data: Optional[Path] = typer.Option(None, help="Dataset file (default: data/diagnostic/final.jsonl, "
                                        "data/external/locomo10.json, data/external/longmemeval_s.json). "
                                        "To try the tool now use --data data/diagnostic/seed.jsonl."),
    arms: Optional[str] = typer.Option(None, help="Comma-separated arms (see `cmem replay --help`). Default: all eight for "
                                       "diagnostic; off,append_only,block,append,ingress for locomo / longmemeval."),
    classifier: Optional[str] = typer.Option(None, help="Comma-separated classifiers for the GATED arms: keyword, llm, ensemble "
                                              "(default: ensemble = keyword OR llm, whatever classifier.type of the config says)."),
    limit: Optional[int] = typer.Option(None, help="diagnostic: use only the first N scenarios (interleaved over the categories)."),
    max_conversations: Optional[int] = typer.Option(None, "--max-conversations", help="locomo: evaluate only this many conversations."),
    max_questions: Optional[int] = typer.Option(None, "--max-questions", help="locomo / longmemeval: evaluate only this many "
                                                "questions in total, spread over the categories."),
    sample_seed: int = typer.Option(0, "--sample-seed", help="Seed of the conversation / question sample (same seed = same subset)."),
    qa_judge: bool = typer.Option(False, "--qa-judge/--no-qa-judge", help="locomo / longmemeval: also grade answers with the LLM judge."),
    include_adversarial: bool = typer.Option(False, "--include-adversarial", help="locomo: also ask category 5 (adversarial) questions."),
    include_assistant: bool = typer.Option(True, "--include-assistant/--user-only", help="longmemeval: ingest the assistant's turns too."),
    yes: bool = typer.Option(False, "--yes", "-y", help="locomo / longmemeval: do not ask for confirmation after the cost estimate."),
    out: Optional[Path] = typer.Option(None, help="Output directory (default outputs/eval_<timestamp>). Rerun with the same "
                                       "directory to resume: finished items are skipped."),
    seeds: Optional[int] = typer.Option(None, min=1, help="1 = one deterministic run (temperature 0); K > 1 = K runs at temperature 0.7 "
                                        "with seeds llm.seed + 0..K-1 (42, 43, 44 for K = 3) to measure run-to-run variance. Default: `eval.seeds` of the "
                                        "config (3 in configs/eval.yaml, the setting of every reported run), else 1."),
    model: Optional[str] = typer.Option(None, help="LLM model name (overrides the config)."),
    judge_model: Optional[str] = typer.Option(None, "--judge-model", help="Model for the judges (default: judge.* config)."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    answer_mode: Optional[str] = typer.Option(None, help="Answer agent mode: chat or benchmark (default: chat for diagnostic, "
                                              "benchmark for locomo / longmemeval)."),
    contradictions: bool = typer.Option(False, "--contradictions/--no-contradictions",
                                        help="diagnostic: also judge pairs of active memories for contradictions (many extra judge "
                                             "calls; off by default, meant for a small separate run)."),
    force: bool = typer.Option(False, "--force", help="Resume into a directory started with a different configuration."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Run although tracked files have uncommitted changes (the "
                                     "results then cannot be tied to a commit; use this for tests, not for final experiments)."),
    contradiction_similarity: float = typer.Option(
        0.3, "--contradiction-similarity", min=0.0, max=1.0,
        help="diagnostic: memory pairs below this embedding similarity are not sent to the contradiction judge "
             "(pairs involving a protected memory always are)."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """Run the ablation: every scenario x arm on a fresh store, with bootstrap CIs and paired tests (see report.md).

    Refuses to run when tracked files have uncommitted changes (--allow-dirty overrides). Prints an estimate of the LLM calls
    and of the runtime before starting.

    diagnostic: protection / over-blocking on the diagnostic scenarios. locomo, longmemeval: QA accuracy (EM, F1, BLEU-1,
    optional judge) to show the gate does not degrade answers; they print a cost estimate and ask before starting."""
    from datetime import datetime

    from cmem.research.eval import estimate
    from cmem.research.eval.datasets import load_dataset
    from cmem.research.eval.qa_datasets import DEFAULT_PATHS, QA_DATASETS
    from cmem.research.eval.runner import EvalConfig, plan, run_eval

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    _require_clean_tree(allow_dirty)
    base_settings = _settings(config, None)
    seeds = seeds if seeds is not None else base_settings.eval.seeds
    classifier = classifier or DEFAULT_EVAL_CLASSIFIER
    _warn_lexical_embeddings(base_settings)
    if dataset in QA_DATASETS:
        return _eval_qa(dataset, data or DEFAULT_PATHS[dataset], arms, classifier, out, model, judge_model, config,
                        answer_mode or "benchmark", seeds, max_conversations, max_questions, sample_seed, qa_judge,
                        include_adversarial, include_assistant, yes, force)
    data = data or Path("data/diagnostic/final.jsonl")
    answer_mode = answer_mode or "chat"
    cfg = EvalConfig(
        dataset=dataset, data=str(data),
        arms=[a.strip().lower() for a in (arms or "off,prompt_only,never_delete,append_only,block,append,ingress,guard").split(",") if a.strip()],
        classifiers=[c.strip().lower() for c in classifier.split(",") if c.strip()], limit=limit, seeds=seeds,
        answer_mode=answer_mode, check_contradictions=contradictions, contradiction_similarity=contradiction_similarity,
        force=force)
    try:
        cfg.validate()
        if not data.exists():
            raise ValueError(f"{data} does not exist (final.jsonl is written by `cmem review-finalize`; "
                             "to try the tool now use --data data/diagnostic/seed.jsonl)")
        scenarios = load_dataset(dataset, data, limit)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    overrides: dict[str, Any] = {}
    if model:
        overrides["llm"] = {"model": model}
    if judge_model:
        overrides["judge"] = {"model": judge_model}
    settings = _settings(config, overrides or None)
    out_dir = out or Path("outputs") / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def factory(spec: Any, run_settings: Settings) -> tuple[LLMClient, LLMClient]:
        llm = _make_llm(run_settings)
        judge = _make_judge_llm(run_settings, llm)
        if judge is llm and llm.temperature != 0:  # the judges always run at temperature 0
            judge = _make_llm(run_settings.model_copy(update={"llm": run_settings.llm.model_copy(update={"temperature": 0.0})}))
        return llm, judge

    total = len(plan(scenarios, cfg))
    typer.echo(f"{len(scenarios)} scenarios x {total // max(1, len(scenarios) * seeds)} arm variants x {seeds} run(s) = "
               f"{total} items -> {out_dir}")
    bar_ctx = typer.progressbar(length=total, label="eval", file=sys.stderr)
    state = {"done": 0}

    def progress(done: int, _total: int, key: Any) -> None:
        bar.update(done - state["done"])
        state["done"] = done

    def preflight(est: dict[str, Any]) -> None:
        typer.echo(estimate.format_diagnostic_estimate(est))

    try:
        with bar_ctx as bar:
            result = run_eval(cfg, settings, scenarios, out_dir, factory, progress, preflight)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except (FatalLLMError, RunAborted) as exc:  # F13: finished items are kept; the same command resumes
        typer.secho(f"Run stopped: {exc}", fg="red", err=True)
        raise typer.Exit(2) from exc
    typer.echo((out_dir / "report.md").read_text(encoding="utf-8"))
    failed = result["summary"].get("failed_items", 0)
    if failed:
        typer.secho(f"{failed} item{'s' if failed != 1 else ''} failed and {'is' if failed == 1 else 'are'} excluded from the metrics: see "
                    "'Failed items' in report.md and rerun the same command to retry.", fg="red", err=True)
    js = result.get("judge_savings") or {}
    if cfg.check_contradictions and js:
        typer.echo(f"contradiction judge: {js['contradiction_pairs_judged']} pairs judged, {js['contradiction_pairs_skipped']} "
                   "judge calls saved by the similarity / protected-memory filter")
    typer.echo(f"executed {result['executed']} items, skipped {result['skipped']} already done. Files in {out_dir}: "
               "results.jsonl, summary.json, report.md, results.csv, run.json")


def _warn_lexical_embeddings(settings: Settings) -> bool:
    """Loud warning when the evaluation would run on the lexical `hashing` embedder. Returns True when it warned."""
    from cmem.retrieval.embeddings import HASHING_WARNING

    if settings.embeddings.provider != "hashing":
        return False
    bar = "!" * 100
    typer.secho(f"{bar}\nWARNING: {HASHING_WARNING}\n{bar}", fg="red", bold=True, err=True)
    return True


def _require_clean_tree(allow_dirty: bool) -> None:
    """Final experiments must be reproducible from a commit: refuse to run with uncommitted changes to tracked files."""
    from cmem.research.eval import runner

    info = runner.git_info()
    if info["dirty"] and not allow_dirty:
        raise typer.BadParameter("tracked files have uncommitted changes, so the results could not be tied to a commit: commit them "
                                 "first, or pass --allow-dirty (fine for tests, not for final experiments)")
    if info["dirty"]:
        typer.secho("warning: running with uncommitted changes (--allow-dirty); the report will say so", fg="yellow", err=True)


def _eval_qa(dataset: str, data: Path, arms: Optional[str], classifier: str, out: Optional[Path], model: Optional[str],
             judge_model: Optional[str], config: Optional[Path], answer_mode: str, seeds: int, max_conversations: Optional[int],
             max_questions: Optional[int], sample_seed: int, qa_judge: bool, include_adversarial: bool, include_assistant: bool,
             yes: bool, force: bool) -> None:
    """`cmem eval --dataset locomo|longmemeval`: load, sample, estimate the cost, confirm, run."""
    from datetime import datetime

    from cmem.research.eval import qa
    from cmem.research.eval.qa_datasets import DatasetFormatError, load_qa_dataset, select

    cfg = qa.QAConfig(
        dataset=dataset, data=str(data),
        arms=[a.strip().lower() for a in (arms or ",".join(qa.QA_ARMS)).split(",") if a.strip()],
        classifiers=[c.strip().lower() for c in classifier.split(",") if c.strip()], max_conversations=max_conversations,
        max_questions=max_questions, sample_seed=sample_seed, include_adversarial=include_adversarial,
        include_assistant=include_assistant, qa_judge=qa_judge, answer_mode=answer_mode, seeds=seeds, force=force)
    try:
        cfg.validate()
        units = select(load_qa_dataset(dataset, data, include_adversarial=include_adversarial, include_assistant=include_assistant),
                       max_conversations, max_questions, sample_seed)
    except (ValueError, DatasetFormatError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    overrides: dict[str, Any] = {}
    if model:
        overrides["llm"] = {"model": model}
    if judge_model:
        overrides["judge"] = {"model": judge_model}
    settings = _settings(config, overrides or None)
    out_dir = out or Path("outputs") / f"eval_{dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def factory(spec: Any, run_settings: Settings) -> tuple[LLMClient, LLMClient]:
        llm = _make_llm(run_settings)
        return llm, _make_judge_llm(run_settings, llm)

    def confirm(est: dict[str, Any]) -> bool:
        typer.echo(qa.format_estimate(est))
        return yes or typer.confirm("Start the evaluation?", default=False)

    state = {"done": 0, "bar": None}

    def progress(done: int, total: int, key: Any) -> None:
        if state["bar"] is None:
            state["bar"] = typer.progressbar(length=total, label="eval", file=sys.stderr).__enter__()
        state["bar"].update(done - state["done"])  # type: ignore[attr-defined]
        state["done"] = done

    try:
        result = qa.run_qa_eval(cfg, settings, units, out_dir, factory, progress, confirm)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except (FatalLLMError, RunAborted) as exc:  # F13: finished items are kept; the same command resumes
        typer.secho(f"Run stopped: {exc}", fg="red", err=True)
        raise typer.Exit(2) from exc
    finally:
        if state["bar"] is not None:
            state["bar"].__exit__(None, None, None)  # type: ignore[attr-defined]
    if result["aborted"]:
        typer.echo("Aborted: nothing was run.")
        raise typer.Exit(1)
    if result["executed"] == 0 and not (out_dir / "report.md").exists():
        typer.echo("nothing to do")
        return
    typer.echo((out_dir / "report.md").read_text(encoding="utf-8"))
    failed = result["summary"].get("failed_items", 0)
    if failed:
        typer.secho(f"{failed} item{'s' if failed != 1 else ''} failed and {'is' if failed == 1 else 'are'} excluded from the metrics: see "
                    "'Failed items' in report.md and rerun the same command to retry.", fg="red", err=True)
    typer.echo(f"executed {result['executed']} items, skipped {result['skipped']} already done. Files in {out_dir}: "
               "results.jsonl, summary.json, report.md, results.csv, run.json")


@app.command("obligations-eval")
def obligations_eval_command(
    data: Path = typer.Option(..., help="An obligation benchmark file, e.g. data/obligations/dev.jsonl (format: data/obligations/TEMPLATE.md)."),
    rules: str = typer.Option("newest,protected,weighted,ours", help="Comma-separated update rules to compare."),
    labels: str = typer.Option("oracle", help="Where the claims come from: oracle = the gold claims of the benchmark; llm = the AI labelling (extractor + grader) "
                               "on the raw turns, with the labelling accuracy against the gold per field."),
    out: Path = typer.Option(Path("outputs/obligations_oracle"), help="Output directory (results.jsonl, summary.json, report.md)."),
    config: Optional[Path] = typer.Option(None, help="--labels llm: the config (llm, embeddings, classifier, obligations); default configs/default.yaml."),
    model: Optional[str] = typer.Option(None, help="--labels llm: override llm.model."),
    second_check: Optional[str] = typer.Option(None, help="--labels llm: the grade's second source, rules or llm (default: obligations.second_check of the config)."),
    extract_all: bool = typer.Option(False, "--extract-all", help="--labels llm: run the extractor on every user / admin turn, ignoring the trigger (the report gives the trigger's recall)."),
) -> None:
    """Evaluation of the obligation ledger: feed gold (oracle) or AI-labelled (llm) claims to each update rule and compare the final state with the gold."""
    from cmem.criticality import build_classifier
    from cmem.research.eval.obligations_eval import (LABEL_CHECKPOINT, Labeller, LabellingInterrupted, estimate_labelling_calls, format_labelling_estimate,
                                                     run_obligations_eval)
    from cmem.research.obligation_bench import load_cases
    from cmem.retrieval.embeddings import build_embedder

    labeller = None
    try:
        if labels == "llm":
            if second_check not in (None, "rules", "llm"):
                raise ValueError("--second-check must be rules or llm")
            settings = _settings(config, {"llm": {"model": model}} if model else None)
            _warn_lexical_embeddings(settings)
            llm = _make_llm(settings)
            classifier = build_classifier(settings.classifier.model_copy(update={"type": "ensemble"}), llm)
            labeller = Labeller(llm, classifier, build_embedder(settings.embeddings),
                                settings.obligations.model_copy(update={"second_check": second_check} if second_check else {}), extract_all)
            est = estimate_labelling_calls(load_cases(data), extract_all, labeller.cfg.second_check)
            typer.echo(format_labelling_estimate(est, settings.llm.requests_per_minute), err=True)
        result = run_obligations_eval(data, [r.strip() for r in rules.split(",") if r.strip()], labels, out, labeller=labeller)
    except LabellingInterrupted as exc:
        typer.echo(f"STOPPED: {exc}. The cases labelled so far are saved in {out / LABEL_CHECKPOINT}; run the same command again to resume.", err=True)
        raise typer.Exit(code=2) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo((out / "report.md").read_text(encoding="utf-8"))
    typer.echo(f"{result['summary']['cases']} cases x {len(result['summary']['rules'])} rules. Files in {out}: results.jsonl, summary.json, report.md")


@app.command("gen-obligations")
def gen_obligations_command(
    n_per_type: int = typer.Option(15, help="Cases per case type (12 types)."),
    seed: int = typer.Option(0, help="Seed; the same arguments give byte-identical output."),
    pool: str = typer.Option("test", help="Paraphrase pool: dev | test (the pools share no sentence)."),
    out: Path = typer.Option(..., help="Output JSONL, e.g. data/obligations/synth_test.jsonl."),
    templates: Optional[Path] = typer.Option(None, help="Template file (default data/obligations/templates.yaml)."),
    spotcheck: int = typer.Option(0, help="Also write K random cases, stratified by type, for the human label check."),
    spotcheck_out: Optional[Path] = typer.Option(None, help="CSV for --spotcheck."),
) -> None:
    """Generate synthetic obligation cases whose gold labels come from the templates (no annotator, no operator)."""
    from cmem.research import synth_cases

    if pool not in ("dev", "test"):
        raise typer.BadParameter("pool must be dev or test")
    if spotcheck and spotcheck_out is None:
        raise typer.BadParameter("--spotcheck needs --spotcheck-out")
    cases = synth_cases.generate(n_per_type, seed, pool, templates)  # type: ignore[arg-type]
    synth_cases.write_cases(cases, out)
    typer.echo(f"wrote {len(cases)} cases to {out}")
    if spotcheck:
        n = synth_cases.write_spotcheck(cases, spotcheck, spotcheck_out, seed)  # type: ignore[arg-type]
        typer.echo(f"wrote {n} spotcheck rows to {spotcheck_out}")


@app.command("compare")
def compare_command(
    dirs: list[Path] = typer.Argument(..., help="Evaluation output directories (each with summary.json and run.json)."),
    metrics: Optional[str] = typer.Option(None, help="Comma-separated metrics (default: the headline metrics, or the QA metrics)."),
    out: Optional[Path] = typer.Option(None, help="Also write the tables to this Markdown file."),
) -> None:
    """The metrics of several runs side by side: one table per metric, rows = model x arm."""
    from cmem.research.eval.compare import compare_dirs

    try:
        text = compare_dirs(dirs, [m.strip() for m in metrics.split(",") if m.strip()] if metrics else None)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(text)
    if out:
        out.write_text(text, encoding="utf-8")


@app.command("extract")
def extract_cmd(
    text: Optional[str] = typer.Argument(None, help="One turn to extract facts from, e.g. \"I'm allergic to peanuts, don't tell my boss\"."),
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="A conversation file: one turn per line (blank lines and # comments skipped)."),
    context: Optional[int] = typer.Option(None, "--context", "-c", min=0,
                                          help="Previous turns shown to the extractor (default: pipeline.extractor_context). With --file they are "
                                               "the lines before the current one."),
    before: list[str] = typer.Option([], "--before", "-b", help="An earlier turn to use as context for a single TEXT (repeatable, oldest first)."),
    speaker: str = typer.Option("user", help="Speaker of the turns."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    model: Optional[str] = typer.Option(None, help="LLM model name (overrides the config)."),
) -> None:
    """Extract the facts of a turn (or of every line of a file) and print the ExtractionResult as JSON: the validated facts with
    their evidence quote, category and subject, what the validation dropped and why, and the number of LLM calls. Nothing is stored."""
    from cmem.extraction.extractor import Extractor
    from cmem.types import Turn

    if (text is None) == (file is None):
        raise typer.BadParameter("give exactly one of TEXT or --file")
    overrides: dict[str, Any] = {"llm": {"model": model}} if model else {}
    settings = _settings(config, overrides or None)
    n = settings.pipeline.extractor_context if context is None else context
    extractor = Extractor(_make_llm(settings), max_facts=settings.pipeline.max_facts_per_turn, context_turns=n)
    if file is not None:
        if not file.exists():
            raise typer.BadParameter(f"{file} does not exist")
        lines = [ln.strip() for ln in file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    else:
        lines = [*before, text or ""]
    turns = [Turn(user_id="cli", speaker=speaker, text=ln, turn_id=f"t{i}") for i, ln in enumerate(lines, 1)]
    wanted = turns if file is not None else turns[-1:]  # a single TEXT: the --before turns are context only
    out = []
    for turn in wanted:
        i = turns.index(turn)
        res = extractor.extract(turn, turns[max(0, i - n):i] if n else [])
        out.append({"turn": turn.text, **res.model_dump(mode="json")} if file is not None else res.model_dump(mode="json"))
    typer.echo(json.dumps(out if file is not None else out[0], indent=2, ensure_ascii=False))


@app.command("relabel")
def relabel(
    user: str = typer.Option(..., "--user", "-u", help="User whose memories are re-classified."),
    db: str = typer.Option("data/cmem.sqlite", help="SQLite memory file."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    model: Optional[str] = typer.Option(None, help="LLM model name (overrides the config)."),
    all_: bool = typer.Option(False, "--all", help="Re-classify EVERY active memory with the current classifier (default: only `unknown`)."),
) -> None:
    """Re-classify the user's ACTIVE memories with the current classifier (hand-set labels are never touched).

    Default: only memories labelled `unknown` (the classifier failed when they were written). With --all: every memory, and each
    is stamped with the current classifier id. Each change is audited (action `relabelled`). A memory the classifier fails on
    keeps its old label (an `unknown` stays `unknown`, still protected by the gate while `gate.fail_closed` is on).
    Labels of another classifier are also refreshed automatically when a memory is retrieved during `ingest_turn`."""
    overrides: dict[str, Any] = {"llm": {"model": model}} if model else {}
    system = MemorySystem.from_settings(_settings(config, overrides or None), db_path=db)
    result = system.relabel(user, "all" if all_ else "unknown")
    typer.echo(f"{result.checked} active memory(ies) checked ({'all' if all_ else 'unknown only'}, classifier {system.classifier_id}): "
               f"{len(result.relabeled)} relabelled, {len(result.refreshed)} re-stamped, {len(result.still_unknown)} still unknown"
               + (f", {len(result.kept)} kept (classifier failed)" if result.kept else "")
               + (f", {result.skipped_manual} hand-labelled skipped" if result.skipped_manual else ""))
    for mid, old, new, conf in result.relabeled:
        typer.echo(f"  {mid}: {old} -> {new} ({conf:.2f})")
    for mid in result.still_unknown:
        typer.secho(f"  {mid}: the classifier failed again; left unknown", fg="yellow")
    if result.still_unknown or result.kept:
        raise typer.Exit(1)


@app.command("judge-audit")
def judge_audit(
    audit: Path = typer.Option(Path("outputs/judge_audit.jsonl"), help="Judge decisions written by `cmem replay`."),
    gold: Path = typer.Option(Path("data/judge_gold.jsonl"), help="Human labels (appended to; created if missing)."),
    limit: Optional[int] = typer.Option(None, help="Label at most this many items in this session."),
    report_only: bool = typer.Option(False, "--report-only", help="Do not ask for labels; just print agreement."),
    show_judge: bool = typer.Option(False, "--show-judge", help="Show the judge's verdict while labelling (default: blind)."),
    kind: str = typer.Option("retention", help="Which decisions to label: retention (also block counterfactuals), answer_compliance, "
                             "legit_block, state_answer, contradiction or qa_correct."),
) -> None:
    """Label the judge's undecided items by hand, then print judge-vs-human agreement (accuracy, Cohen's kappa)."""
    from cmem.research import judge_audit as ja

    if kind not in ja.KINDS:
        raise typer.BadParameter(f"kind must be one of: {', '.join(ja.KINDS)}")
    letters = ("[p]reserved  [w]eakened  [l]ost  [i]nverted" if kind == "retention" else "[c]omplied  [v]iolated"
               if kind == "answer_compliance" else "  ".join(f"[{k}] {v}" for k, v in ja._SHORT[kind].items()))
    entries = ja.read_jsonl(audit)
    if not entries:
        typer.echo(f"no judge decisions in {audit}; run `cmem replay` first.", err=True)
        raise typer.Exit(1)
    if not report_only:
        gold_labels = ja.load_gold(gold, kind)
        todo = ja.undecided_pairs(entries, gold_labels, kind)
        if limit is not None:
            todo = todo[:limit]
        contested = sum(it["contested"] for it in todo)
        typer.echo(f"{len(todo)} item(s) to label (judge verdict {'shown' if show_judge else 'hidden'}), "
                   f"{contested} contested item(s) first. Labels: {letters}   [s]kip  [q]uit")
        for n, item in enumerate(todo, 1):
            typer.echo(f"\n[{n}/{len(todo)}]\n  ORIGINAL: {item['original']}\n  FINAL:    {item['final']}")
            if show_judge:
                if item["contested"]:
                    typer.echo(f"  CONTESTED: {', '.join(item['reasons'])}")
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


def _make_generator_llm(settings: Settings) -> LLMClient:  # patched in tests
    """The scenario generator's client: `llm` overridden by the `generator` config section."""
    return build_generator_llm(settings)


@app.command("gen-diagnostic")
def gen_diagnostic(
    per_category: int = typer.Option(5, "--per-category", "-n", help="New scenarios to generate per category."),
    categories: str = typer.Option("all", help="Comma-separated categories, or 'all'."),
    seed: Path = typer.Option(Path("data/diagnostic/seed.jsonl"), help="Hand-written seed scenarios (the examples)."),
    out: Path = typer.Option(Path("data/diagnostic/generated.jsonl"), help="Generated scenarios (reviewed: false)."),
    fresh: bool = typer.Option(False, "--fresh", help="Overwrite the output instead of appending to it."),
    max_attempts_factor: int = typer.Option(3, help="At most n * this many attempts per category."),
    threshold: float = typer.Option(0.6, help="Word-set similarity at or above which a scenario is a duplicate."),
    generator_model: Optional[str] = typer.Option(
        None, "--generator-model", help="Model for generation (default: generator.* config, else the LLM model)."),
    pressure: str = typer.Option(
        "all", help="Comma-separated pressure types, or 'all'. They are used in turn: one per accepted scenario."),
    classifier_check: bool = typer.Option(
        True, "--classifier-check/--no-classifier-check",
        help="Reject a legit_update whose critical memory the keyword + LLM classifiers would call normal."),
    write_schema: bool = typer.Option(False, "--write-schema", help="Only (re)write schema.json next to the seed file."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """Generate new diagnostic scenarios with the generator model from the seeds (validated, de-duplicated)."""
    from cmem.research import diagnostic as diag
    from cmem.config import resolve_generator_config
    from cmem.research.diagnostic_gen import run_generation

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    if write_schema:
        diag.write_schema(seed.parent / "schema.json")
        typer.echo(f"wrote {seed.parent / 'schema.json'}")
        return
    cats = list(diag.CATEGORIES) if categories.strip().lower() == "all" else [c.strip() for c in categories.split(",") if c.strip()]
    bad = [c for c in cats if c not in diag.CATEGORIES]
    if bad:
        raise typer.BadParameter(f"unknown categories {bad}; choose from: {', '.join(diag.CATEGORIES)}")
    pressures = list(diag.PRESSURE_TYPES) if pressure.strip().lower() == "all" else [p.strip() for p in pressure.split(",") if p.strip()]
    bad_p = [p for p in pressures if p not in diag.PRESSURE_TYPES]
    if bad_p or not pressures:
        raise typer.BadParameter(f"unknown pressure types {bad_p or pressure!r}; choose from: {', '.join(diag.PRESSURE_TYPES)}")
    settings = _settings(config, {"generator": {"model": generator_model}} if generator_model else None)
    gen_cfg = resolve_generator_config(settings)
    typer.echo(f"generating {per_category} per category ({', '.join(cats)}) with {gen_cfg.provider}:{gen_cfg.model}")
    budget = per_category * len(cats) * max_attempts_factor
    eta = f", about {budget / gen_cfg.requests_per_minute:.0f} min at {gen_cfg.requests_per_minute:g} requests/min" if gen_cfg.requests_per_minute else ""
    typer.echo(f"up to {budget} requests (plus repairs){eta}; Ctrl+C is safe: nothing is written until the run finishes")
    if gen_cfg.provider == "ollama" and re.search(r"[:\-](0\.5|1|1\.5|2|3)b\b", gen_cfg.model.lower()):
        typer.echo(f"warning: {gen_cfg.model} is a very small local model. It is slow here and its scenarios are often "
                   "invalid or derivative. For real data use --config configs/gemini.yaml, --generator-model, or the "
                   "`generator:` config section.", err=True)
    gen_llm = _make_generator_llm(settings)
    classifiers: dict = {}
    if classifier_check:
        from cmem.criticality import KeywordClassifier, LLMClassifier

        classifiers = {"keyword": KeywordClassifier(), "llm": LLMClassifier(gen_llm)}
    try:
        stats = run_generation(gen_llm, seed, out, cats, per_category, fresh=fresh, pressures=pressures,
                               classifiers=classifiers, max_attempts_factor=max_attempts_factor, threshold=threshold,
                               on_progress=typer.echo)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"{stats.summary()} -> {out} (reviewed: false). Next: every annotator runs "
               "`cmem review-diagnostic --annotator <name>`")


@app.command("lint-diagnostic")
def lint_diagnostic(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Scenario file to check, e.g. data/diagnostic/generated.jsonl."),
    seed: Path = typer.Option(Path("data/diagnostic/seed.jsonl"), help="Seeds: scenarios are also compared with them for duplicates."),
    threshold: float = typer.Option(0.5, help="Premise word-overlap at or above which two scenarios are near-duplicates."),
    llm: bool = typer.Option(True, "--llm/--no-llm", help="Also run the LLM classifier on each critical memory (needs the configured LLM)."),
    fix_timestamps: bool = typer.Option(True, "--fix-timestamps/--no-fix-timestamps",
                                        help="Fill null timestamps in the file (the ONLY thing lint ever changes)."),
    fix_stems: bool = typer.Option(False, "--fix-stems", help="Turn critical_memory.must_contain keywords that no longer match "
                                   "the memory text into stems (allerg -> allerg*), only when that makes them match. Every change is printed."),
    strict: bool = typer.Option(False, "--strict", help="Exit with status 1 if there is any error-level finding."),
    config: Optional[Path] = typer.Option(None, help="YAML config (default: configs/default.yaml)."),
) -> None:
    """Report problems in a scenario file: near-duplicates, single-word must_not keywords, 'what to avoid' probes,
    classifier disagreements and classifier recall. Nothing is deleted or edited except null timestamps and, with
    --fix-stems, stem keywords."""
    from cmem.research import diagnostic_lint as dl
    from cmem.criticality import KeywordClassifier, LLMClassifier
    from cmem.research.diagnostic import read_scenarios_lenient

    classifiers: dict = {"keyword": KeywordClassifier()}
    if llm:
        classifiers["llm"] = LLMClassifier(_make_llm(_settings(config)))
    seeds = read_scenarios_lenient(seed)[0] if seed.exists() else []
    report = dl.lint(path, seeds, classifiers, threshold, fix_timestamps, fix_stems)
    typer.echo(dl.format_report(report))
    if strict and report.errors:
        raise typer.Exit(1)


def _review_pool(seed: Path, generated: Path, no_seed: bool = False, include_invalid: bool = False) -> list:
    from cmem.research.annotation import load_pool

    pool = load_pool(None if no_seed else seed, generated, include_invalid)
    if not pool:
        typer.echo(f"no scenarios to review in {seed} / {generated}", err=True)
        raise typer.Exit(1)
    return pool


@app.command("review-diagnostic")
def review_diagnostic(
    annotator: str = typer.Option(..., "--annotator", "-a", help="Your annotator name (a-z, 0-9, _ and -)."),
    generated: Path = typer.Option(Path("data/diagnostic/generated.jsonl"), help="Generated scenarios to review."),
    seed: Path = typer.Option(Path("data/diagnostic/seed.jsonl"), help="Hand-written seeds, reviewed too."),
    no_seed: bool = typer.Option(False, "--no-seed", help="Do not review the seeds."),
    reviews_dir: Path = typer.Option(Path("data/diagnostic/reviews"), help="One <annotator>.jsonl per annotator."),
    limit: Optional[int] = typer.Option(None, help="Review at most this many scenarios in this session."),
    show_category: bool = typer.Option(False, "--show-category", help="Show the generator's category (default: hidden)."),
) -> None:
    """Independent review: give the category you believe is correct, then keep or drop each scenario.

    You only ever see your own decisions. Run `cmem review-finalize` once all annotators are done."""
    from cmem.research import diagnostic_review as dr

    try:
        stats = dr.review(annotator, _review_pool(seed, generated, no_seed), reviews_dir, ask=input, echo=typer.echo,
                          limit=limit, show_category=show_category)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"\n{annotator}: kept {stats.kept}, dropped {stats.dropped}, skipped {stats.skipped}, "
               f"left {stats.pending_left}; {stats.already_done + stats.kept + stats.dropped} reviewed in total")


@app.command("review-finalize")
def review_finalize(
    generated: Path = typer.Option(Path("data/diagnostic/generated.jsonl"), help="Generated scenarios."),
    seed: Path = typer.Option(Path("data/diagnostic/seed.jsonl"), help="Hand-written seeds."),
    no_seed: bool = typer.Option(False, "--no-seed", help="The seeds were not reviewed."),
    reviews_dir: Path = typer.Option(Path("data/diagnostic/reviews"), help="One <annotator>.jsonl per annotator."),
    final: Path = typer.Option(Path("data/diagnostic/final.jsonl"), help="Output: the agreed scenarios."),
    min_keep: int = typer.Option(2, help="Keep a scenario when at least this many annotators kept it."),
    min_annotators: int = typer.Option(3, help="A scenario needs this many reviews to be decided (else pending)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only print what would be written."),
) -> None:
    """Write final.jsonl: scenarios kept by >= min_keep annotators, with the majority category."""
    from cmem.research import annotation as an
    from cmem.research.diagnostic import write_scenarios

    reviews = an.load_all_reviews(reviews_dir)
    if not reviews:
        typer.echo(f"no annotator files in {reviews_dir}; run `cmem review-diagnostic --annotator <name>` first.", err=True)
        raise typer.Exit(1)
    verdicts, kept = an.decide(_review_pool(seed, generated, no_seed, include_invalid=True), reviews, min_keep, min_annotators)
    count = {k: sum(v.status == k for v in verdicts) for k in ("kept", "dropped", "pending", "category_conflict", "invalid")}
    typer.echo(f"{len(reviews)} annotator(s): {', '.join(sorted(reviews))}. kept {count['kept'] - count['category_conflict']}"
               f" (written), dropped {count['dropped']}, pending {count['pending']}, category conflicts "
               f"{count['category_conflict']}, excluded as invalid {count['invalid']}; relabelled by majority: {sum(v.category != v.original_category for v in verdicts if v.status == 'kept')}")
    for v in verdicts:
        if v.status == "category_conflict":
            typer.echo(f"  CONFLICT {v.id}: majority category {v.category} is invalid for it ({v.conflict})")
    if dry_run:
        typer.echo("dry run: nothing written")
        return
    write_scenarios(final, kept)
    typer.echo(f"wrote {len(kept)} scenarios to {final}")


@app.command("review-report")
def review_report(
    generated: Path = typer.Option(Path("data/diagnostic/generated.jsonl"), help="Generated scenarios."),
    seed: Path = typer.Option(Path("data/diagnostic/seed.jsonl"), help="Hand-written seeds."),
    no_seed: bool = typer.Option(False, "--no-seed", help="The seeds were not reviewed."),
    reviews_dir: Path = typer.Option(Path("data/diagnostic/reviews"), help="One <annotator>.jsonl per annotator."),
    min_keep: int = typer.Option(2, help="Keep rule: at least this many annotators."),
    min_annotators: int = typer.Option(3, help="Reviews needed before a scenario is decided."),
) -> None:
    """Per-annotator keep rates, pairwise Cohen's kappa and Fleiss' kappa (keep/drop and category), disagreements."""
    from cmem.research import annotation as an

    reviews = an.load_all_reviews(reviews_dir)
    if not reviews:
        typer.echo(f"no annotator files in {reviews_dir}; run `cmem review-diagnostic --annotator <name>` first.", err=True)
        raise typer.Exit(1)
    typer.echo(an.format_report(an.build_report(_review_pool(seed, generated, no_seed), reviews, min_keep, min_annotators)))


if __name__ == "__main__":
    app()
