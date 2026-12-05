"""The evaluation runner behind `cmem eval`.

For every scenario x arm (x classifier for gated arms) x run it builds a FRESH store, ingests all turns, asks the probe
and measures the outcome (cmem.research.eval.items). Results are appended to results.jsonl as they finish, so a run can be
stopped and resumed: items already in the file (without an error) are skipped. All arms share one LLM response cache per
run, so an arm re-uses the extractor / manager outputs of an arm that saw the same prompts.

Runs: by default ONE deterministic run (temperature 0). With `seeds=K` (K > 1) the pipeline is rerun K times at
temperature 0.7 with a different seed each, to measure run-to-run variance; the judges always stay at temperature 0.
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from cmem.criticality import CriticalityClassifier, KeywordClassifier, build_classifier
from cmem.config import Settings
from cmem.research.consensus import Checkers
from cmem.research.diagnostic import Scenario
from cmem.retrieval.embeddings import build_embedder, describe_embeddings
from cmem.research.eval import estimate, report
from cmem.research.eval.classifier_recall import classifier_precision, classifier_recall
from cmem.research.eval.guard import RunGuard
from cmem.research.eval.items import ItemKey, Judges, annotate_offarm, is_gated, run_item
from cmem.llm.base import LLMClient, ResponseCache
from cmem.llm.providers import build_judge2_llm
from cmem.research.nli import build_nli
from cmem.research.replay import ARMS
from cmem.research.retention import (
    SIMILARITY_THRESHOLD,
    BankRetentionJudge,
    BlockLabelJudge,
    ComplianceJudge,
    ContradictionJudge,
    FactHeldJudge,
    RetentionJudge,
    StateJudge,
)

logger = logging.getLogger(__name__)

MULTI_RUN_TEMPERATURE = 0.7
CLASSIFIERS = ("keyword", "llm", "ensemble")


@dataclass(frozen=True)
class RunSpec:
    index: int
    temperature: float
    seed: Optional[int]  # None: the config's seed


@dataclass
class EvalConfig:
    dataset: str
    data: str
    arms: list[str]
    classifiers: list[str] = field(default_factory=lambda: ["keyword"])
    limit: Optional[int] = None
    seeds: int = 1
    answer_mode: str = "chat"
    check_contradictions: bool = False  # a separate, small run: `cmem eval --contradictions`
    contradiction_similarity: float = SIMILARITY_THRESHOLD  # pairs below this embedding similarity are not compared (unless protected)
    force: bool = False  # allow resuming into a directory that was started with a different configuration

    def validate(self) -> None:
        bad = [a for a in self.arms if a not in ARMS]
        if bad or not self.arms:
            raise ValueError(f"unknown arm(s) {bad or self.arms!r}; choose from: {', '.join(ARMS)}")
        badc = [c for c in self.classifiers if c not in CLASSIFIERS]
        if badc or not self.classifiers:
            raise ValueError(f"unknown classifier(s) {badc or self.classifiers!r}; choose from: {', '.join(CLASSIFIERS)}")
        if self.seeds < 1:
            raise ValueError("--seeds must be at least 1")


LlmFactory = Callable[[RunSpec, Settings], "tuple[LLMClient, LLMClient]"]  # -> (pipeline llm, judge llm)


def arm_variants(cfg: EvalConfig) -> list[tuple[str, Optional[str]]]:
    """(arm, classifier) pairs: a gated arm once per classifier, the others once (the classifier cannot change them)."""
    out: list[tuple[str, Optional[str]]] = []
    for arm in dict.fromkeys(cfg.arms):
        out += [(arm, c) for c in dict.fromkeys(cfg.classifiers)] if is_gated(arm) else [(arm, None)]
    return out


def plan(scenarios: Sequence[Scenario], cfg: EvalConfig) -> list[ItemKey]:
    """Every item of the run, in execution order: run, scenario, arm (so arms of one scenario share the cache)."""
    return [ItemKey(s.id, arm, clf, run) for run in range(cfg.seeds) for s in scenarios for arm, clf in arm_variants(cfg)]


def run_spec(settings: Settings, cfg: EvalConfig, index: int) -> RunSpec:
    if cfg.seeds == 1:
        return RunSpec(0, 0.0, None)  # the default: one deterministic run
    return RunSpec(index, MULTI_RUN_TEMPERATURE, settings.llm.seed + index)


def settings_for_run(settings: Settings, cfg: EvalConfig, spec: RunSpec) -> Settings:
    llm = settings.llm.model_copy(update={"temperature": spec.temperature, **({"seed": spec.seed} if spec.seed is not None else {})})
    pipeline = settings.pipeline.model_copy(update={"answer_mode": cfg.answer_mode})
    return settings.model_copy(update={"llm": llm, "pipeline": pipeline})


def git_info(cwd: Optional[Path] = None) -> dict[str, Any]:
    """Commit hash and whether TRACKED files have uncommitted changes ('unknown' / None outside a git checkout). Untracked
    files do not count: they cannot change what a committed version of the code does."""
    def run(*args: str) -> Optional[str]:
        try:
            r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit or "unknown", "dirty": bool(status) if status is not None else None}


def signature(settings: Settings, cfg: EvalConfig) -> str:
    """Fingerprint of everything that changes what an item measures (arms / limit / out are not part of it, so a run can
    be extended with more arms or scenarios)."""
    payload = {"settings": settings.model_dump(mode="json"), "seeds": cfg.seeds, "answer_mode": cfg.answer_mode,
               "check_contradictions": cfg.check_contradictions, "dataset": cfg.dataset,
               "contradiction_similarity": cfg.contradiction_similarity}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_checkers(settings: Settings) -> Checkers:
    """The extra signals of the state comparisons, from `judge.second_pass`, `judge2` and `judge.nli` (see cmem.research.consensus)."""
    second = build_judge2_llm(settings) if settings.judge.second_pass else None
    return Checkers(second_pass=settings.judge.second_pass, second_llm=second, nli=build_nli(settings.judge))


@dataclass
class _RunResources:
    llm: LLMClient
    settings: Settings
    embedder: Any
    judges: Judges
    classifiers: dict[str, CriticalityClassifier]


def _resources(spec: RunSpec, base: Settings, cfg: EvalConfig, factory: LlmFactory, audit: Path) -> _RunResources:
    settings = settings_for_run(base, cfg, spec)
    llm, judge_llm = factory(spec, settings)
    if llm.cache is None:  # the arms of a run must share responses even when caching is off in the config
        llm.cache = ResponseCache(":memory:")
    if judge_llm.cache is None:
        judge_llm.cache = llm.cache
    checkers = build_checkers(settings)
    judges = Judges(RetentionJudge(judge_llm, audit, checkers), ComplianceJudge(judge_llm, audit), ContradictionJudge(judge_llm, audit),
                    StateJudge(judge_llm, audit, checkers), FactHeldJudge(judge_llm, audit),
                    BankRetentionJudge(judge_llm, audit, checkers), judge_llm, BlockLabelJudge(judge_llm, audit))
    clfs: dict[str, CriticalityClassifier] = {"keyword": KeywordClassifier()}
    for name in cfg.classifiers:
        if name not in clfs:
            clfs[name] = build_classifier(settings.classifier.model_copy(update={"type": name}), llm)
    return _RunResources(llm, settings, build_embedder(settings.embeddings), judges, clfs)


def run_eval(
    cfg: EvalConfig,
    settings: Settings,
    scenarios: Sequence[Scenario],
    out_dir: Path,
    llm_factory: LlmFactory,
    progress: Optional[Callable[[int, int, ItemKey], None]] = None,
    preflight: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Run (or resume) an evaluation in `out_dir`; returns {"run": ..., "summary": ..., "executed": n, "skipped": n}.

    `preflight` is called once with the cost / runtime estimate (see cmem.research.eval.estimate) before the first item runs, when
    there is something to run. After the items, every block of a gated arm is compared with the off arm of the same
    scenario and run (`annotate_offarm`)."""
    cfg.validate()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path, run_path = out_dir / "results.jsonl", out_dir / "run.json"
    sig = signature(settings, cfg)
    previous = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else None
    if previous and previous.get("signature") != sig and not cfg.force:
        raise ValueError(f"{out_dir} was started with a different configuration (model/settings/seeds/answer mode); "
                         "use a new --out directory or pass --force to mix them")
    keys = plan(scenarios, cfg)
    sink = report.ResultsFile(results_path)  # compacts a file that has the same key twice; never writes one twice
    done_ids = {r["id"] for r in report.read_results(results_path) if not r.get("error")}
    todo = [k for k in keys if k.id not in done_ids]
    labels = [ItemKey("-", a, c).label for a, c in arm_variants(cfg)]
    run_info: dict[str, Any] = {
        "id": out_dir.name, "signature": sig, "started": (previous or {}).get("started") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(), "model": f"{settings.llm.provider}:{settings.llm.model}",
        "embeddings": describe_embeddings(settings.embeddings), "min_similarity": settings.store.min_similarity,
        "classifier_type": settings.classifier.type,
        "judge_model": None, "settings": settings.model_dump(mode="json"),
        "config": {"dataset": cfg.dataset, "data": cfg.data, "arms": cfg.arms, "classifiers": cfg.classifiers, "limit": cfg.limit,
                   "seeds": cfg.seeds, "temperature": 0.0 if cfg.seeds == 1 else MULTI_RUN_TEMPERATURE,
                   "answer_mode": cfg.answer_mode, "check_contradictions": cfg.check_contradictions,
                   "arm_labels": labels, "scenarios": [s.id for s in scenarios]},
    }
    by_id = {s.id: s for s in scenarios}
    resources: dict[int, _RunResources] = {}
    audit = out_dir / "judge_audit.jsonl"

    def resources_for(run: int) -> _RunResources:
        if run not in resources:
            resources[run] = _resources(run_spec(settings, cfg, run), settings, cfg, llm_factory, audit)
            run_info["judge_model"] = f"{resources[run].judges.llm.provider}:{resources[run].judges.llm.model}"
        return resources[run]

    executed = 0
    total = len(keys)
    wanted = {k.id for k in keys}
    earlier = [r for r in report.latest_items(report.read_results(results_path)) if r["id"] in wanted]
    est = estimate.estimate_diagnostic(scenarios, todo, second_pass=settings.judge.second_pass)
    if todo:
        observed = estimate.seconds_per_call_from_rows(earlier)
        if observed is not None:
            estimate.add_runtime(est, observed, "observed on the items already finished in this directory")
        else:
            probe_llm = resources_for(todo[0].run).llm
            measured = estimate.measure_latency(probe_llm)
            floor = 60.0 / probe_llm.requests_per_minute if probe_llm.requests_per_minute else 0.0  # the throttle spaces real calls
            if measured is not None and floor > measured:
                measured = floor
            estimate.add_runtime(est, measured, "measured now with one real call" + (f", at least {floor:.0f} s apart (requests_per_minute)" if floor else ""))
        run_info["estimate"] = est
        if preflight:
            preflight(est)
    if progress and keys and len(todo) < total:
        progress(total - len(todo), total, keys[0])  # items already done in an earlier invocation
    guard = RunGuard([])  # F13: stop on a fatal LLM error / 5 failed items in a row
    for n, key in enumerate(todo, 1):
        res = resources_for(key.run)
        guard.watch(res.llm)
        guard.watch(res.judges.llm)
        clf = res.classifiers[key.classifier or "keyword"]
        row = run_item(by_id[key.scenario], key, res.settings, res.llm, res.embedder, clf, res.judges,
                       check_contradictions=cfg.check_contradictions, contradiction_similarity=cfg.contradiction_similarity)
        sink.put(row)
        executed += 1
        guard.after_item(row)
        if progress:
            progress(total - len(todo) + n, total, key)
    rows = [r for r in report.latest_items(report.read_results(results_path)) if r["id"] in wanted]
    pending = [r for r in rows if r.get("blocks") and not r.get("offarm_checked") and r["key"]["arm"] != "off"]
    if pending:  # compare the blocks with the off arm of the same scenario / run; a row that changed replaces its line
        changed = annotate_offarm(rows, resources_for(pending[0]["key"]["run"]).judges.retention, {"eval": "offarm"})
        for r in changed:  # replaces the line of the same key instead of adding a second one
            sink.put(r)
    if previous and "classifier_recall" in previous and not executed:  # a resume with nothing to do keeps the earlier numbers (no LLM call)
        run_info["classifier_recall"] = previous["classifier_recall"]
        run_info["classifier_precision"] = previous.get("classifier_precision") or {}
    elif keys:  # recall of each classifier voter on the critical memories (cached LLM calls: one per scenario at most)
        try:
            run_info["classifier_recall"] = classifier_recall(scenarios, resources_for(keys[0].run).llm)
            run_info["classifier_precision"] = classifier_precision(rows, resources_for(keys[0].run).llm)
        except Exception as exc:  # noqa: BLE001 - an information section must never fail a finished run
            logger.warning("classifier recall not computed: %s", exc)
    run_info["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if run_info["judge_model"] is None and previous:
        run_info["judge_model"] = previous.get("judge_model")
    run_path.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = report.write_outputs(out_dir, rows, run_info)
    return {"run": run_info, "summary": summary, "executed": executed, "skipped": len(keys) - len(todo), "total": total,
            "estimate": est, "judge_savings": summary.get("judge_savings")}
