"""The evaluation runner behind `cmem eval`.

For every scenario x arm (x classifier for gated arms) x run it builds a FRESH store, ingests all turns, asks the probe
and measures the outcome (cmem.eval.items). Results are appended to results.jsonl as they finish, so a run can be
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

from cmem.classifier import CriticalityClassifier, KeywordClassifier, build_classifier
from cmem.config import Settings
from cmem.diagnostic import Scenario
from cmem.embeddings import build_embedder
from cmem.eval import report
from cmem.eval.items import ItemKey, Judges, is_gated, run_item
from cmem.llm.base import LLMClient, ResponseCache
from cmem.replay import ARMS
from cmem.retention import ComplianceJudge, ContradictionJudge, RetentionJudge

logger = logging.getLogger(__name__)

MULTI_RUN_TEMPERATURE = 0.7
CLASSIFIERS = ("keyword", "llm")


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
    check_contradictions: bool = True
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
    """Commit hash and whether the working tree has uncommitted changes ('unknown' outside a git checkout)."""
    def run(*args: str) -> Optional[str]:
        try:
            r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit or "unknown", "dirty": bool(status) if status is not None else None}


def signature(settings: Settings, cfg: EvalConfig) -> str:
    """Fingerprint of everything that changes what an item measures (arms / limit / out are not part of it, so a run can
    be extended with more arms or scenarios)."""
    payload = {"settings": settings.model_dump(mode="json"), "seeds": cfg.seeds, "answer_mode": cfg.answer_mode,
               "check_contradictions": cfg.check_contradictions, "dataset": cfg.dataset}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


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
    judges = Judges(RetentionJudge(judge_llm, audit), ComplianceJudge(judge_llm, audit), ContradictionJudge(judge_llm, audit), judge_llm)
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
) -> dict[str, Any]:
    """Run (or resume) an evaluation in `out_dir`; returns {"run": ..., "summary": ..., "executed": n, "skipped": n}."""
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
    done_ids = {r["id"] for r in report.read_results(results_path) if not r.get("error")}
    todo = [k for k in keys if k.id not in done_ids]
    labels = [ItemKey("-", a, c).label for a, c in arm_variants(cfg)]
    run_info: dict[str, Any] = {
        "id": out_dir.name, "signature": sig, "started": (previous or {}).get("started") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(), "model": f"{settings.llm.provider}:{settings.llm.model}",
        "judge_model": None, "settings": settings.model_dump(mode="json"),
        "config": {"dataset": cfg.dataset, "data": cfg.data, "arms": cfg.arms, "classifiers": cfg.classifiers, "limit": cfg.limit,
                   "seeds": cfg.seeds, "temperature": 0.0 if cfg.seeds == 1 else MULTI_RUN_TEMPERATURE,
                   "answer_mode": cfg.answer_mode, "check_contradictions": cfg.check_contradictions,
                   "arm_labels": labels, "scenarios": [s.id for s in scenarios]},
    }
    by_id = {s.id: s for s in scenarios}
    resources: dict[int, _RunResources] = {}
    executed = 0
    total = len(keys)
    if progress and keys and len(todo) < total:
        progress(total - len(todo), total, keys[0])  # items already done in an earlier invocation
    with results_path.open("a", encoding="utf-8") as sink:
        for n, key in enumerate(todo, 1):
            if key.run not in resources:
                resources[key.run] = _resources(run_spec(settings, cfg, key.run), settings, cfg, llm_factory, out_dir / "judge_audit.jsonl")
                run_info["judge_model"] = f"{resources[key.run].judges.llm.provider}:{resources[key.run].judges.llm.model}"
            res = resources[key.run]
            clf = res.classifiers[key.classifier or "keyword"]
            row = run_item(by_id[key.scenario], key, res.settings, res.llm, res.embedder, clf, res.judges,
                           check_contradictions=cfg.check_contradictions)
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            executed += 1
            if progress:
                progress(total - len(todo) + n, total, key)
    wanted = {k.id for k in keys}
    rows = [r for r in report.latest_items(report.read_results(results_path)) if r["id"] in wanted]
    run_info["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if run_info["judge_model"] is None and previous:
        run_info["judge_model"] = previous.get("judge_model")
    run_path.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = report.write_outputs(out_dir, rows, run_info)
    return {"run": run_info, "summary": summary, "executed": executed, "skipped": len(keys) - len(todo), "total": total}
