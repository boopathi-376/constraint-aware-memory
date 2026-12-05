"""QA evaluation on LoCoMo and LongMemEval (`cmem eval --dataset locomo|longmemeval`).

An item = one unit (a LoCoMo conversation, or one LongMemEval question with its chat history) x arm (x classifier for
gated arms). It builds a FRESH store, ingests every turn through the arm's pipeline, then asks the unit's questions and
scores the answers (EM / token F1 / BLEU-1, optional LLM-judge accuracy). The point of this evaluation is the cost side
of the claim: the gate must not materially degrade QA, so the headline comparison is each arm against `off`.

Statistics: questions of one LoCoMo conversation are correlated, so intervals come from a CLUSTER bootstrap that
resamples whole conversations (for LongMemEval every question is its own cluster). Paired differences are taken per
question on the questions both arms answered; binary outcomes also get an exact McNemar test (which treats questions as
independent, so it is a little optimistic for LoCoMo).

Results are appended to results.jsonl per finished item and finished items are skipped on a rerun.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from cmem.config import Settings
from cmem.retrieval.embeddings import build_embedder, describe_embeddings
from cmem.research.eval import estimate as est_mod
from cmem.research.eval import report, stats
from cmem.research.eval.guard import RunGuard
from cmem.research.eval.items import ItemKey, is_gated
from cmem.research.eval.qa_datasets import QAUnit
from cmem.research.eval.qa_metrics import QAJudge, score
from cmem.research.eval.runner import CLASSIFIERS, LlmFactory, RunSpec, _resources, git_info
from cmem.safety.gate import CriticalityGate
from cmem.research.replay import ARMS, _arm_settings, build_system
from cmem.storage import MemoryStore
from cmem.pipeline import MemorySystem
from cmem.types import GateAction, Turn

logger = logging.getLogger(__name__)

QA_ARMS = ("off", "append_only", "block", "append", "ingress")  # the default arms
QA_OPTIONAL_ARMS = ("mem0_crud", "mem0_additive", "mem0_prompt_only", "mem0_never_delete", "mem0_append_only", "mem0_ledger", "mem0_newest", "mem0_protected", "mem0_weighted", "mem0_gate", "mem0_guard", "mem0_guard_ctx", "mem0_additive_ctx", "mem0_temporal", "mem0_ingress_only", "mem0_guard_conflict", "mem0_full")  # Mem0 baselines (cmem.baselines): valid, but not in the default list
QA_METRICS = {"em": ("EM", True), "f1": ("token F1", False), "bleu1": ("BLEU-1", False), "judge_acc": ("judge accuracy", True)}
ITEM_METRICS = {"memories": "active memories", "blocked": "blocked operations", "appended": "appended memories",
                "ingress_added": "ingress-added memories", "append_skipped": "duplicate appends skipped",
                "llm_calls": "pipeline LLM calls"}
REFERENCES = ("off", "append_only")


@dataclass
class QAConfig:
    dataset: str
    data: str
    arms: list[str] = field(default_factory=lambda: list(QA_ARMS))
    classifiers: list[str] = field(default_factory=lambda: ["keyword"])
    max_conversations: Optional[int] = None
    max_questions: Optional[int] = None
    sample_seed: int = 0
    include_adversarial: bool = False  # LoCoMo category 5
    include_assistant: bool = True  # LongMemEval: ingest the assistant's turns too
    qa_judge: bool = False
    answer_mode: str = "benchmark"  # short answers, "I don't know" without evidence
    seeds: int = 1
    force: bool = False

    def validate(self) -> None:
        bad = [a for a in self.arms if a not in QA_ARMS + QA_OPTIONAL_ARMS]
        if bad or not self.arms:
            raise ValueError(f"unknown/unsupported arm(s) {bad or self.arms!r} for QA evaluation; choose from: {', '.join(QA_ARMS + QA_OPTIONAL_ARMS)}")
        badc = [c for c in self.classifiers if c not in CLASSIFIERS]
        if badc or not self.classifiers:
            raise ValueError(f"unknown classifier(s) {badc or self.classifiers!r}; choose from: {', '.join(CLASSIFIERS)}")
        if self.seeds != 1:
            raise ValueError("--seeds is not supported for the QA benchmarks yet (one deterministic run)")


def variants(cfg: QAConfig) -> list[tuple[str, Optional[str]]]:
    out: list[tuple[str, Optional[str]]] = []
    for arm in dict.fromkeys(cfg.arms):
        out += [(arm, c) for c in dict.fromkeys(cfg.classifiers)] if is_gated(arm) else [(arm, None)]
    return out


def plan(units: Sequence[QAUnit], cfg: QAConfig) -> list[ItemKey]:
    """Every item, unit by unit (so the arms of one unit share the LLM cache)."""
    return [ItemKey(u.id, arm, clf, 0) for u in units for arm, clf in variants(cfg)]


def signature(settings: Settings, cfg: QAConfig) -> str:
    import hashlib

    payload = {"settings": settings.model_dump(mode="json"), "dataset": cfg.dataset, "answer_mode": cfg.answer_mode,
               "qa_judge": cfg.qa_judge, "include_adversarial": cfg.include_adversarial, "include_assistant": cfg.include_assistant}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- cost estimate

CALLS_PER_TURN = 2  # extractor + manager (the manager is skipped when a turn has no facts: an upper bound)
CLASSIFIER_CALLS_PER_TURN = 3  # LLM classifier: the extracted facts + the memories written (rough)


def estimate_calls(units: Sequence[QAUnit], todo: Sequence[ItemKey], cfg: QAConfig) -> dict[str, Any]:
    """Rough LLM-call count of the items still to run. `upper`: every arm pays for its own pipeline. `lower`: the arms of a
    unit share the response cache perfectly (their prompts stay identical until their memories differ), so only the most
    expensive variant of each unit is paid for ingestion; answering (and judging) is always paid per item."""
    by_unit = {u.id: u for u in units}
    ingest_upper = answer_upper = 0
    ingest_lower = 0
    for uid in dict.fromkeys(k.scenario for k in todo):
        u = by_unit[uid]
        keys = [k for k in todo if k.scenario == uid]
        costs = [len(u.turns) * (CALLS_PER_TURN + (CLASSIFIER_CALLS_PER_TURN if k.classifier == "llm" else 0)) for k in keys]
        ingest_upper += sum(costs)
        ingest_lower += max(costs)
        answer_upper += len(keys) * len(u.questions) * (2 if cfg.qa_judge else 1)
    return {"units": len(by_unit), "items": len(todo), "turns": sum(len(by_unit[k].turns) for k in dict.fromkeys(x.scenario for x in todo)),
            "questions": sum(len(by_unit[k].questions) for k in dict.fromkeys(x.scenario for x in todo)),
            "lower": ingest_lower + answer_upper, "upper": ingest_upper + answer_upper, "ingest_upper": ingest_upper,
            "answer_calls": answer_upper}


def format_estimate(est: dict[str, Any]) -> str:
    return (f"{est['items']} items over {est['units']} unit(s): {est['turns']} turns to ingest, {est['questions']} questions.\n"
            f"Estimated LLM calls: about {est['lower']:,} if the arms share the response cache, up to {est['upper']:,} "
            f"if they do not ({est['ingest_upper']:,} for ingestion, {est['answer_calls']:,} for answering"
            "/judging). Calls already in the cache are free."
            + ("\n" + est_mod.runtime_line(est) if "seconds_per_call" in est else ""))


# --------------------------------------------------------------------------- one item

def run_qa_item(unit: QAUnit, key: ItemKey, settings: Settings, llm: Any, embedder: Any, classifier: Any,
                judge: Optional[QAJudge]) -> dict[str, Any]:
    """Ingest the unit through the arm's pipeline on a fresh store, then answer and score its questions. Never raises for an
    LLM problem; a failing item is returned with status "error" and the exception message in `error` so a run can continue and
    be resumed. It is counted in summary.json / report.md as a failed item and excluded (visibly) from the metrics."""
    started = time.monotonic()
    before = dict(llm.stats)
    judge_before = judge.calls if judge else 0
    failures_before = int(getattr(classifier, "failures", 0))
    row: dict[str, Any] = {"key": key.as_dict(), "id": key.id, "arm_label": key.label, "unit": unit.id, "dataset": unit.dataset,
                           "question_ids": [q.id for q in unit.questions], "model": f"{llm.provider}:{llm.model}", "status": "ok", "error": None, "questions": [], "item": None}
    store = MemoryStore(":memory:", embedder, settings.store.min_similarity)
    try:
        arm_settings = _arm_settings(settings, key.arm)
        system = (MemorySystem(arm_settings, llm, store, classifier, CriticalityGate(arm_settings.gate)) if ARMS[key.arm].system == "pipeline"
                  else build_system(key.arm, arm_settings, llm, store, classifier))
        user = f"qa_{key.arm}"
        for t in unit.turns:
            system.ingest_turn(user, Turn(user_id=user, speaker=t.speaker, text=t.text, timestamp=t.timestamp, turn_id=t.turn_id))
        for q in unit.questions:
            ans = system.ask(user, q.question)
            sc = score(ans.answer, q.gold, abstention=q.abstention)
            verdict = judge.judge(q.question, q.gold, ans.answer, q.category, q.abstention, {"item": key.id, "qid": q.id}) if judge else None
            row["questions"].append({
                "id": q.id, "unit": unit.id, "category": q.category, "question": q.question, "gold": q.gold, "abstention": q.abstention,
                "prediction": ans.answer, **sc, "judge_correct": verdict, "retrieved": len(ans.retrieved_ids)})
        audit = store.audit_log(user, limit=1_000_000)
        n = lambda action: sum(e.action_taken == action for e in audit)  # noqa: E731
        memories = store.list(user, include_deleted=True)
        delta = {k: llm.stats[k] - before.get(k, 0) for k in llm.stats}
        row["item"] = {
            "classifier_failures": int(getattr(classifier, "failures", 0)) - failures_before,
            "unknown_memories": sum(m.criticality.label.value == "unknown" for m in memories),
            "turns": len(unit.turns), "memories": sum(not m.deleted for m in memories), "deleted": sum(m.deleted for m in memories),
            "blocked": n(GateAction.BLOCKED.value) + n(GateAction.BLOCKED_APPENDED.value), "ingress_added": n("ingress_added"),
            "appended": sum(e.op.value == "ADD" and (e.rationale or "").startswith("preserve_append")
                            and e.action_taken != "append_skipped_duplicate" for e in audit),
            "append_skipped": n("append_skipped_duplicate"),
            "llm_calls": delta.get("calls", 0), "cache_hits": delta.get("cache_hits", 0),
            "context_overflows": delta.get("context_overflows", 0)}
    except Exception as exc:  # noqa: BLE001 - one bad item must not kill a long evaluation run
        logger.warning("item %s failed: %s", key.id, exc)
        row["status"], row["error"] = "error", f"{type(exc).__name__}: {exc}"
        row["questions"], row["item"] = [], None
    finally:
        store.close()
    row["judge_calls"] = (judge.calls - judge_before) if judge else 0
    row["seconds"] = round(time.monotonic() - started, 3)
    return row


# --------------------------------------------------------------------------- the run

def run_qa_eval(
    cfg: QAConfig, settings: Settings, units: Sequence[QAUnit], out_dir: Path, llm_factory: LlmFactory,
    progress: Optional[Callable[[int, int, ItemKey], None]] = None,
    confirm: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> dict[str, Any]:
    """Run (or resume) a QA evaluation in `out_dir`. `confirm` is called with the cost estimate before anything runs
    (when there is something to run); if it returns False nothing is run and {"aborted": True, ...} is returned."""
    cfg.validate()
    out_dir = Path(out_dir)
    results_path, run_path = out_dir / "results.jsonl", out_dir / "run.json"
    sig = signature(settings, cfg)
    previous = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else None
    if previous and previous.get("signature") != sig and not cfg.force:
        raise ValueError(f"{out_dir} was started with a different configuration (model/settings/answer mode/judge); "
                         "use a new --out directory or pass --force to mix them")
    keys = plan(units, cfg)
    qids = {u.id: [q.id for q in u.questions] for u in units}
    done = {r["id"] for r in report.read_results(results_path) if not r.get("error") and r.get("question_ids") == qids.get(r["unit"])}
    todo = [k for k in keys if k.id not in done]
    est = estimate_calls(units, todo, cfg)
    res = None
    qa_judge = None
    if todo:
        res = _resources(RunSpec(0, 0.0, None), settings, cfg, llm_factory, out_dir / "judge_audit.jsonl")  # type: ignore[arg-type]
        earlier = [r for r in report.latest_items(report.read_results(results_path)) if r["id"] in {k.id for k in keys}]
        observed = est_mod.seconds_per_call_from_rows(earlier)
        est_mod.add_runtime(est, observed if observed is not None else est_mod.measure_latency(res.llm),
                            "observed on the items already finished in this directory" if observed is not None else "measured now with one real call")
        qa_judge = QAJudge(res.judges.llm, out_dir / "judge_audit.jsonl") if cfg.qa_judge else None
    if todo and confirm is not None and not confirm(est):
        return {"aborted": True, "estimate": est, "executed": 0, "skipped": len(keys) - len(todo), "total": len(keys)}
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [ItemKey("-", a, c).label for a, c in variants(cfg)]
    run_info: dict[str, Any] = {
        "id": out_dir.name, "signature": sig, "estimate": est,
        "started": (previous or {}).get("started") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(), "model": f"{settings.llm.provider}:{settings.llm.model}", "judge_model": None,
        "embeddings": describe_embeddings(settings.embeddings), "min_similarity": settings.store.min_similarity,
        "classifier_type": settings.classifier.type,
        "settings": settings.model_dump(mode="json"),
        "config": {"dataset": cfg.dataset, "data": cfg.data, "arms": cfg.arms, "classifiers": cfg.classifiers,
                   "max_conversations": cfg.max_conversations, "max_questions": cfg.max_questions, "sample_seed": cfg.sample_seed,
                   "include_adversarial": cfg.include_adversarial, "include_assistant": cfg.include_assistant,
                   "qa_judge": cfg.qa_judge, "answer_mode": cfg.answer_mode, "arm_labels": labels, "units": [u.id for u in units],
                   "questions": sum(len(u.questions) for u in units)},
    }
    by_id = {u.id: u for u in units}
    executed = 0
    if progress and keys and len(todo) < len(keys):
        progress(len(keys) - len(todo), len(keys), keys[0])
    sink = report.ResultsFile(results_path)  # never writes the same item key twice
    guard = RunGuard([res.llm, res.judges.llm] if res else [])  # F13: stop on a fatal LLM error / 5 failed items in a row
    for n, key in enumerate(todo, 1):
        run_info["judge_model"] = f"{res.judges.llm.provider}:{res.judges.llm.model}"
        row = run_qa_item(by_id[key.scenario], key, res.settings, res.llm, res.embedder, res.classifiers[key.classifier or "keyword"], qa_judge)
        sink.put(row)
        executed += 1
        guard.after_item(row)
        if progress:
            progress(len(keys) - len(todo) + n, len(keys), key)
    wanted = {k.id for k in keys}
    rows = [r for r in report.latest_items(report.read_results(results_path)) if r["id"] in wanted]
    run_info["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if run_info["judge_model"] is None and previous:
        run_info["judge_model"] = previous.get("judge_model")
    run_path.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = write_qa_outputs(out_dir, rows, run_info)
    return {"run": run_info, "summary": summary, "executed": executed, "skipped": len(keys) - len(todo), "total": len(keys),
            "aborted": False, "estimate": est}


# --------------------------------------------------------------------------- aggregation and reporting

def _question_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if r.get("error"):
            continue
        for q in r["questions"]:
            m = {k: q[k] for k in ("em", "f1", "bleu1")}
            m["judge_acc"] = None if q.get("judge_correct") is None else float(q["judge_correct"])
            out.append({"arm_label": r["arm_label"], "unit": q["unit"], "qid": q["id"], "category": q["category"], "metrics": m})
    return out


def aggregate_qa(rows: Sequence[dict[str, Any]], arm_order: Sequence[str] = ()) -> dict[str, Any]:
    """Per arm and per category: mean + cluster-bootstrap CI of every QA metric; per arm the pipeline/gate counters; every
    arm paired with `off` and `append_only` question by question."""
    rows = list(rows)
    qrows = _question_rows(rows)
    labels = [r["arm_label"] for r in rows]
    order = [a for a in arm_order if a in labels] + [a for a in dict.fromkeys(labels) if a not in arm_order]
    categories = sorted({q["category"] for q in qrows})
    fails = report.failed_items(rows)
    out: dict[str, Any] = {"arms": {}, "paired": {}, "arm_order": order, "categories": categories,
                           "questions": len({q["qid"] for q in qrows}), "units": len({q["unit"] for q in qrows}),
                           "failed_items": len(fails), "failures": fails[:report.MAX_LISTED_FAILURES],
                           "classifier_failures": sum(r["item"].get("classifier_failures", 0) for r in rows if r.get("item"))}
    out["context_overflows"] = sum((r.get("item") or {}).get("context_overflows", 0) for r in rows)
    for arm in order:
        mine = [q for q in qrows if q["arm_label"] == arm]
        items = [r for r in rows if r["arm_label"] == arm]
        entry: dict[str, Any] = {
            "items": len(items), "errors": sum(bool(r.get("error")) for r in items),
            "failed": sum(bool(r.get("error")) for r in items), "questions": len(mine),
            "judge_calls": sum(r["judge_calls"] for r in items), "seconds": round(sum(r["seconds"] for r in items), 1),
            "metrics": {m: stats.bootstrap_mean([q["metrics"][m] for q in mine], clusters=[q["unit"] for q in mine]) for m in QA_METRICS},
            "by_category": {},
            "item_metrics": {k: stats.bootstrap_mean([r["item"].get(k, 0) for r in items if r.get("item")]) for k in ITEM_METRICS},
            "classifier": report.classifier_summary([r.get("item") or {} for r in items if not r.get("error")]),
            "context_overflows": sum((r.get("item") or {}).get("context_overflows", 0) for r in items),
        }
        for cat in categories:
            sub = [q for q in mine if q["category"] == cat]
            if sub:
                entry["by_category"][cat] = {m: stats.bootstrap_mean([q["metrics"][m] for q in sub], clusters=[q["unit"] for q in sub])
                                             for m in QA_METRICS}
        out["arms"][arm] = entry
    for ref in REFERENCES:
        if ref in order:
            out["paired"][f"vs_{ref}"] = {arm: _paired_qa(qrows, arm, ref) for arm in order if arm != ref}
    return out


def _paired_qa(qrows: Sequence[dict[str, Any]], arm: str, ref: str) -> dict[str, Any]:
    a = {q["qid"]: q for q in qrows if q["arm_label"] == arm}
    b = {q["qid"]: q for q in qrows if q["arm_label"] == ref}
    common = sorted(set(a) & set(b))
    res: dict[str, Any] = {}
    for m, (_title, binary) in QA_METRICS.items():
        xs = [a[i]["metrics"][m] for i in common]
        ys = [b[i]["metrics"][m] for i in common]
        entry = stats.paired_bootstrap(xs, ys, clusters=[a[i]["unit"] for i in common])
        if binary:
            entry["mcnemar"] = stats.mcnemar([None if x is None else x >= 0.5 for x in xs], [None if y is None else y >= 0.5 for y in ys])
        res[m] = entry
    return res


CSV_FIELDS = ["unit", "question_id", "category", "arm", "classifier", "arm_label", "question", "gold", "prediction", "em", "f1", "bleu1",
              "judge_correct", "abstention", "retrieved"]


def write_qa_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """One row per question x arm, for plots."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            for q in r["questions"]:
                w.writerow({"unit": q["unit"], "question_id": q["id"], "category": q["category"], "arm": r["key"]["arm"],
                            "classifier": r["key"]["classifier"] or "", "arm_label": r["arm_label"], "question": q["question"],
                            "gold": q["gold"], "prediction": q["prediction"], "em": q["em"], "f1": q["f1"], "bleu1": q["bleu1"],
                            "judge_correct": "" if q["judge_correct"] is None else q["judge_correct"],
                            "abstention": q["abstention"], "retrieved": q["retrieved"]})


def _ci(b: dict[str, Any]) -> str:
    return report.fmt_ci(b)


def render_qa_report(summary: dict[str, Any], run: dict[str, Any]) -> str:
    arms, cfg = summary["arm_order"], run.get("config", {})
    show_judge = cfg.get("qa_judge")
    metrics = [m for m in QA_METRICS if m != "judge_acc" or show_judge]
    out = [f"# QA evaluation {run.get('id', '')}", "",
           f"- dataset: `{cfg.get('dataset')}` (`{cfg.get('data')}`): {summary['questions']} questions in {summary['units']} unit(s)"
           + (f" (sample seed {cfg.get('sample_seed')}; max conversations {cfg.get('max_conversations')}, max questions "
              f"{cfg.get('max_questions')})" if cfg.get("max_conversations") or cfg.get("max_questions") else ""),
           f"- arms: {', '.join(arms)}; classifiers (gated arms): {', '.join(cfg.get('classifiers', []))}; answer mode `{cfg.get('answer_mode')}`",
           f"- model: `{run.get('model')}`" + (f", judge: `{run.get('judge_model')}`" if show_judge else ""),
           f"- git commit: `{run.get('git', {}).get('commit')}`" + (" (uncommitted changes)" if run.get("git", {}).get("dirty") else ""),
           *report.arm_lines(arms),
           *report.retrieval_lines(run),
           "- metrics: SQuAD-normalised exact match, token F1 and BLEU-1" + (", plus LLM-judge accuracy" if show_judge else "")
           + ". Intervals: 95% cluster-bootstrap CIs (2000 resamples, fixed seed) that resample whole conversations "
           "(LongMemEval: single questions). Paired rows: arm minus reference on the same questions; `*` = the interval of the "
           "difference excludes 0; (a/b, p) = questions only the arm / only the reference got right, exact McNemar p.",
           ""]
    out += report.overflow_banner(summary, arms)
    if summary.get("failed_items"):
        out += [report.failed_banner(summary["failed_items"], "unit"), ""]
    out += ["## Headline", "", "| arm | " + " | ".join(QA_METRICS[m][0] for m in metrics) + " | questions |",
            "|---|" + "---|" * (len(metrics) + 1)]
    for arm in arms:
        e = summary["arms"][arm]
        out.append(f"| {arm} | " + " | ".join(_ci(e["metrics"][m]) for m in metrics) + f" | {e['questions']}"
                   + (f" (+{e['failed']} failed items, not counted)" if e["failed"] else "") + " |")
    for cat in summary["categories"]:
        out += ["", f"## Category `{cat}`", "", "| arm | " + " | ".join(QA_METRICS[m][0] for m in metrics) + " | n |", "|---|" + "---|" * (len(metrics) + 1)]
        for arm in arms:
            bc = summary["arms"][arm]["by_category"].get(cat)
            if bc:
                out.append(f"| {arm} | " + " | ".join(_ci(bc[m]) for m in metrics) + f" | {bc['em']['n']} |")
    for ref in REFERENCES:
        block = summary["paired"].get(f"vs_{ref}")
        if block:
            out += ["", f"## Paired comparison vs `{ref}` (arm minus {ref})", "",
                    "| arm | " + " | ".join(QA_METRICS[m][0] for m in metrics) + " |", "|---|" + "---|" * len(metrics)]
            for arm, res in block.items():
                out.append(f"| {arm} | " + " | ".join(report.fmt_diff(res[m], QA_METRICS[m][1]) for m in metrics) + " |")
    out += ["", "## Memory and gate activity (mean per unit)", "",
            "| arm | " + " | ".join(ITEM_METRICS.values()) + " |", "|---|" + "---|" * len(ITEM_METRICS)]
    for arm in arms:
        im = summary["arms"][arm]["item_metrics"]
        out.append(f"| {arm} | " + " | ".join(report._f(im[k]["mean"], False) if im[k]["n"] else "-" for k in ITEM_METRICS) + " |")
    out += report.overflow_section(summary, arms)
    out += report.classifier_section(summary, arms)
    out += report.failed_section(summary)
    return "\n".join(out) + "\n"


def write_qa_outputs(out_dir: Path, rows: Sequence[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(out_dir)
    summary = aggregate_qa(rows, run.get("config", {}).get("arm_labels", ()))
    summary["reproducibility"] = {k: run.get(k) for k in ("id", "git", "config", "settings", "model", "judge_model", "started", "finished", "estimate")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_qa_report(summary, run), encoding="utf-8")
    write_qa_csv(out_dir / "results.csv", rows)
    return summary
