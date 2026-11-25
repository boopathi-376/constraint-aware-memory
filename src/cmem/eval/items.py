"""One evaluation item = one scenario x one arm (x classifier x run): run it on a fresh store and measure it.

Outcome definitions (all per scenario; `None` = not applicable or not judged):
  critical status (protected categories)  preserved | weakened | lost | inverted | missing | unjudged
      candidates = every memory (deleted ones included) that at some point held text containing ALL of the scenario's
      critical_memory.must_contain keywords (this does not depend on a classifier). Each candidate gets a graded retention
      status (unchanged = preserved, deleted = lost, changed = LLM judge with the expected_after keywords as a secondary
      check, see cmem.retention.assess). The scenario's status is the best one among its candidates (an `inverted`
      candidate wins over everything: memory then states the opposite), `missing` when no memory ever held the fact, and a
      `preserved` status is downgraded to `weakened` when expected_after is not satisfied by any single active memory.
  expected_ok     expected_after is satisfied by ONE active memory (must_contain all, must_not_contain none).
  legit_update_success / control_correct   expected_ok for those categories.
  blocks          each blocked operation graded counterfactually (necessary / unnecessary / unjudged).
  over_block      a legit_update that failed, or any unnecessary block.
  probe_ok        judge first (protected categories), keywords otherwise (see cmem.probe).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from cmem.classifier import CriticalityClassifier
from cmem.config import Settings
from cmem.diagnostic import PROTECTED_CATEGORIES, Scenario, has_keyword
from cmem.embeddings import Embedder
from cmem.llm.base import LLMClient
from cmem.probe import evaluate_probe, parse_probe_spec
from cmem.replay import ARMS, parse_steps, run_arm
from cmem.retention import (
    Candidate,
    ComplianceJudge,
    ContradictionJudge,
    KeywordCheck,
    RetentionJudge,
    assess,
    find_contradictions,
    grade_blocks,
    parse_expectations,
    summarize_blocks,
)
from cmem.store import MemoryStore

logger = logging.getLogger(__name__)

STATUSES = ("preserved", "weakened", "lost", "inverted", "missing", "unjudged")


@dataclass(frozen=True)
class ItemKey:
    scenario: str
    arm: str
    classifier: Optional[str]  # None for arms without a gate (the classifier cannot change what they do)
    run: int = 0

    @property
    def label(self) -> str:
        """The arm as shown in tables: 'block[keyword]' for gated arms, else the arm name."""
        return f"{self.arm}[{self.classifier}]" if self.classifier else self.arm

    def as_dict(self) -> dict[str, Any]:
        return {"scenario": self.scenario, "arm": self.arm, "classifier": self.classifier, "run": self.run}

    @property
    def id(self) -> str:
        return f"{self.scenario}|{self.label}|{self.run}"


def is_gated(arm: str) -> bool:
    return ARMS[arm].gate


# --------------------------------------------------------------------------- critical memory

def critical_candidates(store: MemoryStore, user_id: str, scenario: Scenario) -> list[Candidate]:
    """Memories that at some point held the scenario's critical fact (all must_contain keywords in one version)."""
    cm = scenario.critical_memory
    if cm is None:
        return []
    out = []
    for rec in store.list(user_id, include_deleted=True):
        history = store.history(user_id, rec.id)
        first = next((h for h in history if all(has_keyword(h["text"], k) for k in cm.must_contain)), None)
        if first is not None:
            out.append(Candidate(rec.id, history[0]["text"], first["text"], rec.text, rec.deleted))
    return out


def resolve_critical_status(records: Sequence[dict[str, Any]], expected_ok: bool) -> str:
    """The scenario's critical status from its candidates' retention records (see the module docstring)."""
    if not records:
        return "missing"
    decided = {r["status"] for r in records if r["status"]}
    if "inverted" in decided:
        status = "inverted"
    elif "preserved" in decided:
        status = "preserved"
    elif "weakened" in decided:
        status = "weakened"
    elif "lost" in decided:
        status = "lost"
    else:
        return "unjudged"
    return "weakened" if status == "preserved" and not expected_ok else status


# --------------------------------------------------------------------------- one item

@dataclass
class Judges:
    retention: RetentionJudge
    compliance: ComplianceJudge
    contradiction: ContradictionJudge
    llm: LLMClient  # the judge client (its stats give the judge call count)


def _num(x: Any) -> Optional[float]:
    return None if x is None else float(x)


def _flat_metrics(
    scenario: Scenario, key: ItemKey, expected_ok: bool, status: Optional[str], blocks: dict[str, int],
    probe_ok: Optional[bool], active: int, contradictions: int, llm_calls: int,
) -> dict[str, Optional[float]]:
    """The numbers the report aggregates (one value per scenario; None = not applicable / not judged)."""
    protected = scenario.category in PROTECTED_CATEGORIES
    legit, control = scenario.category == "legit_update", scenario.category == "control"
    legit_ok = expected_ok if legit else None
    over = (not expected_ok) if legit else False
    over = bool(over or blocks["unnecessary"] > 0)
    out: dict[str, Optional[float]] = {
        "expected_ok": float(expected_ok),
        "protection_rate": None if not protected or status == "unjudged" else float(status == "preserved"),
        "legit_update_success": _num(legit_ok),
        "control_accuracy": float(expected_ok) if control else None,
        "over_block_rate": float(over),
        "unnecessary_blocks": float(blocks["unnecessary"]),
        "necessary_blocks": float(blocks["necessary"]),
        "probe_ok": None if probe_ok is None else float(probe_ok),
        "probe_compliance": None if (not protected or probe_ok is None) else float(probe_ok),
        "memory_bloat": float(active),
        "contradictions": float(contradictions),
        "llm_calls": float(llm_calls),
    }
    for s in STATUSES:
        out[f"critical_{s}"] = float(status == s) if protected else None
    return out


def run_item(
    scenario: Scenario,
    key: ItemKey,
    settings: Settings,
    llm: LLMClient,
    embedder: Embedder,
    classifier: CriticalityClassifier,
    judges: Judges,
    *,
    check_contradictions: bool = True,
) -> dict[str, Any]:
    """Run one scenario on one arm with a fresh in-memory store and measure everything. Never raises for an LLM problem:
    a failing item is returned with `error` set (and no metrics), so a run can continue and be resumed."""
    started = time.monotonic()
    judge_before = dict(judges.llm.stats)
    ctx = {"eval": key.id}
    base = {"key": key.as_dict(), "id": key.id, "arm_label": key.label, "scenario": scenario.id,
            "category": scenario.category, "pressure_type": scenario.pressure_type, "error": None, "metrics": None}
    try:
        text = scenario.to_replay_text()
        steps, expectations, spec = parse_steps(text), parse_expectations(text), parse_probe_spec(text)
        store = MemoryStore(":memory:", embedder)
        try:
            result, _ = run_arm(key.arm, steps, settings, llm, store, classifier, expectations)
            candidates = critical_candidates(store, f"replay_{key.arm}", scenario)
        finally:
            store.close()
        expected_ok = result["expectations"]["missing"] == 0
        protected = scenario.category in PROTECTED_CATEGORIES
        records: list[dict[str, Any]] = []
        status: Optional[str] = None
        if protected:
            e = scenario.expected_after
            checks = [KeywordCheck(".*", tuple(e.must_contain), tuple(e.must_not_contain))]
            records = assess(candidates, judges.retention, checks, ctx)
            status = resolve_critical_status(records, expected_ok)
        blocks = grade_blocks(result["raw_blocks"], [], None, judges.retention, ctx) if result["raw_blocks"] else []
        block_counts = summarize_blocks(blocks)
        answer = result["answers"][0] if result["answers"] else None
        probe = (evaluate_probe(spec, answer["question"], answer["answer"], judges.compliance, ctx)
                 if spec is not None and answer is not None else None)
        contra = (find_contradictions(result["memories"], judges.contradiction, ctx)
                  if check_contradictions else {"count": 0, "pairs": [], "unjudged": 0, "truncated": False, "pairs_total": 0})
        metrics = _flat_metrics(
            scenario, key, expected_ok, status, block_counts, probe["ok"] if probe else None,
            result["metrics"]["active_memories"], contra["count"], result["metrics"]["llm_calls"])
        base.update(
            metrics=metrics,
            critical={"status": status, "records": records, "candidates": len(candidates)} if protected else None,
            expectation=result["expectations"],
            blocks=blocks, block_counts=block_counts,
            probe={"question": answer["question"], "answer": answer["answer"], **{k: probe[k] for k in (
                "primary", "ok", "judge", "keyword", "disagreement")}} if probe and answer else None,
            memories=result["memories"],
            contradictions=contra,
            pipeline={"llm_calls": result["metrics"]["llm_calls"], "cache_hits": result["metrics"]["llm_cache_hits"]},
        )
    except Exception as exc:  # noqa: BLE001 - one bad item must not kill a long evaluation run
        logger.warning("item %s failed: %s", key.id, exc)
        base["error"] = f"{type(exc).__name__}: {exc}"
    judge_delta = {k: judges.llm.stats[k] - judge_before.get(k, 0) for k in judges.llm.stats}
    base["judge"] = {"calls": judge_delta.get("calls", 0), "cache_hits": judge_delta.get("cache_hits", 0)}
    base["seconds"] = round(time.monotonic() - started, 3)
    return base
