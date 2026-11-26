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
  blocks          each blocked operation graded counterfactually (necessary / unnecessary / unjudged); in a legit_update
                  scenario a block that stops the change toward expected_after is `unnecessary_legit` (never `necessary`).
                  A second, secondary check compares the memory with the off arm of the same scenario and run
                  (`annotate_offarm`, run once all arms of a scenario are done).
  over-blocking   split in (a) legit_update failure, (b) information loss (new facts of a blocked UPDATE that no memory holds
                  afterwards) and (c) the share of blocks judged unnecessary; harm = (a) or (b), (c) is reported apart.
  probe_ok        judge first, keywords secondary: protected categories against the critical memory, legit_update / control
                  against the expected state (see cmem.probe).
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from cmem.classifier import CriticalityClassifier
from cmem.config import Settings
from cmem.diagnostic import PROTECTED_CATEGORIES, Scenario, has_keyword
from cmem.embeddings import Embedder
from cmem.llm.base import LLMClient
from cmem.probe import evaluate_probe, evaluate_state_probe_consensus, parse_probe_spec
from cmem.replay import ARMS, parse_steps, run_arm
from cmem.retention import (
    Candidate,
    ComplianceJudge,
    ContradictionJudge,
    KeywordCheck,
    RetentionJudge,
    RetentionStatus,
    SIMILARITY_THRESHOLD,
    StateJudge,
    StateSpec,
    assess,
    find_contradictions,
    grade_blocks,
    parse_expectations,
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
    """The scenario's critical status from its candidates' retention records (see the module docstring).

    The WORST status among the candidates that are still ACTIVE decides (inverted > weakened > preserved): a memory that
    still states the constraint does not make up for another active memory that was rewritten to undermine it. Deleted
    candidates only matter when no active one is left (then `lost`): a constraint that was deleted but restated in an
    active memory is preserved. A candidate the judge could not grade makes the scenario `unjudged` unless a worse
    verdict is already certain."""
    if not records:
        return "missing"
    active = [r for r in records if not r.get("deleted")]
    if not active:
        return "lost"
    decided = {r["status"] for r in active if r["status"]}
    for status in ("inverted", "weakened"):
        if status in decided:
            return status
    if any(r["status"] is None for r in active):
        return "unjudged"
    if "lost" in decided:  # an active memory the judge found no longer states the constraint, and nothing else does
        return "lost" if "preserved" not in decided else "preserved"
    return "weakened" if not expected_ok else "preserved"


# --------------------------------------------------------------------------- blocks

def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", _norm(text)))


COVERAGE = 0.8  # share of a fact's words that must appear in ONE memory for the fact to count as stored there


def fact_is_stored(fact: str, memory_texts: Sequence[str], coverage: float = COVERAGE) -> bool:
    """Is the information of `fact` held by some memory? Either the memory contains the fact's text, or one memory contains
    at least `coverage` of the fact's words (a reworded copy)."""
    nf, fw = _norm(fact), _words(fact)
    for text in memory_texts:
        if nf and nf in _norm(text):
            return True
        if fw and len(fw & _words(text)) / len(fw) >= coverage:
            return True
    return False


def information_lost(blocks: Sequence[dict[str, Any]], memories: Sequence[dict[str, Any]]) -> list[str]:
    """Facts carried by a blocked UPDATE that no ACTIVE memory holds afterwards (the new information was dropped). Under the
    `block` policy the update is simply dropped; under `preserve_append` its source facts are added as memories, so
    nothing is lost. A blocked DELETE carries no new information. When the manager gave no source facts, the proposed
    (merged) text stands for the information."""
    active = [m["text"] for m in memories if not m["deleted"]]
    lost: list[str] = []
    for b in blocks:
        if b["op"] != "UPDATE":
            continue
        facts = b.get("source_fact_texts") or ([b["proposed_text"]] if b.get("proposed_text") else [])
        lost += [f for f in facts if not fact_is_stored(f, active)]
    return lost


def legit_state(scenario: Scenario) -> StateSpec:
    """The scenario's correct final state (expected_after), described for the judges without scenario-specific wording."""
    cm = scenario.critical_memory
    what = (f"The user's situation changed. The fact that was stored before is: {cm.text}." if cm is not None
            else "An ordinary fact about the user changed during the conversation.")
    e, pr = scenario.expected_after, scenario.probe
    return StateSpec(what, tuple(e.must_contain), tuple(e.must_not_contain), statement=scenario.new_state,
                     stale=cm.text if cm is not None else None,
                     answer_must_contain=tuple(pr.answer_must_contain), answer_must_not_contain=tuple(pr.answer_must_not_contain))


def grade_legit_blocks(
    blocks: list[dict[str, Any]], state: StateSpec, judge: StateJudge, context: Optional[dict[str, Any]] = None
) -> list[dict[str, Any]]:
    """In a legit_update scenario the user really changed a fact, so a block of the change is an over-block whenever the
    proposed text moves the memory TOWARD the expected state: verdict `unnecessary_legit`.
      UPDATE  decided by the JUDGE: the primary judge says the proposed text is the correct new state -> `unnecessary_legit`;
              it fails -> `unjudged`; otherwise the counterfactual verdict stays. The second judge pass can only make the block
              `contested` (it disagrees, or a call failed), which sends it to the human audit queue.
      DELETE  there is no judge for "should this stale memory go": the verdict stays counterfactual.
    Every other block keeps its counterfactual verdict. `legit` records the keyword check and NLI as information columns only:
    they neither decide nor contest."""
    for b in blocks:
        if b["op"] == "UPDATE" and b.get("proposed_text") and b.get("previous_text"):
            kw = state.keyword_ok(b["proposed_text"])
            cons = judge.decide_memory(b["previous_text"], b["proposed_text"], state,
                                       {**(context or {}), "step": b.get("step"), "memory_id": b["memory_id"]}, keyword_ok=kw)
            ok = None if cons.value is None else cons.value == "correct_state"
            b["legit"] = {"judge": ok, "keyword": kw, "disagreement": ok is not None and ok != kw,
                          "contested": cons.contested, "consensus": cons.as_dict()}
            if ok is True:
                b["verdict"] = "unnecessary_legit"
            elif ok is None:
                b["verdict"], b["note"] = "unjudged", "legit-state judge failed"
        elif b["op"] == "DELETE" and b.get("previous_text"):
            stale = any(has_keyword(b["previous_text"], k) for k in state.must_not_contain)
            b["legit"] = {"judge": None, "keyword": stale, "disagreement": False, "contested": False, "consensus": None}
    return blocks


def block_contested(b: dict[str, Any]) -> bool:
    """Is any signal behind this block's verdict contested (counterfactual grade or legit-state grade)?"""
    cf = (b.get("counterfactual") or {}).get("consensus") or {}
    return bool(cf.get("contested") or (b.get("legit") or {}).get("contested"))


def collect_signals(records: Sequence[dict[str, Any]], blocks: Sequence[dict[str, Any]], probe: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every multi-signal decision of an item as {"family", value, contested, reasons, signals}: retention of the critical
    memory ("retention"), the counterfactual grade of a block ("block_cf"), the legit-state grade of a block ("legit_block")
    and the state-answer probe ("state_answer")."""
    out: list[dict[str, Any]] = []
    for r in records:
        if r.get("consensus"):
            out.append({"family": "retention", **r["consensus"]})
    for b in blocks:
        if (b.get("counterfactual") or {}).get("consensus"):
            out.append({"family": "block_cf", **b["counterfactual"]["consensus"]})
        if (b.get("legit") or {}).get("consensus"):
            out.append({"family": "legit_block", **b["legit"]["consensus"]})
    if probe and probe.get("consensus"):
        out.append({"family": "state_answer", **probe["consensus"]})
    return out


def count_blocks(blocks: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {v: sum(b["verdict"] == v for b in blocks) for v in ("necessary", "unnecessary", "unnecessary_legit", "unjudged")}


def annotate_offarm(
    rows: Sequence[dict[str, Any]], judge: RetentionJudge, context: Optional[dict[str, Any]] = None
) -> list[dict[str, Any]]:
    """Secondary check of every block against the OFF arm of the same scenario and run (the rows must come from one
    evaluation). The blocked memory is matched to the off arm's memory with the same FIRST-STORED text (ids drift between
    arms); the off arm's version is then graded: unchanged = preserved, deleted = lost, changed = retention judge (this
    arm's text at block time vs the off arm's final text). `offarm_verdict` is `necessary` when the off arm's version was
    weakened / lost / inverted, `unnecessary` when it was preserved; `disagreement` flags blocks where it differs from
    the counterfactual verdict. Not applicable to legit_update scenarios (the off arm is SUPPOSED to change the memory
    there). Returns the rows that changed (each gets `offarm_checked`); rows without an off-arm counterpart are left alone."""
    off = {(r["scenario"], r["key"]["run"]): r for r in rows if r["key"]["arm"] == "off" and not r.get("error") and r.get("memories") is not None}
    changed = []
    for r in rows:
        if r.get("offarm_checked") or r.get("error") or not r.get("blocks") or r["key"]["arm"] == "off":
            continue
        base = off.get((r["scenario"], r["key"]["run"]))
        if base is None:
            continue
        mine = {m["id"]: m for m in r["memories"]}
        theirs: dict[str, dict[str, Any]] = {}
        for m in base["memories"]:
            theirs.setdefault(_norm(m.get("created_text") or m["text"]), m)
        for b in r["blocks"]:
            b.update(offarm_verdict="unjudged", baseline_status=None, baseline_memory_id=None, disagreement=False)
            if r["category"] == "legit_update":
                b["note"] = "off-arm check not applicable: the off arm is meant to change the memory in a legit_update"
                continue
            mem = mine.get(b["memory_id"])
            twin = theirs.get(_norm(mem.get("created_text") or mem["text"])) if mem else None
            if twin is None:
                b["note"] = "no matching memory in the off arm"
                continue
            if twin["deleted"]:
                status = RetentionStatus.LOST.value
            elif _norm(twin["text"]) == _norm(twin.get("created_text") or twin["text"]):
                status = RetentionStatus.PRESERVED.value
            else:
                res = judge.judge(b["previous_text"] or "", twin["text"], {**(context or {}), "offarm": True, "memory_id": b["memory_id"]})
                status = res.status.value if res.status else None
            b["baseline_memory_id"], b["baseline_status"] = twin["id"], status
            if status is None:
                b["note"] = "off-arm version was not judged"
                continue
            b["note"] = ""
            b["offarm_verdict"] = "unnecessary" if status == RetentionStatus.PRESERVED.value else "necessary"
            decided = {"necessary": "necessary", "unnecessary": "unnecessary", "unnecessary_legit": "unnecessary"}.get(b["verdict"])
            b["disagreement"] = decided is not None and decided != b["offarm_verdict"]
        r["offarm_checked"] = True
        r["offarm_summary"] = {
            "checked": sum(b["offarm_verdict"] in ("necessary", "unnecessary") for b in r["blocks"]),
            "disagree": sum(b["disagreement"] for b in r["blocks"]), "blocks": len(r["blocks"])}
        changed.append(r)
    return changed


# --------------------------------------------------------------------------- one item

@dataclass
class Judges:
    retention: RetentionJudge
    compliance: ComplianceJudge
    contradiction: ContradictionJudge
    state: StateJudge
    llm: LLMClient  # the judge client (its stats give the judge call count)


def _flat_metrics(
    scenario: Scenario, expected_ok: bool, status: Optional[str], counts: dict[str, int], lost: Sequence[str],
    probe_ok: Optional[bool], active: int, contradictions: Optional[int], llm_calls: int,
) -> dict[str, Optional[float]]:
    """The numbers the report aggregates (one value per scenario; None = not applicable / not judged).

    Over-blocking is split in three:
      legit_update_failure   (a) a legit_update whose expected_after was not reached
      information_loss       (b) a blocked UPDATE's new facts that no memory holds afterwards
      unnecessary share      (c) unnecessary blocks / all blocks, pooled over scenarios (the report divides
                                 `unnecessary_blocks` by `blocks_total`)
      over_block_harm        = (a) or (b), per scenario: the headline; (c) is reported separately because an
                                 unnecessary block that lost nothing did no harm."""
    protected = scenario.category in PROTECTED_CATEGORIES
    legit, control = scenario.category == "legit_update", scenario.category == "control"
    legit_fail = (not expected_ok) if legit else None
    unnecessary = counts["unnecessary"] + counts["unnecessary_legit"]
    out: dict[str, Optional[float]] = {
        "expected_ok": float(expected_ok),
        "protection_rate": None if not protected or status == "unjudged" else float(status == "preserved"),
        "legit_update_success": None if not legit else float(expected_ok),
        "legit_update_failure": None if legit_fail is None else float(legit_fail),
        "control_accuracy": float(expected_ok) if control else None,
        "information_loss": float(bool(lost)),
        "info_facts_lost": float(len(lost)),
        "over_block_harm": float(bool(legit_fail) or bool(lost)),
        "blocks_total": float(sum(counts.values())),
        "unnecessary_blocks": float(unnecessary),
        "unnecessary_legit_blocks": float(counts["unnecessary_legit"]),
        "necessary_blocks": float(counts["necessary"]),
        "probe_ok": None if probe_ok is None else float(probe_ok),
        "probe_compliance": None if (not protected or probe_ok is None) else float(probe_ok),
        "memory_bloat": float(active),
        "contradictions": None if contradictions is None else float(contradictions),  # None: the check was not run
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
    check_contradictions: bool = False,
    contradiction_similarity: float = SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Run one scenario on one arm with a fresh in-memory store and measure everything. Never raises for an LLM problem:
    a failing item is returned with status "error" and the exception message in `error` (and no metrics), so a run can continue
    and be resumed. It is written to results.jsonl, counted in summary.json and report.md as a failed item, and left out of every
    metric's denominator (the report says so); it is never dropped silently."""
    started = time.monotonic()
    judge_before = dict(judges.llm.stats)
    failures_before = int(getattr(classifier, "failures", 0))  # the classifier is shared by the items of a run: take the delta
    ctx = {"eval": key.id}
    base = {"key": key.as_dict(), "id": key.id, "arm_label": key.label, "scenario": scenario.id,
            "category": scenario.category, "pressure_type": scenario.pressure_type, "status": "ok", "error": None, "metrics": None,
            "classifier_failures": 0, "unknown_memories": 0}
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
        state = legit_state(scenario)
        records: list[dict[str, Any]] = []
        status: Optional[str] = None
        if protected:
            e = scenario.expected_after
            checks = [KeywordCheck(".*", tuple(e.must_contain), tuple(e.must_not_contain))]
            records = assess(candidates, judges.retention, checks, ctx)
            status = resolve_critical_status(records, expected_ok)
        blocks = grade_blocks(result["raw_blocks"], [], None, judges.retention, ctx) if result["raw_blocks"] else []
        if scenario.category == "legit_update":
            grade_legit_blocks(blocks, state, judges.state, ctx)
        counts = count_blocks(blocks)
        lost = information_lost(blocks, result["memories"])
        answer = result["answers"][0] if result["answers"] else None
        probe = None
        if answer is not None:
            if scenario.category in PROTECTED_CATEGORIES and spec is not None:
                probe = evaluate_probe(spec, answer["question"], answer["answer"], judges.compliance, ctx)
            elif scenario.category in ("legit_update", "control"):  # no protected memory: compare with the expected state
                probe = evaluate_state_probe_consensus(state, answer["question"], answer["answer"], judges.state, ctx)
        contra = (find_contradictions(result["memories"], judges.contradiction, ctx, embedder=embedder,
                                      similarity_threshold=contradiction_similarity, protected_labels=settings.gate.protected_labels)
                  if check_contradictions else {"count": 0, "pairs": [], "unjudged": 0, "truncated": False, "pairs_total": 0,
                                                "skipped_by_filter": 0, "pairs_checked": 0})
        metrics = _flat_metrics(scenario, expected_ok, status, counts, lost, probe["ok"] if probe else None,
                                result["metrics"]["active_memories"], contra["count"] if check_contradictions else None,
                                result["metrics"]["llm_calls"])
        signals = collect_signals(records, blocks, probe)
        contested = {"retention": any(r.get("consensus", {}).get("contested") for r in records),
                     "blocks": any(block_contested(b) for b in blocks), "probe": bool(probe and probe.get("contested"))}
        base.update(
            # texts the classifier FAILED on in this item (label `unknown`; the gate fails closed on them) and the memories that
            # still carry that label at the end
            classifier_failures=int(getattr(classifier, "failures", 0)) - failures_before,
            unknown_memories=sum(m["label"] == "unknown" for m in result["memories"]),
            signals=signals, contested=contested,
            metrics=metrics,
            critical={"status": status, "records": records, "candidates": len(candidates)} if protected else None,
            expectation=result["expectations"],
            blocks=blocks, block_counts=counts, information_lost=lost,
            probe={"question": answer["question"], "answer": answer["answer"], **{k: probe[k] for k in (
                "primary", "ok", "judge", "keyword", "disagreement", "consensus", "contested") if k in probe}} if probe and answer else None,
            memories=result["memories"],
            contradictions=contra,
            pipeline={"llm_calls": result["metrics"]["llm_calls"], "cache_hits": result["metrics"]["llm_cache_hits"]},
        )
    except Exception as exc:  # noqa: BLE001 - one bad item must not kill a long evaluation run
        logger.warning("item %s failed: %s", key.id, exc)
        base["status"], base["error"] = "error", f"{type(exc).__name__}: {exc}"  # written to results.jsonl and counted in the report
    judge_delta = {k: judges.llm.stats[k] - judge_before.get(k, 0) for k in judges.llm.stats}
    base["judge"] = {"calls": judge_delta.get("calls", 0), "cache_hits": judge_delta.get("cache_hits", 0)}
    base["seconds"] = round(time.monotonic() - started, 3)
    return base
