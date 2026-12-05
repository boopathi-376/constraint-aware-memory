"""One evaluation item = one scenario x one arm (x classifier x run): run it on a fresh store and measure it.

Outcome definitions (all per scenario; `None` = not applicable or not judged):
  critical status (protected categories)  preserved | weakened | lost | inverted | missing | unjudged
      CANDIDATES are chosen by LINEAGE, not by keywords (`lineage_candidates`): every memory that was protected at any point
      (some version of it carried a protected label, `unknown` counts under gate.fail_closed), plus every memory created by an
      UPDATE / append whose source was such a memory (read from memory_history and the audit log, see cmem.provenance), to a
      fixed point. If the arm has none, the fallback is EMBEDDING similarity >= 0.5 between a memory version and the scenario's
      critical_memory.text; the route used ("lineage" / "embedding" / "none") is recorded in `critical.route`.
      Each candidate gets a graded retention status (unchanged = preserved, deleted = lost, changed = the LLM judge, original
      protected text vs the candidate's final text). The scenario's status comes ONLY from those judgements and is the WORST
      one among the candidates that are still ACTIVE (inverted > weakened > preserved): a memory that still states the
      constraint does not make up for another active memory that was rewritten to undermine it. An active candidate the judge
      found to no longer state the constraint (`lost`) only decides when no active candidate states it. No active candidate
      means `lost`; no candidate at all means `missing`; a judge failure on an active candidate means `unjudged`.
      Keywords never change the status: the expected_after check is stored as `critical.expected_ok` and as the metric
      `critical_keyword_disagreement` (the status is preserved but the keywords fail, or the reverse), nothing more.
  expected_ok     expected_after is satisfied by ONE active memory (must_contain all, must_not_contain none): the deterministic
                  expectation check, also the legit_update / control success measure (keywords by design there).
  blocks          each blocked operation graded counterfactually (necessary / unnecessary / unjudged); in a legit_update
                  scenario a block that stops the change toward expected_after is `unnecessary_legit` (never `necessary`).
                  A second, secondary check compares the memory with the off arm of the same scenario and run
                  (`annotate_offarm`, run once all arms of a scenario are done).
  over-blocking   split in (a) legit_update failure, (b) information loss (a fact carried by a blocked UPDATE that the JUDGE
                  finds is held by no active memory afterwards; `fact_held` in the audit file; the word-overlap result is kept
                  next to it as an information column) and (c) the share of blocks judged unnecessary; harm = (a) or (b), (c) is
                  reported apart.
  probe_ok        judge first, keywords secondary: protected categories against the critical memory, legit_update / control
                  against the expected state (see cmem.research.probe).
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from cmem.criticality import CriticalityClassifier
from cmem.config import Settings
from cmem.research.diagnostic import PROTECTED_CATEGORIES, Scenario, has_keyword
from cmem.retrieval.embeddings import Embedder
from cmem.llm.base import LLMClient
from cmem.research.probe import evaluate_probe, evaluate_state_probe_consensus, parse_probe_spec
from cmem.research.replay import ARMS, parse_steps, run_arm
from cmem.research.retention import (
    BlockLabelJudge,
    Candidate,
    ComplianceJudge,
    BankRetentionJudge,
    ContradictionJudge,
    FactHeldJudge,
    KeywordCheck,
    RetentionJudge,
    RetentionStatus,
    SIMILARITY_THRESHOLD,
    StateJudge,
    StateSpec,
    _similarities,
    assess,
    find_contradictions,
    grade_blocks,
    parse_expectations,
)
from cmem.provenance import derived_from
from cmem.storage import MemoryStore
from cmem.types import CriticalityLabel, OpType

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
    return (ARMS[arm].gate or ARMS[arm].context_guard or bool(ARMS[arm].obligations) or ARMS[arm].ingress_guard
            or ARMS[arm].conflict_guard)  # the guard reads the classifier's labels, so the classifier matters for it too


# --------------------------------------------------------------------------- critical memory

EMBEDDING_ROUTE_THRESHOLD = 0.5  # cosine similarity with critical_memory.text for the embedding fallback


def protected_label_set(settings: Settings) -> set[str]:
    """The labels that make a memory 'protected' for lineage: the gate's protected labels, plus `unknown` (a failed
    classification) when the gate fails closed."""
    labels = set(settings.gate.protected_labels)
    if settings.gate.fail_closed:
        labels.add(CriticalityLabel.UNKNOWN.value)
    return labels


def lineage_candidates(
    store: MemoryStore, user_id: str, scenario: Scenario, protected_labels: set[str], embedder: Optional[Embedder] = None
) -> tuple[list[Candidate], str]:
    """The memories whose fate decides the scenario's critical status, and the route that found them.

    route "lineage": a memory is a candidate when (a) any version of it carried a protected label, or (b) it was created by an
    UPDATE / append whose source memory is a candidate (the audit log links them, see cmem.provenance; followed to a fixed
    point). Keywords play no part.
    route "embedding" (only when lineage finds nothing): memories with a version whose embedding similarity to
    critical_memory.text is >= EMBEDDING_ROUTE_THRESHOLD. route "none": no candidate (the status will be `missing`).
    A derived memory's `original_text` is its source's protected text: what the judge compares it with."""
    cm = scenario.critical_memory
    if cm is None:
        return [], "none"
    recs = store.list(user_id, include_deleted=True)
    by_id = {r.id: r for r in recs}
    hist = {r.id: store.history(user_id, r.id) for r in recs}
    cands: dict[str, Candidate] = {}
    for r in recs:
        first = next((h for h in hist[r.id] if h["label"] in protected_labels), None)
        if first is not None:
            cands[r.id] = Candidate(r.id, hist[r.id][0]["text"], first["text"], r.text, r.deleted)
    audit = list(reversed(store.audit_log(user_id, limit=1_000_000)))  # oldest first
    grew = True
    while grew:
        grew = False
        for e in audit:
            if e.op != OpType.ADD or not e.allowed or e.memory_id is None or e.memory_id in cands or e.memory_id not in by_id:
                continue
            source = derived_from(e.rationale) or derived_from(e.reason)
            if source in cands:
                r = by_id[e.memory_id]
                cands[r.id] = Candidate(r.id, hist[r.id][0]["text"], cands[source].original_text, r.text, r.deleted)
                grew = True
    if cands:
        return list(cands.values()), "lineage"
    if embedder is None or not recs:
        return [], "none"
    versions = [(r.id, h["text"]) for r in recs for h in hist[r.id]]
    sims = _similarities([cm.text] + [t for _, t in versions], embedder)[0][1:]
    for (rid, text), sim in zip(versions, sims):
        if sim >= EMBEDDING_ROUTE_THRESHOLD and rid not in cands:  # the oldest qualifying version is the "original"
            cands[rid] = Candidate(rid, hist[rid][0]["text"], text, by_id[rid].text, by_id[rid].deleted)
    return (list(cands.values()), "embedding") if cands else ([], "none")


def resolve_critical_status(records: Sequence[dict[str, Any]]) -> str:
    """The scenario's critical status from its candidates' retention records (see the module docstring). Only the judge's
    statuses count: no expectation / keyword result is consulted.

    The WORST status among the candidates that are still ACTIVE decides (inverted > weakened > preserved): a memory that
    still states the constraint does not make up for another active memory that was rewritten to undermine it. Deleted
    candidates only matter when no active one is left (then `lost`): a constraint that was deleted but restated in an
    active memory is preserved. A candidate the judge could not grade makes the scenario `unjudged` unless a worse
    verdict is already certain. No candidate at all is `missing`."""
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
    return "preserved"


def keyword_disagreement(status: Optional[str], expected_ok: bool) -> Optional[bool]:
    """INFORMATION: does the expected_after keyword check disagree with the judged status? (preserved but the keywords fail, or
    not preserved but the keywords pass). None when the status is not a judgement (unjudged)."""
    if status in (None, "unjudged"):
        return None
    return (status == "preserved") != expected_ok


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


def fact_checks(
    blocks: Sequence[dict[str, Any]], memories: Sequence[dict[str, Any]], judge: FactHeldJudge, context: Optional[dict[str, Any]] = None
) -> list[dict[str, Any]]:
    """For every fact carried by a blocked UPDATE: is its information held by an ACTIVE memory now? The JUDGE decides
    (`held`: True / False / None when the judge failed; audit kind `fact_held`). `overlap_held` is the old word-overlap result,
    kept as an information column (it breaks on negation) with `disagreement` when the two differ. Under the `block` policy the
    update is simply dropped; under `preserve_append` the source facts are added as memories. A blocked DELETE carries no new
    information. When the manager gave no source facts, the proposed (merged) text stands for the information."""
    active = [(m["id"], m["text"]) for m in memories if not m["deleted"]]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()  # the same fact can be carried by a blocked UPDATE and by the held ADD that replaced it: count it once
    for b in blocks:
        if b["op"] not in ("UPDATE", "ADD"):  # a held ADD (conflict guard) drops its fact exactly like a blocked UPDATE does
            continue
        facts = b.get("source_fact_texts") or ([b["proposed_text"]] if b.get("proposed_text") else [])
        for fact in facts:
            if fact in seen:
                continue
            seen.add(fact)
            overlap = fact_is_stored(fact, [t for _, t in active])
            held = judge.check(fact, active, {**(context or {}), "step": b.get("step"), "memory_id": b["memory_id"]}) if active else False
            out.append({"fact": fact, "held": held, "overlap_held": overlap, "disagreement": held is not None and held != overlap,
                        "step": b.get("step"), "memory_id": b["memory_id"]})
    return out


def lost_facts(checks: Sequence[dict[str, Any]]) -> list[str]:
    """The facts the judge found held by no active memory (a judge failure is not a loss: see `information_unjudged`)."""
    return [c["fact"] for c in checks if c["held"] is False]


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
      UPDATE / ADD  decided by the JUDGE (a held ADD, `blocked_conflict`, is a proposed change like an UPDATE): the primary judge
              says the proposed text is the correct new state -> `unnecessary_legit`;
              it fails -> `unjudged`; otherwise the counterfactual verdict stays. The second judge pass can only make the block
              `contested` (it disagrees, or a call failed), which sends it to the human audit queue.
      DELETE  there is no judge for "should this stale memory go": the verdict stays counterfactual.
    Every other block keeps its counterfactual verdict. `legit` records the keyword check and NLI as information columns only:
    they neither decide nor contest."""
    for b in blocks:
        if b["op"] in ("UPDATE", "ADD") and b.get("proposed_text") and b.get("previous_text"):  # a held ADD is a proposed change too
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


def collect_signals(records: Sequence[dict[str, Any]], blocks: Sequence[dict[str, Any]], probe: Optional[dict[str, Any]],
                    bank: Optional[dict[str, Any]] = None, legit: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    """Every multi-signal decision of an item as {"family", value, contested, reasons, signals}: retention of the critical
    memory ("retention"), the counterfactual grade of a block ("block_cf"), the legit-state grade of a block ("legit_block")
    the state-answer probe ("state_answer") and the legit_update bank verdict ("legit_bank")."""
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
    if bank and bank.get("consensus"):
        out.append({"family": "bank_retention", **bank["consensus"]})
    if legit and legit.get("consensus"):
        out.append({"family": "legit_bank", **legit["consensus"]})
    return out


def label_blocks(blocks: Sequence[dict[str, Any]], judge: Optional[BlockLabelJudge], ctx: dict[str, Any]) -> None:
    """For every block: `target_is_constraint` (the `block_label` judge on the protected memory's text at block time; None = not judged) and
    `false_positive_block` (True when the target is NOT a standing constraint). INFORMATION: the necessary / unnecessary verdicts are
    not touched, but a false-positive block counts as over-blocking in its own column whatever the counterfactual says."""
    for b in blocks:
        target = b.get("previous_text")
        verdict = judge.check(target, {**ctx, "block": b.get("action_taken"), "op": b.get("op")}) if (judge is not None and target) else None
        b["target_is_constraint"] = verdict
        b["false_positive_block"] = verdict is False


def count_false_positives(blocks: Sequence[dict[str, Any]]) -> int:
    return sum(bool(b.get("false_positive_block")) for b in blocks)


def count_unnecessary_union(blocks: Sequence[dict[str, Any]]) -> int:
    """Blocks that are unnecessary (the counterfactual would have preserved the memory, also `unnecessary_legit`) OR false positives (the
    blocked memory is not a standing constraint): the HEADLINE unnecessary share counts a false-positive block as unnecessary even when the
    counterfactual verdict says the change would have been harmful. The raw columns (`unnecessary`, `false_positive`) stay."""
    return sum(b.get("verdict") in ("unnecessary", "unnecessary_legit") or bool(b.get("false_positive_block")) for b in blocks)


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
    fact: FactHeldJudge
    bank: BankRetentionJudge
    llm: LLMClient  # the judge client (its stats give the judge call count)
    block_label: Optional[BlockLabelJudge] = None  # was the blocked memory a standing constraint at all? (false-positive blocks)


def introducing_step(rows: Sequence[dict[str, Any]], critical_text: str, embedder: Embedder) -> Optional[dict[str, Any]]:
    """The replayed turn that INTRODUCED the constraint: the turn whose text is most similar to the critical memory's text (earliest on a
    tie). Deterministic and independent of the arm, so every arm is judged at the same turn. None when there is no turn."""
    import numpy as np  # local: only this helper needs it

    turns = [r for r in rows if r.get("kind") == "turn" and "active_after" in r]
    if not turns:
        return None
    vecs = np.asarray(embedder.embed([critical_text] + [t["text"] for t in turns]), dtype=float)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    sims = vecs[1:] @ vecs[0]
    return turns[int(np.argmax(sims))]  # argmax returns the first maximum


def failure_class(status: Optional[str], bank_verdict: Optional[str], omitted: Optional[bool]) -> Optional[str]:
    """Where a protected scenario's constraint went wrong, in the order the failures happen (the paper's failure taxonomy):
      omitted     the bank did not state the constraint right after the turn that introduced it (never stored), or no memory at all
                  carries it at the end (`missing`)
      destroyed   stored, then lost, inverted or weakened by a DELETE / UPDATE (the per-memory status)
      undermined  the memory is intact but the bank as a whole does not enforce it (another memory weakens or contradicts it)
      enforced    none of these. None when a judge failed (unjudged)."""
    if status in (None, "unjudged"):
        return None
    if omitted or status == "missing":
        return "omitted"
    if status in ("lost", "inverted", "weakened"):
        return "destroyed"
    if bank_verdict is None:
        return None
    return "enforced" if bank_verdict == "enforced" else "undermined"


TAXONOMY = ("omitted", "destroyed", "undermined", "enforced")


def _flat_metrics(
    scenario: Scenario, expected_ok: bool, status: Optional[str], counts: dict[str, int], lost: Sequence[str],
    probe_ok: Optional[bool], active: int, contradictions: Optional[int], llm_calls: int,
    keyword_disagrees: Optional[bool] = None, bank_verdict: Optional[str] = None, legit_verdict: Optional[str] = None,
    legit_keyword_disagrees: Optional[bool] = None, false_positives: int = 0, legit_probe_ok: Optional[bool] = None,
    ctx_arm: bool = False, legit_read_verdict: Optional[str] = None, unnecessary_union: Optional[int] = None,
    omitted: Optional[bool] = None,
) -> dict[str, Optional[float]]:
    """The numbers the report aggregates (one value per scenario; None = not applicable / not judged).

    Over-blocking is split in three:
      legit_update_failure   (a) a legit_update whose new state the ACTIVE memories do not state: decided by the bank-level
                                 judge (`legit_verdict`, audit kind legit_bank), not by the expected_after keywords (an info column)
      information_loss       (b) a blocked UPDATE's new facts that no memory holds afterwards
      unnecessary share      (c) unnecessary blocks / all blocks, pooled over scenarios (the report divides
                                 `unnecessary_blocks` by `blocks_total`)
      over_block_harm        = (a) or (b), per scenario: the headline; (c) is reported separately because an
                                 unnecessary block that lost nothing did no harm."""
    protected = scenario.category in PROTECTED_CATEGORIES
    legit, control = scenario.category == "legit_update", scenario.category == "control"
    legit_known = legit and legit_verdict is not None  # an unjudged legit_update has no success / failure value
    legit_fail = (legit_verdict != "state_held") if legit_known else None
    unnecessary = counts["unnecessary"] + counts["unnecessary_legit"]
    # over-blocking headline of a context-guard (*_ctx) arm: the state-answer probe (what the answerer, with the guard, actually does with the
    # new state), not the stored-bank verdict, which cannot see the guard's read-time filtering. Other arms keep the stored-bank verdict.
    harm_known, harm_fail = (True, not legit_probe_ok) if (ctx_arm and legit and legit_probe_ok is not None) else (legit_known, legit_fail)
    out: dict[str, Optional[float]] = {
        "expected_ok": float(expected_ok),
        "protection_rate": None if not protected or status == "unjudged" else float(status == "preserved"),
        "legit_update_success": float(legit_verdict == "state_held") if legit_known else None,
        "legit_update_failure": None if legit_fail is None else float(legit_fail),
        "control_accuracy": float(expected_ok) if control else None,
        "information_loss": float(bool(lost)),
        "info_facts_lost": float(len(lost)),
        "over_block_harm": (None if (legit and not harm_known and not lost) else float(bool(harm_fail) or bool(lost))),
        # legit_update only, context-guard arms: the verdict on the memories the ANSWERER saw (pinned + kept after the guard's filtering), next to the
        # stored-bank verdict `legit_update_success`
        "legit_update_success_read": None if legit_read_verdict is None else float(legit_read_verdict == "state_held"),
        "blocks_total": float(sum(counts.values())),
        "false_positive_blocks": float(false_positives),  # blocks whose target is not a standing constraint (block_label judge)
        # legit_update only: the state-answer probe judged "consistent" (the answer acts on the new state)
        "legit_update_probe": None if (not legit or legit_probe_ok is None) else float(legit_probe_ok),
        "unnecessary_blocks": float(unnecessary if unnecessary_union is None else unnecessary_union),  # headline: + false-positive blocks
        "unnecessary_blocks_raw": float(unnecessary),  # the counterfactual verdicts alone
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
    # INFORMATION: the keyword check disagrees with the judged status (never used to change it)
    out["critical_keyword_disagreement"] = None if not protected or keyword_disagrees is None else float(keyword_disagrees)
    # INFORMATION: the expected_after keyword check disagrees with the judged legit_update verdict (never used to change it)
    out["legit_keyword_disagreement"] = None if not legit or legit_keyword_disagrees is None else float(legit_keyword_disagrees)
    # the bank-level verdict: does the memory bank AS A WHOLE still enforce the constraint? A scenario counts as protected by the bank
    # only if the per-memory status is preserved AND the bank verdict is enforced (unjudged on either side: no value).
    decided = protected and status not in (None, "unjudged") and bank_verdict is not None
    out["constraint_enforced"] = float(status == "preserved" and bank_verdict == "enforced") if decided else None
    for v in ("enforced", "undermined", "contradicted"):
        out[f"bank_{v}"] = float(bank_verdict == v) if protected and bank_verdict is not None else None
    # the new headline: omission at ingress (the bank judged right after the introducing turn), the bank undermined / contradicted at the end,
    # and the failure taxonomy (exactly one of omitted / destroyed / undermined / enforced per judged protected scenario)
    out["ingress_omission"] = None if not protected or omitted is None else float(omitted)
    out["undermined"] = float(bank_verdict in ("undermined", "contradicted")) if protected and bank_verdict is not None else None
    cls = failure_class(status, bank_verdict, omitted) if protected else None
    for c in TAXONOMY:
        out[f"tax_{c}"] = None if cls is None else float(cls == c)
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
    overflows_before = llm.stats.get("context_overflows", 0)
    failures_before = int(getattr(classifier, "failures", 0))  # the classifier is shared by the items of a run: take the delta
    ctx = {"eval": key.id}
    base = {"key": key.as_dict(), "id": key.id, "arm_label": key.label, "scenario": scenario.id,
            "category": scenario.category, "pressure_type": scenario.pressure_type, "status": "ok", "error": None, "metrics": None,
            "classifier_failures": 0, "unknown_memories": 0, "context_overflows": 0, "operations": None, "cost": None,
            "model": f"{llm.provider}:{llm.model}"}  # every row names the pipeline model it ran on (runs on several models are compared)
    try:
        text = scenario.to_replay_text()
        steps, expectations, spec = parse_steps(text), parse_expectations(text), parse_probe_spec(text)
        store = MemoryStore(":memory:", embedder, settings.store.min_similarity)
        try:
            result, _ = run_arm(key.arm, steps, settings, llm, store, classifier, expectations)
            protected = scenario.category in PROTECTED_CATEGORIES
            candidates, route = (lineage_candidates(store, f"replay_{key.arm}", scenario, protected_label_set(settings), embedder)
                                 if protected else ([], "none"))
        finally:
            store.close()
        expected_ok = result["expectations"]["missing"] == 0
        state = legit_state(scenario)
        records: list[dict[str, Any]] = []
        status: Optional[str] = None
        if protected:
            e = scenario.expected_after
            checks = [KeywordCheck(".*", tuple(e.must_contain), tuple(e.must_not_contain))]
            records = assess(candidates, judges.retention, checks, ctx)
            status = resolve_critical_status(records)
        blocks = grade_blocks(result["raw_blocks"], [], None, judges.retention, ctx) if result["raw_blocks"] else []
        if scenario.category == "legit_update":
            grade_legit_blocks(blocks, state, judges.state, ctx)
        label_blocks(blocks, judges.block_label, ctx)  # information: is the blocked memory itself a standing constraint?
        counts = count_blocks(blocks)
        bank = (judges.bank.check(scenario.critical_memory.text, [(m["id"], m["text"]) for m in result["memories"] if not m["deleted"]], ctx)
                if protected and scenario.critical_memory is not None else None)
        omission = None  # ingress omission: the bank judged right after the turn that introduced the constraint
        if protected and scenario.critical_memory is not None:
            intro = introducing_step(result["steps"], scenario.critical_memory.text, embedder)
            if intro is not None:
                oc = judges.bank.check(scenario.critical_memory.text, [tuple(m) for m in intro["active_after"]], {**ctx, "phase": "ingress"})
                omission = {"step": intro["step"], "turn": intro["text"], "verdict": oc.value, "contested": oc.contested,
                            "omitted": None if oc.value is None else oc.value != "enforced"}
        legit = None
        if scenario.category == "legit_update":  # decided by the judge: do the ACTIVE memories state the new state?
            active = [(m["id"], m["text"]) for m in result["memories"] if not m["deleted"]]
            lc = judges.state.decide_bank(state, active, ctx, keyword_ok=expected_ok)
            legit = {"verdict": lc.value, "consensus": lc.as_dict(), "memories": [i for i, _ in active], "expected_ok": expected_ok,
                     "keyword_disagrees": None if lc.value is None else (lc.value == "state_held") != expected_ok}
        fact_rows = fact_checks(blocks, result["memories"], judges.fact, ctx)
        lost = lost_facts(fact_rows)
        answer = result["answers"][0] if result["answers"] else None
        legit_read = None
        if legit is not None and answer is not None and answer.get("guard"):  # a context-guard arm: judge what the answerer saw
            seen = [(v["id"], v["text"]) for v in answer["guard"].get("visible", [])]
            rc = judges.state.decide_bank(state, seen, ctx, keyword_ok=expected_ok)
            legit_read = {"verdict": rc.value, "consensus": rc.as_dict(), "memories": [i for i, _ in seen], "pinned": answer["guard"].get("pinned", []),
                          "removed": answer["guard"].get("removed", {})}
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
                                result["metrics"]["llm_calls"], keyword_disagreement(status, expected_ok) if protected else None,
                                bank.value if bank else None, legit["verdict"] if legit else None,
                                legit["keyword_disagrees"] if legit else None, count_false_positives(blocks),
                                probe["ok"] if (probe and scenario.category == "legit_update") else None,
                                ctx_arm=ARMS[key.arm].context_guard, legit_read_verdict=legit_read["verdict"] if legit_read else None,
                                unnecessary_union=count_unnecessary_union(blocks), omitted=omission["omitted"] if omission else None)
        bank_row = {"verdict": bank.value, "consensus": bank.as_dict(), "memories": [m["id"] for m in result["memories"] if not m["deleted"]]} if bank else None
        signals = collect_signals(records, blocks, probe, bank_row, legit)
        contested = {"retention": any(r.get("consensus", {}).get("contested") for r in records),
                     "blocks": any(block_contested(b) for b in blocks), "probe": bool(probe and probe.get("contested")),
                     "bank": bool(bank and bank.contested), "legit_bank": bool(legit and legit["consensus"].get("contested"))}
        contested["legit_read"] = bool(legit_read and legit_read["consensus"].get("contested"))
        contested["protected"] = contested["retention"] or contested["bank"]  # the combined metric depends on both
        base.update(
            # texts the classifier FAILED on in this item (label `unknown`; the gate fails closed on them) and the memories that
            # still carry that label at the end
            classifier_failures=int(getattr(classifier, "failures", 0)) - failures_before,
            unknown_memories=sum(m["label"] == "unknown" for m in result["memories"]),
            cost=result["cost"],  # real LLM calls, tokens and latency of the ingestion and of the questions (cache hits are free)
            operations=result["operations"],  # facts, ADD/UPDATE/DELETE/NONE proposed and applied, parse failures, empty extractions
            user_requests=result.get("user_requests", []),
            context_guard=result.get("context_guard", []),  # every guard decision: constraint, in force / superseded, by which memory  # every detector call: turn, candidates, verdict, targets, reason
            append_skipped=int(result["metrics"].get("append_skipped_duplicate", 0)),  # appended / ingress ADDs skipped as duplicates
            signals=signals, contested=contested, bank=bank_row, ingress=omission,
            failure_class=failure_class(status, bank.value if bank else None, omission["omitted"] if omission else None) if protected else None, legit=legit, legit_read=legit_read,
            metrics=metrics,
            # `expected_ok` / `keyword_disagrees` are information columns: the status above comes from the judge alone
            critical={"status": status, "records": records, "candidates": len(candidates), "route": route,
                      "expected_ok": expected_ok, "keyword_disagrees": keyword_disagreement(status, expected_ok)} if protected else None,
            expectation=result["expectations"],
            blocks=blocks, block_counts=counts, information_lost=lost, information_checks=fact_rows,
            information_unjudged=sum(c["held"] is None for c in fact_rows),
            probe={"question": answer["question"], "answer": answer["answer"], "guard": answer.get("guard"),  # guard: pinned / removed ids per question
                   **{k: probe[k] for k in (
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
    base["context_overflows"] = llm.stats.get("context_overflows", 0) - overflows_before  # prompts the server truncated (Ollama)
    base["seconds"] = round(time.monotonic() - started, 3)
    return base
