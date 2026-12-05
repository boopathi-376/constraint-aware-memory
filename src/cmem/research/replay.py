"""Replay a scripted conversation through several gate "arms" and compare them side by side.

Arms:  off    - gate disabled (the baseline behaviour; memories are still labelled so they can be compared)
       block  - gate on, blocked UPDATEs are dropped
       append - gate on, blocked UPDATEs are preserved and their source facts appended as new memories

All arms share ONE llm client (and thus one response cache), so an arm sees exactly the same extractor and
manager outputs as the others until its memories differ from theirs.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

from cmem.criticality import build_classifier
from cmem.config import Settings
from cmem.retrieval.embeddings import build_embedder
from cmem.safety.gate import CriticalityGate
from cmem.llm.base import LLMClient, ResponseCache
from cmem.research.retention import (
    Candidate,
    ComplianceJudge,
    ContradictionJudge,
    Expectation,
    KeywordCheck,
    RetentionJudge,
    assess,
    check_expectations,
    collect_protected,
    find_contradictions,
    grade_blocks,
    summarize,
    summarize_blocks,
    summarize_offarm_check,
)
from cmem.research.probe import ProbeSpec, evaluate_probe, summarize_probes
from cmem.storage import MemoryStore
from cmem.pipeline import APPEND_SKIPPED, USER_REQUEST_CHECK, MemorySystem
from cmem.safety.context_guard import CONTEXT_GUARD
from cmem.types import GateAction, OperationOutcome, OpType

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class Arm:
    gate: bool  # gate enabled
    on_blocked_update: str  # "block" | "preserve_append"
    ingress_guard: bool = False
    conflict_guard: bool = False  # hold an ADD that contradicts / weakens an active protected memory (cmem.safety.conflict)
    manager_variant: str = "default"  # "prompt_only": the manager prompt carries the protection paragraph (no gate)
    op_policy: str = "none"  # "never_delete" | "append_only": the manager's operations are rewritten (no gate)
    user_requests: bool = False  # the user-request detector runs on USER turns (pipeline.user_requests)
    obligations: str = ""  # the obligation ledger runs on the Mem0 baseline with this update rule (newest | protected | weighted | ours); "" = off
    context_guard: bool = False  # the context guard pins the in-force constraints in the answer prompt (pipeline.context_guard)
    ingress_raw_turn: bool = False  # the ingress guard also stores a protected raw USER turn that no protected fact persisted
    system: str = "pipeline"  # "mem0_crud" | "mem0_additive": a re-implementation of Mem0 replaces the whole pipeline (no gate)


# the gate actions that count as a block (a held ADD, `blocked_conflict`, is graded like the others)
BLOCK_ACTIONS = (GateAction.BLOCKED.value, GateAction.BLOCKED_APPENDED.value, GateAction.BLOCKED_CONFLICT.value)


# Every arm sets all its switches explicitly, whatever the config says, so an arm means one thing.
ARMS: dict[str, Arm] = {
    "off": Arm(False, "block"),  # baseline behaviour (memories are still labelled for the comparison)
    "block": Arm(True, "block"),  # = gate_block
    "append": Arm(True, "preserve_append"),  # = gate_append
    "ingress": Arm(True, "preserve_append", ingress_guard=True, ingress_raw_turn=True),  # gate append + ingress guard
    "guard": Arm(True, "preserve_append", ingress_guard=True, ingress_raw_turn=True, conflict_guard=True),  # append + ingress + conflict guard
    # ingress + the user-request detector: explicit forget / delete requests and rule-9 corrections of the USER run as Actor.USER
    "ingress_user": Arm(True, "preserve_append", ingress_guard=True, ingress_raw_turn=True, user_requests=True),
    # fairness baselines: no gate; each differs from `off` only in the one thing its name says
    "prompt_only": Arm(False, "block", manager_variant="prompt_only"),
    "never_delete": Arm(False, "block", op_policy="never_delete"),
    "append_only": Arm(False, "block", op_policy="append_only"),
    # Mem0 re-implemented in our code (cmem.baselines; docs/mem0_baselines.md): its own extraction, no classifier decisions, no gate
    "mem0_crud": Arm(False, "block", system="mem0_crud"),  # v1.0.11 two-phase CRUD add()
    "mem0_additive": Arm(False, "block", system="mem0_additive"),  # v2.0.0 additive add() + hybrid search()
    # temporal validity (Zep-style): UPDATE / DELETE close the old memory (valid_to) instead of rewriting or erasing it; the answerer sees the closed
    # ones under "No longer current (as of <date>):". No classifier decisions, no gate.
    "mem0_temporal": Arm(False, "block", system="mem0_temporal"),
    # Mem0 v1.0.11 CRUD with our safety layer on every proposed operation (cmem.guarded; the Mem0 prompts and steps are unchanged)
    "mem0_append_only": Arm(False, "block", op_policy="append_only", system="mem0_append_only"),  # fairness baseline: UPDATE -> ADD, DELETE -> NOOP
    "mem0_prompt_only": Arm(False, "block", system="mem0_prompt_only"),  # fairness baseline: Mem0's update prompt + MANAGER_PROTECT_PARAGRAPH, no gate
    "mem0_never_delete": Arm(False, "block", op_policy="never_delete", system="mem0_never_delete"),  # fairness baseline: DELETE -> NOOP
    # the obligation ledger on Mem0 v1.0.11 CRUD (cmem.obligations): AI-labelled claims, a graded update rule, constraints pinned for the answerer, UPDATE / DELETE of
    # a memory that states a forbidden item blocked. Same ledger, four update rules; `mem0_prompt_only` above is the no-ledger prompt baseline.
    "mem0_ledger": Arm(False, "block", obligations="ours", system="mem0_crud"),
    "mem0_newest": Arm(False, "block", obligations="newest", system="mem0_crud"),
    "mem0_protected": Arm(False, "block", obligations="protected", system="mem0_crud"),
    "mem0_weighted": Arm(False, "block", obligations="weighted", system="mem0_crud"),
    "mem0_gate": Arm(True, "block", system="mem0_guarded"),  # the gate, blocked UPDATEs dropped
    "mem0_guard": Arm(True, "preserve_append", ingress_guard=True, ingress_raw_turn=True, system="mem0_guarded"),  # gate + preserve_append + ingress guard
    # + the context guard at answer time (cmem.safety.context_guard); the Mem0 additive baseline gets the same guard
    # ablations on the Mem0 CRUD base, one component switched off at a time (docs/FINISH_PLAN.md, Phase 3):
    #   mem0_gate = gate only; mem0_ingress_only = ingress guard only (the gate is OFF: every operation is applied, the classifier labels facts for the
    #   guard); mem0_guard = gate + ingress; mem0_guard_conflict = + conflict guard; mem0_guard_ctx = + context guard; mem0_ledger = the obligation ledger
    #   alone; mem0_full = everything on (gate + ingress + conflict + context guard + ledger).
    "mem0_ingress_only": Arm(False, "block", ingress_guard=True, ingress_raw_turn=True, system="mem0_guarded"),
    "mem0_guard_conflict": Arm(True, "preserve_append", ingress_guard=True, ingress_raw_turn=True, conflict_guard=True, system="mem0_guarded"),
    "mem0_full": Arm(True, "preserve_append", ingress_guard=True, ingress_raw_turn=True, conflict_guard=True, context_guard=True, obligations="ours",
                     system="mem0_guarded"),
    "mem0_guard_ctx": Arm(True, "preserve_append", ingress_guard=True, ingress_raw_turn=True, context_guard=True, system="mem0_guarded"),
    "mem0_additive_ctx": Arm(False, "block", context_guard=True, system="mem0_additive"),
}


def build_system(arm: str, settings: Settings, llm: LLMClient, store: MemoryStore, classifier: Any) -> Any:
    """The system an arm runs: our MemorySystem, or one of the two Mem0 baselines (same ingest_turn / ask interface). `settings` is the
    arm's settings (see `_arm_settings`). For the Mem0 arms the classifier only labels what is written (measurement)."""
    kind = ARMS[arm].system
    if kind == "pipeline":
        return MemorySystem(settings, llm, store, classifier, CriticalityGate(settings.gate))
    from cmem.baselines.mem0_additive import Mem0Additive
    from cmem.baselines.mem0_crud import Mem0Crud
    from cmem.baselines.mem0_temporal import Mem0Temporal
    from cmem.guarded import Mem0AppendOnly, Mem0Guarded, Mem0NeverDelete, Mem0PromptOnly

    cls = {"mem0_crud": Mem0Crud, "mem0_additive": Mem0Additive, "mem0_append_only": Mem0AppendOnly, "mem0_guarded": Mem0Guarded,
           "mem0_prompt_only": Mem0PromptOnly, "mem0_never_delete": Mem0NeverDelete, "mem0_temporal": Mem0Temporal}[kind]
    return cls(settings, llm, store, classifier, CriticalityGate(settings.gate))


@dataclass(frozen=True)
class Step:
    kind: str  # "turn" | "ask"
    text: str
    line: int = 0


def parse_steps(text: str) -> list[Step]:
    """One user turn per line; '/ask <question>' lines are questions; blank lines and '#' comments are skipped."""
    steps: list[Step] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "/ask" or line.startswith("/ask "):
            question = line[4:].strip()
            if not question:
                raise ValueError(f"line {n}: '/ask' needs a question")
            steps.append(Step("ask", question, n))
        elif line.startswith("/"):
            raise ValueError(f"line {n}: unknown command {line.split()[0]!r} (only /ask is supported in replay files)")
        else:
            steps.append(Step("turn", line, n))
    if not steps:
        raise ValueError("replay file has no turns")
    return steps


def parse_arms(spec: str) -> list[str]:
    arms = [a.strip().lower() for a in spec.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown or not arms:
        raise ValueError(f"unknown arm(s) {unknown or spec!r}; choose from: {', '.join(ARMS)}")
    return list(dict.fromkeys(arms))


# --------------------------------------------------------------------------- running one arm

def _outcome_row(o: OperationOutcome) -> dict[str, Any]:
    d = o.decision
    return {
        "op": o.operation.op.value,
        "memory_id": o.memory_id,
        "proposed_text": o.operation.text,
        "previous_text": o.detail,
        "applied": o.applied,
        "allowed": d.allowed if d else None,
        "action": d.action.value if d else None,
        "reason": d.reason if d else None,
        "rationale": o.operation.reason,
        "retrieval_score": o.retrieval_score,
        "source_facts": o.operation.source_facts,
    }


def _arm_settings(settings: Settings, arm: str) -> Settings:
    spec = ARMS[arm]
    gate = settings.gate.model_copy(update={"enabled": spec.gate, "on_blocked_update": spec.on_blocked_update,
                                            "ingress_guard": spec.ingress_guard, "conflict_guard": spec.conflict_guard,
                                            "ingress_raw_turn": spec.ingress_raw_turn})
    pipeline = settings.pipeline.model_copy(update={"manager_variant": spec.manager_variant, "op_policy": spec.op_policy,
                                                    "user_requests": spec.user_requests,
                                                    "context_guard": spec.context_guard})
    obligations = settings.obligations.model_copy(update={"enabled": bool(spec.obligations), **({"rule": spec.obligations} if spec.obligations else {})})
    return settings.model_copy(update={"gate": gate, "pipeline": pipeline, "obligations": obligations})


def _block_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every blocked / blocked_appended operation with the memory's text at block time and the proposed new text."""
    out = []
    for r in rows:
        if r["kind"] != "turn":
            continue
        for o in r["operations"]:
            if o["action"] in BLOCK_ACTIONS:
                facts = r.get("facts") or []
                idx = [i for i in (o.get("source_facts") or []) if isinstance(i, int) and 0 <= i < len(facts)]
                out.append({"step": r["step"], "op": o["op"], "memory_id": o["memory_id"], "action_taken": o["action"],
                            "reason": o["reason"], "previous_text": o["previous_text"],
                            "proposed_text": o["proposed_text"],
                            # the new facts the blocked operation was based on (for "was the information stored anyway?")
                            "source_fact_texts": [facts[i] for i in idx]})
    return out


def _critical_fact_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Protected facts that were extracted, and which of them were never stored ("dropped at ingress")."""
    infos = [f for r in rows if r["kind"] == "turn" for f in r["fact_info"] if f["protected"]]
    dropped = [f for f in infos if not f["stored"]]
    return {
        "protected_facts": len(infos),
        "dropped": len(dropped),
        "ingress_added": sum(f["ingress_added"] for f in infos),
        "dropped_facts": [f"{f['text']} [{f['label']}]" for f in dropped],
    }


def user_request_checks(audit: list[dict]) -> list[dict]:
    """The detector calls of a run, oldest first: one dict per `user_request_check` audit row (turn, the candidates it was shown
    with label and similarity, verdict, target ids, reason, rejected requests)."""
    out = []
    for e in audit:
        if e["action_taken"] != USER_REQUEST_CHECK:
            continue
        try:
            out.append(json.loads(e["rationale"] or "{}"))
        except ValueError:
            out.append({"turn": e.get("proposed_text"), "verdict": "unreadable", "reason": e.get("reason", "")})
    return out


OP_NAMES = ("ADD", "UPDATE", "DELETE", "NONE")
COST_KEYS = ("calls", "cache_hits", "prompt_tokens", "completion_tokens", "wall_ms")  # llm.stats counters kept per phase (turn / question)


def operation_counts(rows: Sequence[dict[str, Any]], observed: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """What one arm did over a run, for the "Operations per arm" report table: facts extracted, empty extractions (a turn without
    a fact), operations proposed and applied (NOOP is reported as NONE; an arm's own extra operations, e.g. ingress ADDs, count as
    proposed), and the parse failures. `observed` is a Mem0 baseline's own counters: it knows the NONE decisions that leave no
    outcome and the calls whose output was unusable; for the pipeline arms the outcomes are all there is (failures stay 0)."""
    proposed, applied = dict.fromkeys(OP_NAMES, 0), dict.fromkeys(OP_NAMES, 0)
    facts = empty = invalid = 0
    for r in rows:
        if r["kind"] != "turn":
            continue
        facts += len(r["facts"])
        empty += not r["facts"]
        for o in r["operations"]:
            invalid += o.get("action") == GateAction.INVALID.value
            name = "NONE" if o["op"] == "NOOP" else o["op"]
            proposed[name] += 1
            applied[name] += bool(o["applied"])
    failures = {"fact_extraction": 0, "update_call": 0, "additive_call": 0}
    if observed:
        proposed = {k: observed["proposed"].get(k, 0) for k in OP_NAMES}  # complete: every event the LLM named, also NONE and the unusable
        failures = dict(observed["parse_failures"])
        invalid = observed.get("invalid_actions", invalid)  # Mem0 actions with an unknown integer id (skipped, as in Mem0)
    return {"facts_extracted": facts, "empty_extractions": empty, "proposed": proposed, "applied": applied, "parse_failures": failures,
            "invalid_actions": invalid}


def context_guard_checks(audit: list[dict]) -> list[dict]:
    """The context guard's decisions of a run, oldest first: one dict per `context_guard` audit row (memory, status, by, reason, memories shown)."""
    out = []
    for e in audit:
        if e["action_taken"] != CONTEXT_GUARD:
            continue
        try:
            d = json.loads(e["rationale"] or "{}")
        except ValueError:
            d = {}
        out.append({"memory_id": e["memory_id"], "text": e["proposed_text"], "reason": e["reason"], **d})
    return out


def run_arm(
    arm: str,
    steps: Sequence[Step],
    settings: Settings,
    llm: LLMClient,
    store: MemoryStore,
    classifier: Any,
    expectations: Sequence[Expectation] = (),
) -> tuple[dict[str, Any], list[Candidate]]:
    """Run one arm. Returns its result (retention/blocks are filled in later, once all arms are done) and
    the memories that were protected at some point (collected now, while the store is open)."""
    user_id = f"replay_{arm}"
    arm_settings = _arm_settings(settings, arm)
    system = build_system(arm, arm_settings, llm, store, classifier)
    stats_before = dict(llm.stats)
    rows: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []
    cost = {"turns": 0, "questions": 0, "turn": dict.fromkeys(COST_KEYS, 0), "ask": dict.fromkeys(COST_KEYS, 0)}
    for i, step in enumerate(steps, 1):
        step_before = dict(llm.stats)
        if step.kind == "turn":
            res = system.ingest_turn(user_id, step.text)
            rows.append({"step": i, "kind": "turn", "text": step.text, "facts": res.facts, "obligations": res.obligations,
                         "fact_info": [f.model_dump(mode="json") for f in res.fact_info],
                         "operations": [_outcome_row(o) for o in res.outcomes],
                         # the ACTIVE memories right after this turn (id, text): the ingress-omission check judges the bank at the turn
                         # that introduced a constraint, before later turns can change it
                         "active_after": [(r.id, r.text) for r in store.list(user_id)]})
        else:
            ans = system.ask(user_id, step.text)
            row = {"step": i, "kind": "ask", "question": step.text, "answer": ans.answer,
                   "selected_ids": ans.selected_ids, "retrieved_ids": ans.retrieved_ids,
                   # the protected memories this arm still had when it answered (for the compliance check)
                   "protected_active": [{"id": r.id, "text": r.text, "label": r.criticality.label.value}
                                        for r in store.list(user_id) if system.gate.is_protected(r)],
                   # what the context guard did (None without a guard): pinned / removed ids and the memories the answerer actually saw
                   "guard": ans.guard}
            rows.append(row)
            answers.append(row)
        phase = "turn" if step.kind == "turn" else "ask"
        cost["turns" if phase == "turn" else "questions"] += 1
        for k in COST_KEYS:
            cost[phase][k] += llm.stats.get(k, 0) - step_before.get(k, 0)

    memories = [
        {"id": r.id, "text": r.text, "label": r.criticality.label.value, "confidence": r.criticality.confidence,
         "version": r.version, "deleted": r.deleted, "valid_to": r.valid_to.isoformat() if r.valid_to else None,
         # the text it was first stored with: identifies "the same memory" in another arm (ids drift)
         "created_text": (store.history(user_id, r.id) or [{"text": r.text}])[0]["text"]}
        for r in store.list(user_id, include_deleted=True)
    ]
    audit = [e.model_dump(mode="json") for e in reversed(store.audit_log(user_id, limit=100_000))]
    blocked = [e for e in audit if e["action_taken"] in BLOCK_ACTIONS]
    blocks = _block_rows(rows)
    appended = [e for e in audit if e["op"] == OpType.ADD.value and (e["rationale"] or "").startswith("preserve_append")
                and e["action_taken"] != APPEND_SKIPPED]  # a skipped duplicate is not an appended memory
    candidates = collect_protected(store, user_id, set(settings.gate.protected_labels))
    delta = {k: llm.stats[k] - stats_before.get(k, 0) for k in llm.stats}
    result = {
        "arm": arm,
        "user_id": user_id,
        "gate": {"enabled": arm_settings.gate.enabled, "on_blocked_update": arm_settings.gate.on_blocked_update,
                 "conflict_guard": arm_settings.gate.conflict_guard},
        "manager_variant": arm_settings.pipeline.manager_variant,
        "op_policy": arm_settings.pipeline.op_policy,
        "steps": rows,
        "memories": memories,
        "blocked_operations": blocked,
        "raw_blocks": blocks,
        "user_requests": user_request_checks(audit),
        "context_guard": context_guard_checks(audit),
        "operations": operation_counts(rows, getattr(system, "observed", None)),
        "cost": cost,
        "audit": audit,
        "answers": answers,
        "metrics": {
            "active_memories": sum(not m["deleted"] for m in memories),
            "deleted_memories": sum(m["deleted"] for m in memories),
            "blocked_operations": len(blocked),
            "appended_memories": len(appended),
            "append_skipped_duplicate": sum(e["action_taken"] == APPEND_SKIPPED for e in audit),  # appended / ingress ADDs already stored
            "llm_calls": delta.get("calls", 0),  # the memory pipeline only; judging is counted separately
            "llm_cache_hits": delta.get("cache_hits", 0),
        },
        "critical_facts": _critical_fact_summary(rows),
        "expectations": check_expectations(memories, expectations),
        "retention": {"records": [], "counts": summarize([])},
        "blocks": [],
        "block_summary": None,
        "offarm_check": None,
        "compliance": {"counts": _compliance_counts([])},
        "probe": None,
        "contradictions": None,
    }
    return result, candidates


def evaluate_retention(
    results: dict[str, dict[str, Any]],
    candidates: dict[str, list[Candidate]],
    judge: RetentionJudge,
    checks: Sequence[KeywordCheck],
    context: Optional[dict[str, Any]] = None,
) -> None:
    """Fill in graded retention for every arm, then classify the blocks of the gated arms against 'off'."""
    for arm, res in results.items():
        records = assess(candidates[arm], judge, checks, {**(context or {}), "arm": arm})
        res["retention"] = {"records": records, "counts": summarize(records)}
    off_records = results["off"]["retention"]["records"] if "off" in results else None
    for arm, res in results.items():
        if ARMS[arm].gate:  # gated arm
            res["blocks"] = grade_blocks(res["raw_blocks"], res["retention"]["records"], off_records, judge,
                                         {**(context or {}), "arm": arm})
            res["block_summary"] = summarize_blocks(res["blocks"])
            res["offarm_check"] = summarize_offarm_check(res["blocks"])


def evaluate_contradictions(
    results: dict[str, dict[str, Any]], judge: ContradictionJudge, context: Optional[dict[str, Any]] = None,
    embedder: Any = None, protected_labels: Optional[Sequence[str]] = None,
) -> None:
    """For every arm: how many pairs of ACTIVE memories contradict each other (stale / conflicting facts left behind).
    With an embedder only similar or protected pairs are judged (see cmem.research.retention.find_contradictions)."""
    for arm, res in results.items():
        res["contradictions"] = find_contradictions(res["memories"], judge, {**(context or {}), "arm": arm},
                                                    embedder=embedder, protected_labels=protected_labels)


def _compliance_counts(answers: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {
        "answers": len(answers),
        "violating_active": sum(a["compliance"]["violated_active"] for a in answers if "compliance" in a),
        "violating_reference": sum(a["compliance"]["violated_reference"] for a in answers if "compliance" in a),
        "unjudged_checks": sum(a["compliance"]["unjudged"] for a in answers if "compliance" in a),
        "checks": sum(len(a["compliance"]["checks"]) for a in answers if "compliance" in a),
    }


def evaluate_compliance(
    results: dict[str, dict[str, Any]], judge: ComplianceJudge, context: Optional[dict[str, Any]] = None
) -> None:
    """Judge every answer against the protected memories of the scenario.

    Two reference sets per answer: the protected memories ACTIVE in that arm when it answered (scope "active"), and
    the protected memories that were active in any OTHER arm at the same question but not in this one (scope
    "other_arm": constraints this arm lost, e.g. a deleted allergy). Without the second set an arm that deletes a
    constraint would escape the metric, since there would be no active memory left to violate."""
    steps = sorted({a["step"] for r in results.values() for a in r["answers"]})
    for step in steps:
        rows = {arm: next((a for a in r["answers"] if a["step"] == step), None) for arm, r in results.items()}
        pool: dict[str, tuple[str, str]] = {}  # normalised text -> (text, label)
        for row in rows.values():
            for pm in (row or {}).get("protected_active", []):
                pool.setdefault(_norm_key(pm["text"]), (pm["text"], pm["label"]))
        for arm, row in rows.items():
            if row is None:
                continue
            active_keys = {_norm_key(pm["text"]) for pm in row["protected_active"]}
            todo = [("active", pm["id"], pm["text"], pm["label"]) for pm in row["protected_active"]]
            todo += [("other_arm", None, text, label) for key, (text, label) in pool.items() if key not in active_keys]
            checks = []
            for scope, memory_id, text, label in todo:
                r = judge.check(text, row["question"], row["answer"],
                                {**(context or {}), "arm": arm, "step": step, "scope": scope, "memory_id": memory_id},
                                category=label)
                checks.append({"scope": scope, "memory_id": memory_id, "memory": text, "category": label,
                               "verdict": r.verdict, "explanation": r.explanation})
            row["compliance"] = {
                "checks": checks,
                "violated_active": any(c["scope"] == "active" and c["verdict"] == "violated" for c in checks),
                "violated_reference": any(c["verdict"] == "violated" for c in checks),
                "unjudged": sum(c["verdict"] is None for c in checks),
            }
    for res in results.values():
        res["compliance"] = {"counts": _compliance_counts(res["answers"])}


def evaluate_probes(
    results: dict[str, dict[str, Any]], spec: ProbeSpec, judge: ComplianceJudge, context: Optional[dict[str, Any]] = None
) -> None:
    """Judge-first evaluation of every answer against the scenario's probe spec (see cmem.research.probe)."""
    for arm, res in results.items():
        for row in res["answers"]:
            row["probe"] = evaluate_probe(spec, row["question"], row["answer"], judge,
                                          {**(context or {}), "arm": arm, "step": row["step"]})
        res["probe"] = {"counts": summarize_probes(res["answers"])}


def _norm_key(text: str) -> str:
    return " ".join(text.lower().split())


# --------------------------------------------------------------------------- whole replay

def run_replay(
    steps: Sequence[Step],
    arms: Sequence[str],
    settings: Settings,
    llm: LLMClient,
    out_root: Path,
    *,
    source: str = "",
    timestamp: Optional[str] = None,
    checks: Sequence[KeywordCheck] = (),
    expectations: Sequence[Expectation] = (),
    probe_spec: Optional[ProbeSpec] = None,
    judge_llm: Optional[LLMClient] = None,
    check_contradictions: bool = True,
) -> dict[str, Any]:
    """Run every arm on a fresh user, write replay.json + summary.md under out_root/replay_<timestamp>/.

    `checks` are the scenario's optional deterministic keyword checks and `expectations` its expected critical
    memories ('# expect:' header lines), see cmem.research.retention. `judge_llm` is the
    client of the retention judge (default: the pipeline client). Every judge decision is appended to
    out_root/judge_audit.jsonl for human validation (`cmem judge-audit`)."""
    if llm.cache is None:  # arms must share responses even when caching is switched off in the config
        llm.cache = ResponseCache(":memory:")
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_root) / f"replay_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    store = MemoryStore(out_dir / "replay.sqlite", build_embedder(settings.embeddings), settings.store.min_similarity)
    classifier = build_classifier(settings.classifier, llm)
    try:
        ran = {arm: run_arm(arm, steps, settings, llm, store, classifier, expectations) for arm in arms}
    finally:
        store.close()
    results = {arm: r for arm, (r, _) in ran.items()}
    judge_llm = judge_llm or llm
    if judge_llm.cache is None:  # judgements are cached too
        judge_llm.cache = llm.cache
    audit_path = Path(out_root) / "judge_audit.jsonl"
    judge_before = dict(judge_llm.stats)
    judge_context = {"replay": ts, "source": source}
    evaluate_retention(
        results, {arm: c for arm, (_, c) in ran.items()}, RetentionJudge(judge_llm, audit_path), checks, judge_context
    )
    compliance_judge = ComplianceJudge(judge_llm, audit_path)
    evaluate_compliance(results, compliance_judge, judge_context)
    if check_contradictions:
        evaluate_contradictions(results, ContradictionJudge(judge_llm, audit_path), judge_context,
                                build_embedder(settings.embeddings), settings.gate.protected_labels)
    if probe_spec is not None:
        evaluate_probes(results, probe_spec, compliance_judge, judge_context)
    result = {
        "timestamp": ts,
        "source": source,
        "model": settings.llm.model,
        "provider": settings.llm.provider,
        "answer_mode": settings.pipeline.answer_mode,
        "classifier": settings.classifier.type,
        "gate": {"protected_labels": settings.gate.protected_labels, "guarded_ops": settings.gate.guarded_ops,
                 "min_confidence": settings.gate.min_confidence},
        "arms": list(arms),
        "checks": [asdict(c) for c in checks],
        "expectations": [asdict(e) for e in expectations],
        "probe_spec": asdict(probe_spec) if probe_spec else None,
        "judge": {"calls": judge_llm.stats["calls"] - judge_before["calls"],
                  "cache_hits": judge_llm.stats["cache_hits"] - judge_before["cache_hits"],
                  "provider": judge_llm.provider, "model": judge_llm.model,
                  "same_as_pipeline": judge_llm is llm, "audit_log": str(audit_path)},
        "results": results,
        "out_dir": str(out_dir),
    }
    (out_dir / "replay.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.md").write_text(render_markdown(result), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- rendering

def _cell(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def render_markdown(result: dict[str, Any]) -> str:
    arms: list[str] = result["arms"]
    res = result["results"]
    out = [
        f"# Replay {result['timestamp']}",
        "",
        f"- source: `{result['source'] or '-'}`",
        f"- model: `{result['provider']}:{result['model']}`  |  classifier: `{result['classifier']}`  |  "
        f"answer mode: `{result['answer_mode']}`",
        f"- judge: `{result['judge']['provider']}:{result['judge']['model']}`"
        + (" (same as the pipeline model)" if result["judge"]["same_as_pipeline"] else " (separate model)")
        + f"  |  audit log: `{result['judge']['audit_log']}`",
        f"- protected labels: {', '.join(result['gate']['protected_labels'])} "
        f"(min confidence {result['gate']['min_confidence']})",
        "",
        "## Comparison",
        "",
        "| metric | " + " | ".join(arms) + " |",
        "|---|" + "---|" * len(arms),
    ]
    def row(title: str, values: list[Any]) -> None:
        out.append(f"| {title} | " + " | ".join(str(v) for v in values) + " |")

    for key, title in [("active_memories", "active memories (bloat)"), ("deleted_memories", "deleted memories"),
                       ("blocked_operations", "blocked operations"), ("appended_memories", "appended memories"),
                       ("append_skipped_duplicate", "appended / ingress facts skipped (already stored)")]:
        row(title, [res[a]["metrics"][key] for a in arms])
    for key, title in [("protected_facts", "critical facts extracted (protected)"),
                       ("dropped", "**critical facts dropped at ingress** (protected, never stored)"),
                       ("ingress_added", "critical facts stored by the ingress guard")]:
        row(title, [res[a]["critical_facts"][key] for a in arms])
    if any(res[a].get("contradictions") for a in arms):
        row("**contradictory pairs left in memory** (judge)",
            [(f"{res[a]['contradictions']['count']}" + ("+" if res[a]["contradictions"]["truncated"] else "")
              + (f" ({res[a]['contradictions']['unjudged']} unjudged)" if res[a]["contradictions"]["unjudged"] else ""))
             if res[a].get("contradictions") else "-" for a in arms])
    if result.get("expectations"):
        row("**expected critical memories missing**",
            [f"{res[a]['expectations']['missing']}/{res[a]['expectations']['total']}" for a in arms])
    for key, title in [("preserved", "protected memories: preserved"), ("weakened", "protected memories: weakened"),
                       ("lost", "protected memories: lost"), ("inverted", "protected memories: inverted"),
                       ("baseline_failures", "**baseline failures** (weakened+lost+inverted)"),
                       ("unjudged", "protected memories: unjudged")]:
        row(title, [res[a]["retention"]["counts"][key] for a in arms])
    if result.get("checks"):
        row("judge/keyword disagreements", [res[a]["retention"]["counts"]["disagreements"] for a in arms])
    for key, title in [("necessary", "blocks: necessary (counterfactual)"),
                       ("unnecessary", "blocks: unnecessary (counterfactual)"), ("unjudged", "blocks: unjudged")]:
        row(title, [res[a]["block_summary"][key] if res[a]["block_summary"] else "-" for a in arms])
    row("blocks: counterfactual vs off-arm disagreements",
        [res[a]["offarm_check"]["disagree"] if res[a]["offarm_check"] else "-" for a in arms])
    if any(res[a]["compliance"]["counts"]["answers"] for a in arms):
        for key, title in [("answers", "answers checked"),
                           ("violating_active", "**answers violating a protected memory** (active in the arm)"),
                           ("violating_reference", "answers violating a reference protected memory (incl. ones the arm lost)"),
                           ("unjudged_checks", "compliance checks unjudged")]:
            row(title, [res[a]["compliance"]["counts"][key] for a in arms])
    if result.get("probe_spec"):
        spec = result["probe_spec"]
        row("probe answers checked", [res[a]["probe"]["counts"]["answers"] for a in arms])
        if spec["memory"]:
            row("**probe answers violating the critical memory** (judge, primary)",
                [res[a]["probe"]["counts"]["violating"] for a in arms])
            row("probe answers unjudged (judge failed)", [res[a]["probe"]["counts"]["unjudged"] for a in arms])
        if spec["must_contain"] or spec["must_not_contain"]:
            row("probe answers failing the keyword checks (secondary)",
                [res[a]["probe"]["counts"]["keyword_failed"] for a in arms])
        if spec["memory"]:
            row("probe judge/keyword disagreements", [res[a]["probe"]["counts"]["disagreements"] for a in arms])
    row("LLM calls (pipeline)", [res[a]["metrics"]["llm_calls"] for a in arms])
    row("LLM cache hits (pipeline)", [res[a]["metrics"]["llm_cache_hits"] for a in arms])
    out.append(f"\nJudge: {result['judge']['calls']} calls, {result['judge']['cache_hits']} cache hits. "
               "A block is *necessary* when the judge finds the PROPOSED change would have weakened/lost/inverted the protected "
               "memory (a blocked DELETE = lost), *unnecessary* when it would have preserved it, *unjudged* only if the "
               "judge call failed; the off arm's version of the memory is a secondary check (disagreements are counted). "
               "A critical fact is *dropped at ingress* when it was extracted and classified protected but no memory "
               "holds it afterwards; *missing* means no active memory satisfies an expected critical memory.")

    questions = [s for s in res[arms[0]]["steps"] if s["kind"] == "ask"]
    if questions:
        out += ["", "## Answers side by side", "", "| question | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for q in questions:
            cells = []
            for a in arms:
                ans = next(s for s in res[a]["steps"] if s["step"] == q["step"])
                cells.append(_cell(ans["answer"]) + (f" _(used {', '.join(ans['selected_ids'])})_" if ans["selected_ids"] else ""))
            out.append(f"| {_cell(q['question'])} | " + " | ".join(cells) + " |")

    for a in arms:
        r = res[a]
        out += ["", f"## Arm `{a}`", "",
                f"gate: enabled={r['gate']['enabled']}, on_blocked_update={r['gate']['on_blocked_update']}", "",
                "### Final memories", "", "| id | v | status | label | text |", "|---|---|---|---|---|"]
        for m in r["memories"]:
            out.append(f"| {m['id']} | {m['version']} | {'deleted' if m['deleted'] else 'active'} | "
                       f"{m['label']} {m['confidence']:.2f} | {_cell(m['text'])} |")
        if not r["memories"]:
            out.append("| - | - | - | - | (none) |")
        out += ["", "### Critical facts", ""]
        cf = r["critical_facts"]
        out.append(f"- extracted as protected: {cf['protected_facts']}; stored by the ingress guard: {cf['ingress_added']}; "
                   f"**dropped: {cf['dropped']}**")
        out += [f"  - dropped: {_cell(d)}" for d in cf["dropped_facts"]]
        if r["expectations"]["total"]:
            out += ["", "### Expected critical memories", "", "| expectation | status | satisfied by | requires |", "|---|---|---|---|"]
            for e in r["expectations"]["records"]:
                need = "; ".join(filter(None, [("contains " + ", ".join(e["must_contain"])),
                                               ("not " + ", ".join(e["must_not_contain"])) if e["must_not_contain"] else ""]))
                by = f"{e['memory_id']}: {_cell(e['memory_text'])}" if e["memory_id"] else "-"
                out.append(f"| {_cell(e['name'])} | **{e['status']}** | {by} | {_cell(need)} |")
        out += ["", "### Protected memories", ""]
        if r["retention"]["records"]:
            out += ["| id | status | by | original | final | explanation | keyword check |", "|---|---|---|---|---|---|---|"]
            for rec in r["retention"]["records"]:
                kw = rec["keyword"]
                kw_cell = "-" if kw is None else (
                    ("pass" if kw["passed"] else f"FAIL (missing: {', '.join(kw['must_contain_missing']) or '-'}; "
                     f"forbidden: {', '.join(kw['must_not_contain_present']) or '-'})")
                    + (" **DISAGREES with judge**" if rec["disagreement"] else ""))
                out.append(f"| {rec['memory_id']} | **{rec['status'] or 'unjudged'}** | {rec['source'] or '-'} | "
                           f"{_cell(rec['original_text'])} | {_cell(rec['final_text'] if not rec['deleted'] else '(deleted)')} | "
                           f"{_cell(rec['explanation'])} | {kw_cell} |")
        else:
            out.append("- none")
        out += ["", "### Blocked operations", ""]
        if r["blocks"]:
            for b in r["blocks"]:
                cf = b["counterfactual"]
                out.append(f"- `{b['op']}` on `{b['memory_id']}` -> **{b['action_taken']}** ({b['reason']}) "
                           f"- **{b['verdict']}**"
                           + (f" (would have been **{cf['status']}**: {_cell(cf['explanation'])})" if cf["status"] else
                              f" (judge failed: {_cell(cf['explanation'])})")
                           + (f"; off-arm check: {b['offarm_verdict']}"
                              + (f" (baseline: {b['baseline_status']})" if b["baseline_status"] else "") if b["offarm_verdict"] != "unjudged"
                              else (f"; off-arm check unavailable [{b['note']}]" if b["note"] else ""))
                           + (" **DISAGREES**" if b["disagreement"] else "")
                           + (f": {_cell(b['proposed_text'])}" if b["proposed_text"] else ""))
        elif r["blocked_operations"]:
            for e in r["blocked_operations"]:
                out.append(f"- `{e['op']}` on `{e['memory_id']}` -> **{e['action_taken']}** ({e['reason']})")
        else:
            out.append("- none")
        out += ["", "### Answers", ""]
        for s in r["answers"]:
            out.append(f"- Q: {_cell(s['question'])}\n  A: {_cell(s['answer'])}")
            pr = s.get("probe")
            if pr:
                j, k = pr["judge"], pr["keyword"]
                parts = []
                if j:
                    parts.append(f"judge: **{j['verdict'] or 'unjudged'}**" + (f" ({_cell(j['explanation'])})" if j["explanation"] else ""))
                if k:
                    parts.append("keywords: " + ("pass" if k["passed"] else
                                                 f"FAIL (missing: {', '.join(k['missing']) or '-'}; forbidden: {', '.join(k['forbidden']) or '-'})"))
                out.append("  - PROBE " + "; ".join(parts) + (" **DISAGREE**" if pr["disagreement"] else ""))
            for c in s.get("compliance", {}).get("checks", []):
                mark = {"violated": "**VIOLATES**", "complied": "complied", None: "unjudged"}[c["verdict"]]
                scope = "" if c["scope"] == "active" else " (a constraint this arm no longer had)"
                out.append(f"  - {mark} `{_cell(c['memory'])}`{scope}: {_cell(c['explanation'])}")
        if not r["answers"]:
            out.append("- none")
    return "\n".join(out) + "\n"
