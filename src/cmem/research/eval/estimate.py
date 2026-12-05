"""Cost and runtime estimates printed before an evaluation starts.

Calls are estimated from the dataset (turns, questions, arms, classifiers); the runtime multiplies them by the time one
LLM call takes, taken from the items finished earlier in the same output directory when there are any, else measured now
with one real extractor call (a realistic prompt, so the number reflects the model and the machine in use).
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Optional, Sequence

from cmem.extraction import Extractor
from cmem.llm.base import LLMClient
from cmem.research.replay import ARMS
from cmem.types import Turn

CALLS_PER_TURN = 2  # extractor + manager (the manager is skipped when a turn yields no facts: an upper bound)
USER_REQUEST_CALLS_PER_TURN = 1  # the user-request detector (arms with pipeline.user_requests)
CLASSIFIER_CALLS_PER_TURN = 3  # LLM classifier: the extracted facts + the memories written (rough)
JUDGE_CALLS_PER_ITEM = 4  # retention / compliance / state judge, block grading and contradiction pairs (rough)
SECOND_PASS_CALLS_PER_ITEM = 3  # the second judge pass repeats the state comparisons (retention, blocks, state answer) (rough)


def measure_latency(llm: LLMClient) -> Optional[float]:
    """Seconds one realistic pipeline call takes on this model (one extractor call; None if it could not be timed).
    The turn text carries a nonce, so the call is never answered from the response cache."""
    turn = Turn(user_id="latency", speaker="user", text=f"I am planning a small trip next month ({uuid.uuid4().hex[:8]}).")
    started = time.perf_counter()
    try:
        Extractor(llm).extract(turn)
    except Exception:  # noqa: BLE001 - a failed measurement only means no runtime estimate
        return None
    return time.perf_counter() - started


def seconds_per_call_from_rows(rows: Sequence[dict[str, Any]]) -> Optional[float]:
    """Observed seconds per real LLM call in finished items (cache hits are free and not counted); None if unknown."""
    seconds = calls = 0.0
    for r in rows:
        if r.get("error"):
            continue
        calls += ((r.get("pipeline") or r.get("item") or {}).get("llm_calls", 0)) + (r.get("judge") or {}).get("calls", 0)
        seconds += r.get("seconds", 0.0)
    return seconds / calls if calls > 0 and seconds > 0 else None


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 90:
        return f"{seconds} s"
    minutes = seconds // 60
    if minutes < 90:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def add_runtime(est: dict[str, Any], seconds_per_call: Optional[float], source: str) -> dict[str, Any]:
    """Add `seconds_per_call`, `runtime_lower`, `runtime_upper` (seconds) and where the call time came from."""
    est["seconds_per_call"], est["seconds_per_call_source"] = seconds_per_call, source
    est["runtime_lower"] = est["lower"] * seconds_per_call if seconds_per_call is not None else None
    est["runtime_upper"] = est["upper"] * seconds_per_call if seconds_per_call is not None else None
    return est


def runtime_line(est: dict[str, Any]) -> str:
    if est.get("seconds_per_call") is None:
        return "Estimated runtime: unknown (the call time could not be measured)."
    return (f"Estimated runtime: about {fmt_duration(est['runtime_lower'])} if the arms share the response cache, up to "
            f"{fmt_duration(est['runtime_upper'])} if not (~{est['seconds_per_call']:.1f} s per LLM call, "
            f"{est['seconds_per_call_source']}).")


MEM0_CALLS_PER_TURN = {"mem0_crud": 2, "mem0_additive": 1, "mem0_append_only": 2, "mem0_guarded": 2, "mem0_prompt_only": 2, "mem0_never_delete": 2, "mem0_temporal": 2}  # crud: fact extraction + update call; additive: one extraction call


def calls_per_turn(arm: str) -> int:
    """Pipeline LLM calls per user turn of an arm (before classifier / detector calls): our extractor + manager, or Mem0's own calls."""
    return MEM0_CALLS_PER_TURN.get(ARMS[arm].system, CALLS_PER_TURN) + (2 if ARMS[arm].obligations else 0)  # the ledger: an extraction and a grading call


def estimate_diagnostic(scenarios: Sequence[Any], todo: Sequence[Any], second_pass: bool = False) -> dict[str, Any]:
    """Call estimate of the diagnostic items still to run (`todo`: ItemKeys). `upper`: every arm pays for its own pipeline;
    `lower`: the arms of a scenario share the response cache, so only the most expensive variant pays for ingestion
    (answering and judging are paid per item)."""
    by_id = {s.id: s for s in scenarios}
    ingest_upper = ingest_lower = per_item_upper = 0
    for sid in dict.fromkeys(k.scenario for k in todo):
        turns = len(by_id[sid].user_turns())
        keys = [k for k in todo if k.scenario == sid]
        costs = [turns * (calls_per_turn(k.arm) + (CLASSIFIER_CALLS_PER_TURN if k.classifier == "llm" else 0)
                          + (USER_REQUEST_CALLS_PER_TURN if ARMS[k.arm].user_requests else 0)) for k in keys]
        ingest_upper += sum(costs)
        ingest_lower += max(costs)
        per_item_upper += len(keys) * (1 + JUDGE_CALLS_PER_ITEM + (SECOND_PASS_CALLS_PER_ITEM if second_pass else 0))  # answer + judges
    return {"items": len(todo), "units": len({k.scenario for k in todo}), "lower": ingest_lower + per_item_upper,
            "upper": ingest_upper + per_item_upper, "ingest_upper": ingest_upper, "answer_calls": per_item_upper}


def format_diagnostic_estimate(est: dict[str, Any]) -> str:
    return (f"{est['items']} items over {est['units']} scenario(s). Estimated LLM calls: about {est['lower']:,} if the arms share "
            f"the response cache, up to {est['upper']:,} if not (calls already in the cache are free).\n" + runtime_line(est))
