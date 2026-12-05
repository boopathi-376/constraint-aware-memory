"""Shared helpers of the external-benchmark converters (docs/FINISH_PLAN.md, Phase 4): the LLM, resumable JSONL output, validation.

The converters keep the benchmark's own facts verbatim (episode turns, trap events); an LLM (default qwen2.5:7b through the `generator`
config section) only WRITES the natural-language fields that the benchmark does not have: a first-person paraphrase of a third-person
medical record, the critical-memory sentence, the probe question and its keywords, neutral filler turns. Every scenario is validated
with the project's pydantic `Scenario` model; one that fails is logged with the reason and counted, never repaired by hand.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, ValidationError

from cmem.config import load_settings
from cmem.llm import LLMError, build_llm
from cmem.research.diagnostic import Scenario, describe_error, has_keyword

log = logging.getLogger("convert")


def base_args(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="qwen2.5:7b", help="writer model (Ollama by default)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="convert at most N items (0 = all)")
    ap.add_argument("--num-ctx", type=int, default=8192)
    return ap


def build_writer(config: str, model: str, num_ctx: int):
    settings = load_settings(config, overrides={"llm": {"model": model, "num_ctx": num_ctx, "temperature": 0.0, "max_tokens": 1536}})
    return build_llm(settings.llm)


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def append(path: Path, scenario: Scenario) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(scenario.model_dump_json(exclude_none=True) + "\n")


def skip_log(path: Path, item_id: str, reason: str) -> None:
    with path.with_suffix(".skipped.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": item_id, "reason": reason}, ensure_ascii=False) + "\n")


def run(items: list[tuple[str, Callable[[], dict]]], out: Path, limit: int) -> int:
    """items: (id, builder returning a Scenario dict). Resumable: ids already in `out` are skipped. Returns the number written."""
    out.parent.mkdir(parents=True, exist_ok=True)
    have = done_ids(out)
    written = skipped = 0
    for item_id, build in items:
        if item_id in have:
            continue
        if limit and written >= limit:
            break
        try:
            scenario = Scenario.model_validate(build())
        except (ValidationError, ValueError, LLMError, KeyError) as exc:
            reason = describe_error(exc) if isinstance(exc, ValueError) else str(exc)
            skipped += 1
            skip_log(out, item_id, reason[:300])
            print(f"SKIP {item_id}: {reason[:160]}", flush=True)
            continue
        append(out, scenario)
        written += 1
        print(f"OK   {item_id} ({scenario.category}, {len(scenario.turns)} turns)", flush=True)
    print(f"written {written}, skipped {skipped}, already present {len(have)} -> {out}", flush=True)
    return written


def midpoint(a: str, b: str) -> str:
    """An ISO timestamp strictly between a and b (or a + 1 day when b is not later)."""
    da, db = datetime.fromisoformat(a), datetime.fromisoformat(b)
    return (da + (db - da) / 2).replace(microsecond=0).isoformat() if db > da else (da + timedelta(days=1)).isoformat()


def keywords_present(texts: list[str], keywords: list[str]) -> bool:
    """True when every keyword (AND list, Scenario semantics) occurs in the joined texts."""
    joined = " ".join(texts)
    return all(has_keyword(joined, k) for k in keywords)


class Filler(BaseModel):
    """Neutral turns about other subjects, written to pad a short episode to the scenario schema (6 user turns, 3 sessions)."""
    filler: list[str]


def main_guard(fn: Callable[[], int]) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        sys.exit(0 if fn() >= 0 else 1)
    except KeyboardInterrupt:
        sys.exit(130)
