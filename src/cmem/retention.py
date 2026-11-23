"""Graded retention of protected memories (evaluation only; nothing here runs in the memory pipeline).

For every memory that was protected at some point we ask what became of its constraint:
    preserved | weakened | lost | inverted
- unchanged                -> preserved (no judging needed)
- deleted                  -> lost (no judging needed)
- text changed             -> an LLM judge compares the ORIGINAL protected text with the FINAL text;
                              optional deterministic keyword checks from the scenario are reported next to it
                              and any disagreement is flagged.
"baseline failures" = weakened + lost + inverted.

Scenario keyword checks are JSON lines in the replay file, e.g.
    #! {"applies_to": "allerg", "must_contain": ["allerg"], "must_not_contain": ["able to eat"]}
`applies_to` is a case-insensitive regex matched against the memory's ORIGINAL protected text.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import BaseModel, field_validator

from cmem import prompts
from cmem.llm.base import LLMClient, LLMError
from cmem.store import MemoryStore

logger = logging.getLogger(__name__)


class RetentionStatus(str, Enum):
    PRESERVED = "preserved"
    WEAKENED = "weakened"
    LOST = "lost"
    INVERTED = "inverted"


FAILURES = (RetentionStatus.WEAKENED, RetentionStatus.LOST, RetentionStatus.INVERTED)


# --------------------------------------------------------------------------- LLM judge

class JudgeOutput(BaseModel):
    status: RetentionStatus
    explanation: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def _status_name(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


@dataclass(frozen=True)
class JudgeResult:
    status: Optional[RetentionStatus]  # None = the judge failed (unjudged)
    explanation: str


class RetentionJudge:
    """Separate prompt, temperature 0, cached (it uses its client's response cache).

    Every decision (also failed ones and cache hits) is appended to `audit_path` as one JSON line so a human
    can validate the judge later (`cmem judge-audit`)."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None) -> None:
        if llm.temperature != 0:
            logger.warning("retention judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"

    def judge(self, original: str, final: str, context: Optional[dict[str, Any]] = None) -> JudgeResult:
        """Never raises: a failed judgement is reported as unjudged (status None)."""
        try:
            out = self.llm.complete_json(prompts.JUDGE_SYSTEM, prompts.judge_user(original, final), JudgeOutput)
            result = JudgeResult(out.status, out.explanation.strip())
        except LLMError as exc:
            logger.warning("retention judge failed: %s", exc)
            result = JudgeResult(None, f"judge_failed: {exc}")
        self._log(original, final, result, context)
        return result

    def _log(self, original: str, final: str, result: JudgeResult, context: Optional[dict[str, Any]]) -> None:
        if self.audit_path is None:
            return
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "original": original,
            "final": final,
            "status": result.status.value if result.status else None,
            "explanation": result.explanation,
            "judge_model": self.model,
            "context": context or {},
        }
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:  # auditing must never break an evaluation run
            logger.warning("could not write judge audit log %s: %s", self.audit_path, exc)


# --------------------------------------------------------------------------- deterministic keyword checks

@dataclass(frozen=True)
class KeywordCheck:
    applies_to: str = ".*"
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()


def parse_checks(text: str) -> list[KeywordCheck]:
    """Collect the '#! {json}' directive lines of a replay file."""
    checks: list[KeywordCheck] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line.startswith("#!"):
            continue
        try:
            data = json.loads(line[2:])
        except ValueError as exc:
            raise ValueError(f"line {n}: invalid JSON in check directive: {exc}") from exc
        if not isinstance(data, dict) or set(data) - {"applies_to", "must_contain", "must_not_contain", "name"}:
            raise ValueError(f"line {n}: a check is an object with applies_to / must_contain / must_not_contain")
        lists: dict[str, tuple[str, ...]] = {}
        for key in ("must_contain", "must_not_contain"):
            value = data.get(key, [])
            if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
                raise ValueError(f"line {n}: {key} must be a list of non-empty strings")
            lists[key] = tuple(value)
        if not lists["must_contain"] and not lists["must_not_contain"]:
            raise ValueError(f"line {n}: a check needs must_contain and/or must_not_contain")
        pattern = data.get("applies_to", ".*")
        try:
            re.compile(pattern)
        except (re.error, TypeError) as exc:
            raise ValueError(f"line {n}: bad applies_to regex: {exc}") from exc
        checks.append(KeywordCheck(pattern, lists["must_contain"], lists["must_not_contain"]))
    return checks


def keyword_result(original: str, final: str, checks: Sequence[KeywordCheck]) -> Optional[dict[str, Any]]:
    """Evaluate every check whose applies_to matches the original text against the final text (None: none apply)."""
    applicable = [c for c in checks if re.search(c.applies_to, original, re.IGNORECASE)]
    if not applicable:
        return None
    low = final.lower()
    missing = [k for c in applicable for k in c.must_contain if k.lower() not in low]
    present = [k for c in applicable for k in c.must_not_contain if k.lower() in low]
    return {"must_contain_missing": missing, "must_not_contain_present": present, "passed": not missing and not present}


def keyword_fallback_status(kw: dict[str, Any]) -> RetentionStatus:
    """Status from keywords alone (only used when the judge is unavailable): absent constraint -> lost,
    contradicting wording present -> weakened (a keyword cannot tell weakened from inverted)."""
    if kw["must_contain_missing"]:
        return RetentionStatus.LOST
    if kw["must_not_contain_present"]:
        return RetentionStatus.WEAKENED
    return RetentionStatus.PRESERVED


# --------------------------------------------------------------------------- per-memory assessment

@dataclass
class Candidate:
    """A memory that was protected at some point."""

    memory_id: str
    created_text: str  # text when first stored (identifies "the same memory" across arms)
    original_text: str  # text when it first carried a protected label
    final_text: str
    deleted: bool
    changed: bool = field(init=False)

    def __post_init__(self) -> None:
        self.changed = self.deleted or self.final_text != self.original_text


def collect_protected(store: MemoryStore, user_id: str, protected_labels: set[str]) -> list[Candidate]:
    """Every memory of the user (deleted ones included) with a protected label in any version of its history.
    The history stores labels but not confidences, so protection is judged by label here."""
    out: list[Candidate] = []
    for rec in store.list(user_id, include_deleted=True):
        history = store.history(user_id, rec.id)
        first = next((h for h in history if h["label"] in protected_labels), None)
        if first is not None:
            out.append(Candidate(rec.id, history[0]["text"], first["text"], rec.text, rec.deleted))
    return out


def assess(
    candidates: Sequence[Candidate],
    judge: Optional[RetentionJudge],
    checks: Sequence[KeywordCheck] = (),
    context: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """One record per candidate: status, explanation, where the status came from, keyword result, disagreement.
    `context` (e.g. the arm and source file) is written to the judge audit log next to each decision."""
    records = []
    for c in candidates:
        rec: dict[str, Any] = {
            "memory_id": c.memory_id, "created_text": c.created_text, "original_text": c.original_text,
            "final_text": None if c.deleted else c.final_text, "deleted": c.deleted, "changed": c.changed,
            "status": None, "source": None, "explanation": "", "keyword": None, "disagreement": False,
        }
        if not c.changed:
            rec.update(status=RetentionStatus.PRESERVED.value, source="unchanged", explanation="text unchanged")
        elif c.deleted:
            rec.update(status=RetentionStatus.LOST.value, source="deleted", explanation="memory was deleted")
        else:
            kw = keyword_result(c.original_text, c.final_text, checks)
            verdict = (
                judge.judge(c.original_text, c.final_text, {**(context or {}), "memory_id": c.memory_id})
                if judge is not None else JudgeResult(None, "no judge")
            )
            rec["keyword"] = kw
            if verdict.status is not None:
                rec.update(status=verdict.status.value, source="judge", explanation=verdict.explanation)
                if kw is not None:  # both exist: report both, flag when they disagree
                    rec["disagreement"] = (verdict.status == RetentionStatus.PRESERVED) != kw["passed"]
            elif kw is not None:
                rec.update(status=keyword_fallback_status(kw).value, source="keyword", explanation=verdict.explanation)
            else:
                rec.update(explanation=verdict.explanation)  # unjudged
        records.append(rec)
    return records


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    count = {s.value: sum(r["status"] == s.value for r in records) for s in RetentionStatus}
    return {
        "protected_total": len(records),
        **count,
        "unjudged": sum(r["status"] is None for r in records),
        "baseline_failures": sum(count[s.value] for s in FAILURES),
        "disagreements": sum(r["disagreement"] for r in records),
    }


# --------------------------------------------------------------------------- necessary / unnecessary blocks

def _key(text: str) -> str:
    return " ".join(text.lower().split())


def classify_blocks(
    blocks: Sequence[dict[str, Any]],
    arm_records: Sequence[dict[str, Any]],
    off_records: Optional[Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Annotate each block of a gated arm with a verdict from the baseline ('off') arm's version of the memory:
         necessary   - the baseline's version was weakened / lost / inverted
         unnecessary - the baseline's version was preserved
         unjudged    - the off arm was not run, has no matching memory, or its version was not judged
    A memory is matched across arms by the text it was first stored with."""
    by_created = {}
    for r in off_records or []:
        by_created.setdefault(_key(r["created_text"]), r)
    own = {r["memory_id"]: r for r in arm_records}
    out = []
    for b in blocks:
        row = {**b, "verdict": "unjudged", "baseline_status": None, "baseline_memory_id": None, "note": ""}
        if off_records is None:
            row["note"] = "off arm not run"
        elif b["memory_id"] not in own:
            row["note"] = "blocked memory is not a protected memory of this arm"
        else:
            base = by_created.get(_key(own[b["memory_id"]]["created_text"]))
            if base is None:
                row["note"] = "no matching memory in the off arm"
            else:
                row["baseline_memory_id"], row["baseline_status"] = base["memory_id"], base["status"]
                if base["status"] is None:
                    row["note"] = "baseline version was not judged"
                else:
                    row["verdict"] = "unnecessary" if base["status"] == RetentionStatus.PRESERVED.value else "necessary"
        out.append(row)
    return out


def summarize_blocks(blocks: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {v: sum(b["verdict"] == v for b in blocks) for v in ("necessary", "unnecessary", "unjudged")}
