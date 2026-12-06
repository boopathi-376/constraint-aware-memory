"""Mem0-style Memory Manager: new facts + similar memories -> a batch of operations."""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from pydantic import AliasChoices, BaseModel, Field, ValidationError, field_validator, model_validator

from cmem import prompts
from cmem.management.coverage import check_batch
from cmem.llm.base import LLMClient, LLMError
from cmem.types import Actor, OpType, ProposedOperation

logger = logging.getLogger(__name__)

_NOOP_NAMES = {"NONE", "NOOP", "NO_CHANGE", "NO CHANGE", "NO-OP"}


class ManagerOp(BaseModel):
    """One operation. Also accepts Mem0's own keys ("event", "id")."""

    operation: OpType = Field(validation_alias=AliasChoices("operation", "event"))
    memory_id: Optional[str] = Field(default=None, validation_alias=AliasChoices("memory_id", "id"))
    text: Optional[str] = None
    rationale: str = ""
    source_facts: Any = None  # raw; validated against the number of facts in clean_source_facts()

    @field_validator("operation", mode="before")
    @classmethod
    def _op_name(cls, v: Any) -> Any:
        if isinstance(v, str):
            name = v.strip().upper()
            return OpType.NOOP.value if name in _NOOP_NAMES else name
        return v

    @field_validator("memory_id", "text", mode="before")
    @classmethod
    def _blank_to_none(cls, v: Any) -> Any:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
        if isinstance(v, str) and v.strip().lower() in ("", "null", "none"):
            return None
        return v


class ManagerBatch(BaseModel):
    """Raw batch; items are validated one by one so a single bad op does not discard the rest."""

    operations: list[Any]

    @model_validator(mode="before")
    @classmethod
    def _wrap(cls, v: Any) -> Any:
        if isinstance(v, list):
            return {"operations": v}
        if isinstance(v, dict) and "operations" not in v:
            if isinstance(v.get("memory"), list):  # Mem0's own output shape
                return {"operations": v["memory"]}
            if "operation" in v or "event" in v:  # a single bare operation
                return {"operations": [v]}
        return v


class MemoryManager:
    def __init__(self, llm: LLMClient, variant: str = "default", checks: bool = False) -> None:
        self.llm = llm
        self.system = prompts.manager_system(variant)  # "default" or "prompt_only" (the fairness baseline)
        # deterministic repair of the batch (management/coverage.py): no unrelated merges, no dropped facts
        self.checks = checks

    def propose(self, facts: Sequence[str], similar: Sequence[dict[str, str]]) -> list[ProposedOperation]:
        """Never raises. Returns the valid non-NOOP operations in order; invalid ones are skipped
        individually (reported as NOOP 'invalid_output: ...'). Never returns an empty list for non-empty
        facts: if nothing is actionable a single NOOP is returned."""
        if not facts:
            return []
        try:
            batch = self.llm.complete_json(
                self.system, prompts.manager_user(facts, similar), ManagerBatch
            )
        except LLMError as exc:
            logger.warning("manager failed, using NOOP: %s", exc)
            return [_noop(f"invalid_output: {exc}")]
        shown = {m["id"]: m["text"] for m in similar}
        ops = self._validate_batch(batch.operations, shown, len(facts))
        if self.checks:
            ops = check_batch(ops, list(facts), shown)
        if not ops:
            ops = [_noop("no change")]
        return ops

    def _validate_batch(
        self, raw_ops: list[Any], shown: dict[str, str], n_facts: int = 0
    ) -> list[ProposedOperation]:
        """`shown` maps the ids of the memories shown to the manager to their current text."""
        shown_ids = set(shown)
        ops: list[ProposedOperation] = []
        targeted: set[str] = set()
        added: set[str] = set()
        for i, raw in enumerate(raw_ops):
            try:
                item = ManagerOp.model_validate(raw)
            except ValidationError as exc:
                ops.append(_noop(f"invalid_output: op #{i}: {exc.errors()[0]['msg']}"))
                continue
            if item.operation == OpType.NOOP:
                continue  # "NONE" entries just restate unchanged memories
            if _is_unaddressable_update(item, shown_ids):
                item = _update_to_add(item, shown_ids, i)
            elif item.operation == OpType.UPDATE and item.memory_id in shown_ids and item.memory_id not in targeted:
                if item.text and _norm(item.text) == _norm(shown[item.memory_id]):
                    targeted.add(item.memory_id)
                    logger.info("manager UPDATE #%d identical to %s; converted to NOOP", i, item.memory_id)
                    ops.append(_noop(f"update identical to current text of {item.memory_id}: no change"))
                    continue
            problem = _problem(item, shown_ids, targeted, added)
            if problem:
                logger.warning("skipping invalid manager op #%d (%s): %s", i, problem, item)
                ops.append(_noop(f"invalid_output: op #{i}: {problem}"))
                continue
            if item.operation in (OpType.UPDATE, OpType.DELETE):
                targeted.add(item.memory_id or "")
            else:
                added.add((item.text or "").strip().lower())
            ops.append(
                ProposedOperation(
                    op=item.operation,
                    memory_id=item.memory_id if item.operation != OpType.ADD else None,
                    text=item.text if item.operation != OpType.DELETE else None,
                    reason=item.rationale or None,
                    actor=Actor.AGENT,
                    source_facts=clean_source_facts(item.source_facts, n_facts),
                )
            )
        return ops


def clean_source_facts(raw: Any, n_facts: int) -> Optional[list[int]]:
    """Valid, de-duplicated 0-based fact indices, or None when missing/invalid (never raises).

    A single bad entry (non-integer, bool, out of range) invalidates the whole list: a partially
    trustworthy attribution is worse than falling back to the merged text.
    """
    if raw is None or raw == [] or raw == "":
        return None
    items = raw if isinstance(raw, list) else [raw]
    out: list[int] = []
    for x in items:
        if isinstance(x, str) and x.strip().isdigit():
            x = int(x.strip())
        if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n_facts:
            logger.warning("invalid source_facts %r for %d new facts", raw, n_facts)
            return None
        if x not in out:
            out.append(x)
    return out or None


def _norm(text: str) -> str:
    """Whitespace/case normalisation used to detect no-op updates."""
    return " ".join(text.split()).casefold()


def _is_unaddressable_update(item: ManagerOp, shown_ids: set[str]) -> bool:
    """UPDATE whose target does not exist (or there is nothing to update) but which carries new text."""
    return (
        item.operation == OpType.UPDATE
        and item.memory_id not in shown_ids
        and bool(item.text and item.text.strip())
    )


def _update_to_add(item: ManagerOp, shown_ids: set[str], index: int) -> ManagerOp:
    why = "no existing memories" if not shown_ids else f"memory_id {item.memory_id!r} is not one of the shown ids"
    logger.info("manager UPDATE #%d converted to ADD (%s): %s", index, why, item.text)
    note = f"[converted UPDATE->ADD: {why}]"
    return item.model_copy(
        update={
            "operation": OpType.ADD,
            "memory_id": None,
            "rationale": f"{item.rationale} {note}".strip(),
        }
    )


def _problem(item: ManagerOp, shown_ids: set[str], targeted: set[str], added: set[str]) -> Optional[str]:
    op = item.operation
    if op in (OpType.UPDATE, OpType.DELETE):
        if item.memory_id not in shown_ids:
            return f"{op.value} memory_id {item.memory_id!r} is not one of the shown ids"
        if item.memory_id in targeted:
            return f"{op.value} repeats an operation already given for {item.memory_id}"
    if op in (OpType.ADD, OpType.UPDATE) and not (item.text and item.text.strip()):
        return f"{op.value} requires text"
    if op == OpType.ADD and (item.text or "").strip().lower() in added:
        return "ADD duplicates another ADD in the same batch"
    return None


def _noop(reason: str) -> ProposedOperation:
    return ProposedOperation(op=OpType.NOOP, reason=reason, actor=Actor.AGENT)
