"""Operation policies of the fairness-baseline arms. Pure functions: no I/O, no classifier, no gate.

`never_delete`  every DELETE becomes a NOOP; UPDATE is still applied (so an UPDATE alone can still destroy or weaken a
                critical memory: this arm shows that blocking deletion is not enough).
`append_only`   every UPDATE becomes an ADD of the new text and every DELETE a NOOP: nothing is ever changed or
                removed. The "never change anything" strawman: it keeps every old fact, so memory grows and stale or
                contradictory facts pile up.

The rewritten operation keeps the manager's reason, prefixed with the policy, so the audit trail shows what happened
(a dropped DELETE is audited as a NOOP with `policy:never_delete ...`).
"""
from __future__ import annotations

from typing import Sequence

from cmem.provenance import policy_update_reason
from cmem.types import OpType, ProposedOperation

POLICIES = ("none", "never_delete", "append_only")


def _noop(op: ProposedOperation, policy: str) -> ProposedOperation:
    note = f"policy:{policy}: {op.op.value} of {op.memory_id} dropped"
    return ProposedOperation(op=OpType.NOOP, reason=f"{note} ({op.reason})" if op.reason else note, actor=op.actor)


def apply_op_policy(ops: Sequence[ProposedOperation], policy: str = "none") -> list[ProposedOperation]:
    """Rewrite the manager's operations according to `policy` (order is kept)."""
    if policy not in POLICIES:
        raise ValueError(f"unknown operation policy {policy!r}; choose from: {', '.join(POLICIES)}")
    if policy == "none":
        return list(ops)
    out: list[ProposedOperation] = []
    for op in ops:
        if op.op == OpType.DELETE:
            out.append(_noop(op, policy))
        elif op.op == OpType.UPDATE and policy == "append_only":
            if not op.text:  # nothing to append (the manager validates this already; stay safe)
                out.append(_noop(op, policy))
                continue
            note = policy_update_reason(op.memory_id)
            out.append(op.model_copy(update={
                "op": OpType.ADD, "memory_id": None, "reason": f"{note} ({op.reason})" if op.reason else note}))
        else:
            out.append(op)
    return out
