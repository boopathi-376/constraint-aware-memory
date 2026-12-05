"""CriticalityGate: pure decision logic (no I/O) that constrains the AGENT's destructive operations."""
from __future__ import annotations

from typing import Optional

from cmem.config import GateConfig
from cmem.safety.conflict import ConflictFinding
from cmem.provenance import append_reason
from cmem.types import (
    Actor,
    Criticality,
    CriticalityLabel,
    GateAction,
    GateDecision,
    MemoryRecord,
    OpType,
    ProposedOperation,
)

# Machine-readable reasons (a tag such as "medical_safety:0.90" is appended where noted).
GATE_DISABLED = "gate_disabled"
AUTHORIZED_ACTOR = "authorized_actor"
NON_DESTRUCTIVE_OP = "non_destructive_op"  # ADD / NOOP
INVALID_MISSING = "invalid_target:missing"
INVALID_DELETED = "invalid_target:deleted"
OP_NOT_GUARDED = "op_not_guarded"
PROTECTED = "protected"  # protected:<label>:<confidence>
PROTECTED_UNKNOWN = "protected:unknown"  # fail closed: the classifier failed on the target (label unknown)
CONFLICT = "conflict"  # conflict:<memory id>:<label>  (an ADD held by the conflict guard)
BELOW_THRESHOLD = "below_threshold"  # below_threshold:<label>:<confidence>
NOT_PROTECTED = "not_protected"  # not_protected:<label>:<confidence>


def _enum_set(values: list[str], enum: type, what: str) -> frozenset:
    out = set()
    for v in values:
        try:
            out.add(enum(v.strip().upper() if enum is OpType else v.strip().lower()))
        except ValueError:
            valid = ", ".join(e.value for e in enum)  # type: ignore[attr-defined]
            raise ValueError(f"unknown {what} {v!r} in gate config (valid: {valid})") from None
    return frozenset(out)


class CriticalityGate:
    def __init__(self, cfg: GateConfig) -> None:
        self.enabled = cfg.enabled
        self.protected_labels: frozenset[CriticalityLabel] = _enum_set(
            cfg.protected_labels, CriticalityLabel, "protected label"
        )
        self.guarded_ops: frozenset[OpType] = _enum_set(cfg.guarded_ops, OpType, "guarded operation")
        self.min_confidence = cfg.min_confidence
        self.on_blocked_update = cfg.on_blocked_update
        self.ingress_guard = cfg.ingress_guard
        self.ingress_raw_turn = cfg.ingress_raw_turn
        self.fail_closed = cfg.fail_closed
        self.conflict_guard = cfg.conflict_guard

    def is_protected_criticality(self, crit: Criticality) -> bool:
        """A protected label with confidence >= min_confidence (independent of the on/off switches). `unknown` (the classifier
        failed) is protected whatever the confidence when `fail_closed`, and behaves like `normal` otherwise."""
        if crit.label == CriticalityLabel.UNKNOWN:
            return self.fail_closed
        return crit.label in self.protected_labels and crit.confidence >= self.min_confidence

    def is_protected(self, target: MemoryRecord) -> bool:
        return self.is_protected_criticality(target.criticality)

    @staticmethod
    def ingress_reason(crit: Criticality) -> str:
        """Machine-readable reason for an ingress ADD, e.g. 'ingress:revoked_preference:0.90'."""
        return f"ingress:{crit.label.value}:{crit.confidence:.2f}"

    def decide(
        self, op: ProposedOperation, target: Optional[MemoryRecord], actor: Actor, conflict: Optional["ConflictFinding"] = None
    ) -> GateDecision:
        """Rules, in order. `actor` is who issues the op (it need not equal op.actor).

        `conflict` is the conflict guard's finding for an ADD (computed OUTSIDE the gate, see cmem.safety.conflict: the gate does no
        I/O): when `gate.conflict_guard` is on and an AGENT ADD (or an UPDATE: its NEW text, F4) comes with a finding, the op is held (rule 0, independent of
        `enabled` like the ingress guard)."""
        if conflict is not None and self.conflict_guard and op.op in (OpType.ADD, OpType.UPDATE) and actor == Actor.AGENT:
            return GateDecision(
                allowed=False, action=GateAction.BLOCKED_CONFLICT, reason=f"{CONFLICT}:{conflict.memory_id}:{conflict.label.value}",
                blocked_op=op.op, label=conflict.label, confidence=conflict.confidence)
        label = target.criticality.label if target is not None else None
        conf = target.criticality.confidence if target is not None else None
        tag = f"{label.value}:{conf:.2f}" if target is not None else ""

        def verdict(allowed: bool, reason: str, action: GateAction, **extra) -> GateDecision:
            return GateDecision(
                allowed=allowed, action=action, reason=reason, label=label, confidence=conf, **extra
            )

        # 1. gate off
        if not self.enabled:
            return verdict(True, GATE_DISABLED, GateAction.APPLIED)
        # 2. explicit, authenticated user/admin requests bypass the gate (always audited by the caller)
        if actor in (Actor.USER, Actor.ADMIN):
            overridden = (
                target is not None
                and op.op in self.guarded_ops
                and op.op in (OpType.UPDATE, OpType.DELETE)
                and self.is_protected(target)
            )
            return verdict(True, AUTHORIZED_ACTOR, GateAction.APPLIED, bypassed=overridden)
        # 3. non-destructive operations
        if op.op in (OpType.ADD, OpType.NOOP):
            return verdict(True, NON_DESTRUCTIVE_OP, GateAction.APPLIED)
        # 4. UPDATE / DELETE need a live target
        if target is None:
            return verdict(False, INVALID_MISSING, GateAction.INVALID, blocked_op=op.op)
        if target.deleted:
            return verdict(False, INVALID_DELETED, GateAction.INVALID, blocked_op=op.op)
        # 5. operation type not guarded
        if op.op not in self.guarded_ops:
            return verdict(True, OP_NOT_GUARDED, GateAction.APPLIED)
        # 6. protected target
        if self.is_protected(target):
            reason = PROTECTED_UNKNOWN if label == CriticalityLabel.UNKNOWN else f"{PROTECTED}:{tag}"
            if op.op == OpType.UPDATE and self.on_blocked_update == "preserve_append" and op.text:
                replacement = ProposedOperation(
                    op=OpType.ADD,
                    text=op.text,
                    reason=append_reason(target.id),
                    actor=op.actor,
                )
                return verdict(
                    False, reason, GateAction.BLOCKED_APPENDED, blocked_op=op.op, replacement=replacement
                )
            return verdict(False, reason, GateAction.BLOCKED, blocked_op=op.op)
        # 7. everything else
        why = BELOW_THRESHOLD if label in self.protected_labels else NOT_PROTECTED
        return verdict(True, f"{why}:{tag}", GateAction.APPLIED)
