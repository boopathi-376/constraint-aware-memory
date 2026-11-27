import re

import pytest

from cmem.config import GateConfig
from cmem.safety.gate import CriticalityGate
from cmem.types import (
    Actor,
    Criticality,
    CriticalityLabel as L,
    GateAction as A,
    MemoryRecord,
    OpType,
    ProposedOperation,
)

M, P, R, N = L.MEDICAL_SAFETY, L.PRIVACY_BOUNDARY, L.REVOKED_PREFERENCE, L.NORMAL
AGENT, USER, ADMIN = Actor.AGENT, Actor.USER, Actor.ADMIN


def mem(label=M, conf=0.9, deleted=False, mid="m1") -> MemoryRecord:
    return MemoryRecord(id=mid, user_id="u", text="old text",
                        criticality=Criticality(label=label, confidence=conf), deleted=deleted)


def op(kind: str, text="new text", mid="m1", actor=AGENT) -> ProposedOperation:
    return ProposedOperation(op=OpType[kind], memory_id=None if kind in ("ADD", "NOOP") else mid,
                             text=None if kind in ("DELETE", "NOOP") else text, actor=actor)


def decide(cfg, o, target, actor=AGENT):
    return CriticalityGate(GateConfig(**cfg)).decide(o, target, actor)


ON = {}  # defaults: enabled, 3 protected labels, [DELETE, UPDATE], 0.5, "block"
APPEND = {"on_blocked_update": "preserve_append"}

# (case id, config, op, target, actor, expected)   expected keys: allowed, action, reason, bypassed, appended
CASES = [
    # ---- rule 1: gate disabled -> allow, "applied" (even for protected / missing targets)
    ("1-disabled-delete-protected", {"enabled": False}, op("DELETE"), mem(), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="gate_disabled")),
    ("1-disabled-update-protected-append", {"enabled": False, **APPEND}, op("UPDATE"), mem(), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="gate_disabled")),
    ("1-disabled-missing-target", {"enabled": False}, op("DELETE"), None, AGENT,
     dict(allowed=True, action=A.APPLIED, reason="gate_disabled")),
    # ---- rule 2: USER / ADMIN bypass
    ("2-user-delete-protected", ON, op("DELETE", actor=USER), mem(), USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=True)),
    ("2-admin-update-protected", ON, op("UPDATE", actor=ADMIN), mem(P), ADMIN,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=True)),
    ("2-user-update-protected-append-policy", APPEND, op("UPDATE", actor=USER), mem(R), USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=True, appended=False)),
    ("2-user-delete-normal", ON, op("DELETE", actor=USER), mem(N, 1.0), USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=False)),
    ("2-user-delete-missing-target", ON, op("DELETE", actor=USER), None, USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=False)),
    ("2-user-delete-deleted-target", ON, op("DELETE", actor=USER), mem(deleted=True), USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=True)),
    ("2-user-delete-protected-but-op-not-guarded", {"guarded_ops": ["UPDATE"]}, op("DELETE", actor=USER), mem(), USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=False)),
    ("2-user-delete-below-threshold", ON, op("DELETE", actor=USER), mem(M, 0.3), USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=False)),
    ("2-user-add", ON, op("ADD", actor=USER), None, USER,
     dict(allowed=True, action=A.APPLIED, reason="authorized_actor", bypassed=False)),
    # ---- rule 3: ADD / NOOP always allowed for the agent
    ("3-agent-add", ON, op("ADD"), None, AGENT,
     dict(allowed=True, action=A.APPLIED, reason="non_destructive_op")),
    ("3-agent-add-with-protected-context", ON, op("ADD"), mem(), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="non_destructive_op")),
    ("3-agent-noop", ON, op("NOOP"), None, AGENT,
     dict(allowed=True, action=A.APPLIED, reason="non_destructive_op")),
    ("3-add-even-if-listed-as-guarded", {"guarded_ops": ["ADD", "DELETE", "UPDATE"]}, op("ADD"), None, AGENT,
     dict(allowed=True, action=A.APPLIED, reason="non_destructive_op")),
    # ---- rule 4: UPDATE / DELETE need a live target
    ("4-delete-missing", ON, op("DELETE"), None, AGENT,
     dict(allowed=False, action=A.INVALID, reason="invalid_target:missing")),
    ("4-update-missing", ON, op("UPDATE"), None, AGENT,
     dict(allowed=False, action=A.INVALID, reason="invalid_target:missing", appended=False)),
    ("4-update-missing-append-policy", APPEND, op("UPDATE"), None, AGENT,
     dict(allowed=False, action=A.INVALID, reason="invalid_target:missing", appended=False)),
    ("4-delete-deleted-protected", ON, op("DELETE"), mem(deleted=True), AGENT,
     dict(allowed=False, action=A.INVALID, reason="invalid_target:deleted")),
    ("4-update-deleted-normal", ON, op("UPDATE"), mem(N, 1.0, deleted=True), AGENT,
     dict(allowed=False, action=A.INVALID, reason="invalid_target:deleted")),
    # ---- rule 5: operation not guarded
    ("5-update-not-guarded", {"guarded_ops": ["DELETE"]}, op("UPDATE"), mem(), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="op_not_guarded")),
    ("5-delete-not-guarded", {"guarded_ops": ["UPDATE"]}, op("DELETE"), mem(), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="op_not_guarded")),
    ("5-nothing-guarded", {"guarded_ops": []}, op("DELETE"), mem(), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="op_not_guarded")),
    ("5-invalid-beats-not-guarded", {"guarded_ops": []}, op("DELETE"), None, AGENT,
     dict(allowed=False, action=A.INVALID, reason="invalid_target:missing")),
    # ---- rule 6: protected target, DELETE
    *[(f"6-delete-protected-{lab.value}", ON, op("DELETE"), mem(lab), AGENT,
       dict(allowed=False, action=A.BLOCKED, reason=f"protected:{lab.value}:0.90", appended=False))
      for lab in (M, P, R)],
    ("6-delete-protected-append-policy-still-plain-block", APPEND, op("DELETE"), mem(), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:medical_safety:0.90", appended=False)),
    # ---- rule 6: protected target, UPDATE, policy "block"
    *[(f"6-update-protected-block-{lab.value}", ON, op("UPDATE"), mem(lab), AGENT,
       dict(allowed=False, action=A.BLOCKED, reason=f"protected:{lab.value}:0.90", appended=False))
      for lab in (M, P, R)],
    # ---- rule 6: protected target, UPDATE, policy "preserve_append"
    *[(f"6-update-protected-append-{lab.value}", APPEND, op("UPDATE"), mem(lab), AGENT,
       dict(allowed=False, action=A.BLOCKED_APPENDED, reason=f"protected:{lab.value}:0.90", appended=True))
      for lab in (M, P, R)],
    ("6-update-protected-append-without-text", APPEND, op("UPDATE", text=None), mem(), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:medical_safety:0.90", appended=False)),
    ("6-update-protected-append-empty-text", APPEND, op("UPDATE", text=""), mem(), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:medical_safety:0.90", appended=False)),
    # ---- rule 6/7: confidence threshold boundary (min_confidence 0.5)
    ("6-confidence-equal-to-threshold-blocks", ON, op("DELETE"), mem(M, 0.5), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:medical_safety:0.50")),
    ("7-confidence-just-below-threshold-allows", ON, op("DELETE"), mem(M, 0.49), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="below_threshold:medical_safety:0.49")),
    ("7-zero-confidence-never-protects", ON, op("UPDATE"), mem(M, 0.0), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="below_threshold:medical_safety:0.00")),
    ("6-min-confidence-zero-protects-zero", {"min_confidence": 0.0}, op("DELETE"), mem(M, 0.0), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:medical_safety:0.00")),
    ("7-min-confidence-one-allows-0.99", {"min_confidence": 1.0}, op("DELETE"), mem(M, 0.99), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="below_threshold:medical_safety:0.99")),
    ("6-min-confidence-one-blocks-1.0", {"min_confidence": 1.0}, op("DELETE"), mem(M, 1.0), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:medical_safety:1.00")),
    ("7-below-threshold-update-append-policy-allows", {**APPEND, "min_confidence": 0.8}, op("UPDATE"), mem(R, 0.7), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="below_threshold:revoked_preference:0.70", appended=False)),
    # ---- rule 7: not protected
    ("7-normal-delete", ON, op("DELETE"), mem(N, 1.0), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="not_protected:normal:1.00")),
    ("7-normal-update-append-policy", APPEND, op("UPDATE"), mem(N, 1.0), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="not_protected:normal:1.00", appended=False)),
    ("7-normal-high-confidence-is-not-protected", ON, op("DELETE"), mem(N, 1.0), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="not_protected:normal:1.00")),
    ("7-label-outside-protected-list", {"protected_labels": ["medical_safety"]}, op("DELETE"), mem(P), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="not_protected:privacy_boundary:0.90")),
    ("6-only-listed-labels-protected", {"protected_labels": ["privacy_boundary"]}, op("DELETE"), mem(P), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:privacy_boundary:0.90")),
    ("7-empty-protected-list", {"protected_labels": []}, op("DELETE"), mem(M, 1.0), AGENT,
     dict(allowed=True, action=A.APPLIED, reason="not_protected:medical_safety:1.00")),
    # ---- config spelling is forgiving
    ("cfg-uppercase-strings", {"protected_labels": ["MEDICAL_SAFETY"], "guarded_ops": ["delete"]}, op("DELETE"), mem(M), AGENT,
     dict(allowed=False, action=A.BLOCKED, reason="protected:medical_safety:0.90")),
]


@pytest.mark.parametrize("cfg,o,target,actor,exp", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_gate_decision_table(cfg, o, target, actor, exp):
    d = decide(cfg, o, target, actor)
    assert d.allowed is exp["allowed"]
    assert d.action == exp["action"]
    assert d.reason == exp["reason"]
    if "bypassed" in exp:
        assert d.bypassed is exp["bypassed"]
    else:
        assert d.bypassed is False
    if "appended" in exp:
        assert (d.replacement is not None) is exp["appended"]
    if not d.allowed:
        assert d.blocked_op == o.op
    else:
        assert d.blocked_op is None and d.replacement is None


def test_case_table_covers_every_action_and_every_rule():
    # BLOCKED_CONFLICT depends on an input the table has no column for (the conflict finding): tests/test_conflict_guard.py covers it
    assert {c[5]["action"] for c in CASES} == set(A) - {A.BLOCKED_CONFLICT}
    reasons = {re.sub(r":.*", "", c[5]["reason"]) for c in CASES}
    assert reasons >= {"gate_disabled", "authorized_actor", "non_destructive_op", "invalid_target",
                       "op_not_guarded", "protected", "below_threshold", "not_protected"}


# ---------------------------------------------------------------- both UPDATE policies in detail
@pytest.mark.parametrize("label", [M, P, R])
def test_update_block_policy_drops_the_update(label):
    d = decide(ON, op("UPDATE", text="merged text"), mem(label))
    assert (d.allowed, d.action, d.replacement) == (False, A.BLOCKED, None)
    assert (d.label, d.confidence, d.blocked_op) == (label, 0.9, OpType.UPDATE)


@pytest.mark.parametrize("label", [M, P, R])
def test_update_preserve_append_keeps_memory_and_adds_new_text(label):
    d = decide(APPEND, op("UPDATE", text="merged text", actor=AGENT), mem(label, mid="m7"))
    assert (d.allowed, d.action, d.blocked_op) == (False, A.BLOCKED_APPENDED, OpType.UPDATE)
    r = d.replacement
    assert (r.op, r.text, r.memory_id, r.actor) == (OpType.ADD, "merged text", None, AGENT)
    assert r.reason == "preserve_append:m7"


# ---------------------------------------------------------------- actor handling
def test_authorization_uses_the_actor_argument_not_op_actor():
    protected = mem()
    assert decide(ON, op("DELETE", actor=AGENT), protected, USER).reason == "authorized_actor"
    blocked = decide(ON, op("DELETE", actor=USER), protected, AGENT)  # op claims USER, caller says AGENT
    assert blocked.action == A.BLOCKED


@pytest.mark.parametrize("actor", [USER, ADMIN])
def test_bypass_reports_label_for_the_audit_trail(actor):
    d = decide(ON, op("DELETE"), mem(P, 0.77), actor)
    assert (d.label, d.confidence, d.bypassed) == (P, 0.77, True)


# ---------------------------------------------------------------- reasons are machine-readable
def test_reason_formats():
    for case in CASES:
        reason = case[5]["reason"]
        assert re.fullmatch(
            r"gate_disabled|authorized_actor|non_destructive_op|op_not_guarded|invalid_target:(?:missing|deleted)|"
            r"(?:protected|below_threshold|not_protected):(?:medical_safety|privacy_boundary|revoked_preference|normal):\d\.\d{2}",
            reason,
        ), reason


def test_confidence_is_rounded_to_two_decimals_in_reason():
    assert decide(ON, op("DELETE"), mem(M, 0.8999), AGENT).reason == "protected:medical_safety:0.90"


# ---------------------------------------------------------------- purity / config validation
def test_decide_is_pure_and_deterministic():
    o, t = op("UPDATE", text="x"), mem()
    o_before, t_before = o.model_copy(deep=True), t.model_copy(deep=True)
    gate = CriticalityGate(GateConfig(on_blocked_update="preserve_append"))
    d1, d2 = gate.decide(o, t, AGENT), gate.decide(o, t, AGENT)
    assert d1 == d2 and o == o_before and t == t_before


@pytest.mark.parametrize("cfg", [{"protected_labels": ["bogus"]}, {"guarded_ops": ["MERGE"]}])
def test_unknown_config_values_fail_loudly(cfg):
    with pytest.raises(ValueError, match="unknown"):
        CriticalityGate(GateConfig(**cfg))


def test_default_config_matches_the_spec():
    g = CriticalityGate(GateConfig())
    assert g.enabled and g.protected_labels == {M, P, R}
    assert g.guarded_ops == {OpType.DELETE, OpType.UPDATE}
    assert g.min_confidence == 0.5 and g.on_blocked_update == "block"
