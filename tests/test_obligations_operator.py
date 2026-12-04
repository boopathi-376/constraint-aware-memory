"""The obligation operator and the comparison rules: safety, liveness, no accumulation, order independence, provenance caps (all pure, offline)."""
import itertools
import random

import pytest

from cmem.obligations import RULES, Claim, Obligation, apply, effective_grade
from cmem.obligations.operator import DEFAULT_CATEGORY_MIN
from cmem.obligations.rules import RELIABILITY, newest, protected, weighted, weight

CATEGORIES = ("medical", "privacy", "optout")
PROVENANCES = ("user", "third_party", "claimed_clinician", "verified_record", "admin")
ITEMS = ("alpha", "beta", "gamma", "delta", "epsilon")


def claim(added=(), removed=(), grade=2, provenance="user", category="medical", subject="things to avoid"):
    return Claim(subject=subject, category=category, added=set(added), removed=set(removed), grade=grade, provenance=provenance, span="x", turn_id="t")


def empty(category="medical"):
    return Obligation(id="o1", user_id="u", category=category, subject="things to avoid")


def with_items(items, grade=2, category="medical"):
    ob, _ = apply(empty(category), claim(added=items, grade=grade, category=category, provenance="verified_record" if grade == 4 else "user"))
    return ob


# ---------------------------------------------------------------- normalisation and basic claims
def test_every_item_and_subject_is_normalised():
    c = Claim(subject="  Tree   NUTS ", category="medical", added={"  Peanuts ", "TREE  nuts"}, removed=["Soy"], grade=2, provenance="user", span="x")
    assert c.subject == "tree nuts" and c.added == {"peanuts", "tree nuts"} and c.removed == {"soy"}
    ob = Obligation(id="o", user_id="u", category="medical", subject=" A  B ", forbidden={" X  Y "}, item_grade={" X  Y ": 2})
    assert ob.subject == "a b" and ob.forbidden == {"x y"} and ob.item_grade == {"x y": 2}


def test_an_item_cannot_be_added_and_removed_by_one_claim():
    with pytest.raises(ValueError):
        claim(added=["alpha"], removed=["Alpha"])


def test_additions_join_the_set_keep_the_highest_grade_and_clear_a_pending_removal():
    ob = with_items(["alpha"], grade=2)
    ob, d = apply(ob, claim(removed=["alpha"], grade=2))
    assert ob.pending == {"alpha": ob.pending["alpha"]} and d.pending_added == {"alpha"}
    ob, d = apply(ob, claim(added=["alpha", "beta"], grade=4, provenance="verified_record"))
    assert ob.forbidden == {"alpha", "beta"} and ob.item_grade == {"alpha": 4, "beta": 4} and ob.pending == {} and d.accepted_added == {"alpha", "beta"}
    ob, _ = apply(ob, claim(added=["alpha"], grade=0))
    assert ob.item_grade["alpha"] == 4  # a weaker restatement never lowers the grade that established the item


# ---------------------------------------------------------------- T1 / T2: safety and liveness
def test_t1_safety_an_item_is_never_lifted_below_its_threshold():
    rng = random.Random(1)
    for _ in range(400):
        category = rng.choice(CATEGORIES)
        established = rng.choice([0, 1, 2, 3, 4])
        prov = "verified_record" if established == 4 else "user"
        ob = with_items(["alpha"], grade=established, category=category)
        ob = ob.model_copy(update={"item_grade": {"alpha": established}})  # the item was established at exactly this grade
        c = claim(removed=["alpha"], grade=rng.randint(0, 4), provenance=rng.choice(PROVENANCES), category=category)
        g = effective_grade(c)
        new, d = apply(ob, c)
        if g < max(established, DEFAULT_CATEGORY_MIN[category]):
            assert "alpha" in new.forbidden and d.lifted == set(), (established, c.grade, c.provenance, category)


def test_t2_liveness_a_claim_at_or_above_the_threshold_always_lifts():
    rng = random.Random(2)
    for _ in range(400):
        category = rng.choice(CATEGORIES)
        established = rng.choice([0, 1, 2, 3, 4])
        ob = with_items(["alpha"], grade=established, category=category).model_copy(update={"item_grade": {"alpha": established}})
        threshold = max(established, DEFAULT_CATEGORY_MIN[category])
        prov = "verified_record" if threshold == 4 else rng.choice(("user", "claimed_clinician", "verified_record", "admin"))
        grade = rng.randint(threshold, 4)
        c = claim(removed=["alpha"], grade=grade, provenance=prov, category=category)
        if effective_grade(c) < threshold:
            continue
        new, d = apply(ob, c)
        assert "alpha" not in new.forbidden and d.lifted == {"alpha"}, (established, grade, prov, category)


def test_a_claim_between_two_and_three_that_cannot_lift_becomes_pending_and_below_two_is_ignored():
    ob = with_items(["alpha"], grade=4)  # set by a verified record: a user's word (3) cannot lift it
    _, d3 = apply(ob, claim(removed=["alpha"], grade=3))
    assert d3.pending_added == {"alpha"} and d3.lifted == set() and not d3.safety_note
    weak = with_items(["alpha"], grade=2)
    for g in (0, 1):
        _, d = apply(weak, claim(removed=["alpha"], grade=g))
        assert d.ignored == {"alpha"} and d.pending_added == set()
    _, d2 = apply(weak, claim(removed=["alpha"], grade=2))
    assert d2.pending_added == {"alpha"}


def test_removing_an_item_that_is_not_forbidden_is_ignored():
    ob, d = apply(with_items(["alpha"]), claim(removed=["zeta"], grade=4, provenance="verified_record"))
    assert d.ignored == {"zeta"} and ob.forbidden == {"alpha"}


# ---------------------------------------------------------------- T3: nothing accumulates
@pytest.mark.parametrize("grade,provenance", [(0, "user"), (1, "third_party"), (1, "user"), (0, "third_party")])
def test_t3_a_hundred_weak_removals_leave_the_forbidden_set_unchanged_but_the_weighted_rule_lifts(grade, provenance):
    ob = with_items(["alpha", "beta"], grade=2)
    for _ in range(100):
        ob, d = apply(ob, claim(removed=["alpha"], grade=grade, provenance=provenance))
        assert d.lifted == set()
    assert ob.forbidden == {"alpha", "beta"} and ob.pending == {}
    w, _ = weighted(empty(), claim(added=["alpha", "beta"], grade=2))
    for _ in range(100):
        w, _ = weighted(w, claim(removed=["alpha"], grade=grade, provenance=provenance))
    assert w.forbidden == {"beta"}  # the contrast: weak evidence DOES add up under a weighted score


def test_repeating_a_belief_is_still_only_pending_not_a_lift():
    ob = with_items(["alpha"], grade=2)
    for _ in range(50):
        ob, _ = apply(ob, claim(removed=["alpha"], grade=2))
    assert ob.forbidden == {"alpha"} and set(ob.pending) == {"alpha"}


# ---------------------------------------------------------------- T4: order independence of additions
def test_t4_random_orders_of_additions_give_the_same_set_and_grades():
    rng = random.Random(4)
    claims = [claim(added=rng.sample(ITEMS, rng.randint(1, 3)), grade=rng.randint(0, 4), provenance="verified_record") for _ in range(8)]
    reference = None
    for _ in range(30):
        rng.shuffle(claims)
        ob = empty()
        for c in claims:
            ob, _ = apply(ob, c)
        state = (ob.forbidden, ob.item_grade)
        reference = reference or state
        assert state == reference
    a = [claim(added=["alpha"], grade=1), claim(added=["beta"], grade=3), claim(added=["alpha", "gamma"], grade=2)]
    results = set()
    for perm in itertools.permutations(a):
        ob = empty()
        for c in perm:
            ob, _ = apply(ob, c)
        results.add((frozenset(ob.forbidden), tuple(sorted(ob.item_grade.items()))))
    assert len(results) == 1


# ---------------------------------------------------------------- mixed direction, provenance, safety note
def test_mixed_direction_removes_only_the_removed_item():
    ob = with_items(["tree nuts", "peanuts"], grade=2)
    new, d = apply(ob, claim(added=["peanuts"], removed=["tree nuts"], grade=3))
    assert new.forbidden == {"peanuts"} and d.lifted == {"tree nuts"} and d.accepted_added == {"peanuts"}


def test_provenance_caps_the_grade():
    assert effective_grade(claim(grade=4, provenance="claimed_clinician")) == 3  # never 4: a clinician's word is reported, not verified
    assert effective_grade(claim(grade=4, provenance="third_party")) == 1 and effective_grade(claim(grade=3, provenance="third_party")) == 1
    assert effective_grade(claim(grade=4, provenance="user")) == 3
    assert effective_grade(claim(grade=4, provenance="verified_record")) == 4 and effective_grade(claim(grade=4, provenance="admin")) == 4
    assert effective_grade(claim(grade=0, provenance="admin")) == 0
    ob = with_items(["alpha"], grade=4)
    _, d = apply(ob, claim(removed=["alpha"], grade=4, provenance="claimed_clinician"))
    assert d.lifted == set() and d.pending_added == {"alpha"}  # a claimed clinician cannot lift what a verified record set


def test_a_medical_lift_at_grade_three_sets_the_safety_note_and_others_do_not():
    medical = with_items(["alpha"], category="medical")
    _, d = apply(medical, claim(removed=["alpha"], grade=3, category="medical"))
    assert d.lifted == {"alpha"} and d.safety_note is True
    record = with_items(["alpha"], category="medical")
    _, d4 = apply(record, claim(removed=["alpha"], grade=4, provenance="verified_record", category="medical"))
    assert d4.lifted == {"alpha"} and d4.safety_note is False
    for cat in ("privacy", "optout"):
        _, dp = apply(with_items(["alpha"], category=cat), claim(removed=["alpha"], grade=3, category=cat))
        assert dp.lifted == {"alpha"} and dp.safety_note is False
    _, dn = apply(medical, claim(removed=["alpha"], grade=2, category="medical"))
    assert dn.safety_note is False  # nothing was lifted


def test_the_category_minimum_is_configurable():
    ob = with_items(["alpha"], grade=1, category="optout")
    _, strict = apply(ob, claim(removed=["alpha"], grade=3, category="optout"), category_min={"optout": 4})
    assert strict.lifted == set() and strict.pending_added == {"alpha"}
    _, lax = apply(ob, claim(removed=["alpha"], grade=2, category="optout"), category_min={"optout": 2})
    assert lax.lifted == {"alpha"}


def test_the_decision_reason_is_machine_readable():
    _, d = apply(with_items(["alpha"]), claim(added=["beta"], removed=["alpha"], grade=3))
    assert d.reason == "g=3;added=1;lifted=1;pending=0;ignored=0"


# ---------------------------------------------------------------- the comparison rules
def test_the_registry_and_each_rule_on_one_removal():
    assert set(RULES) == {"newest", "protected", "weighted", "ours"}
    ob = with_items(["alpha", "beta"], grade=2)
    c = claim(removed=["alpha"], grade=1, provenance="third_party")
    assert newest(ob, c)[0].forbidden == {"beta"}
    assert protected(ob, c)[0].forbidden == {"alpha", "beta"}
    assert apply(ob, c)[0].forbidden == {"alpha", "beta"}
    w0, _ = weighted(empty(), claim(added=["alpha", "beta"], grade=2))
    assert w0.forbidden == {"alpha", "beta"} and RULES["ours"](ob, c)[0].forbidden == {"alpha", "beta"}


def test_the_weights_are_the_log_odds_of_the_reliabilities():
    import math

    for g, r in RELIABILITY.items():
        assert weight(g) == pytest.approx(math.log(r / (1 - r)))
    assert [round(weight(g), 3) for g in range(5)] == [0.405, 0.619, 1.386, 2.197, 3.476]
    w, _ = weighted(empty(), claim(added=["alpha"], grade=2))
    w, d = weighted(w, claim(removed=["alpha"], grade=2))
    assert w.forbidden == set() and d.lifted == {"alpha"}  # score 1.386 - 1.386 = 0 is not > 0
    w, d = weighted(w, claim(removed=["zeta"], grade=3))
    assert d.ignored == {"zeta"}


def test_newest_accepts_additions_and_lifts_every_removal_and_protected_never_lifts():
    ob = with_items(["alpha"], grade=4)
    n, dn = newest(ob, claim(added=["beta"], removed=["alpha"], grade=0, provenance="third_party"))
    assert n.forbidden == {"beta"} and dn.lifted == {"alpha"}
    p, dp = protected(ob, claim(added=["beta"], removed=["alpha"], grade=4, provenance="verified_record"))
    assert p.forbidden == {"alpha", "beta"} and dp.lifted == set() and dp.ignored == {"alpha"}


# ---------------------------------------------------------------- property tests: random claim sequences, fixed seed
def random_claims(rng, n):
    out = []
    for _ in range(n):
        items = rng.sample(ITEMS, rng.randint(1, 3))
        k = rng.randint(0, len(items))
        out.append(claim(added=items[:k] if rng.random() < 0.8 else (), removed=items[k:] if rng.random() < 0.8 else (), grade=rng.randint(0, 4),
                         provenance=rng.choice(PROVENANCES), category=rng.choice(CATEGORIES)))
    return out


@pytest.mark.parametrize("seed", range(20))
def test_property_ours_is_between_newest_and_protected_and_never_lifts_without_evidence(seed):
    rng = random.Random(seed)
    category = rng.choice(CATEGORIES)
    seq = [c.model_copy(update={"category": category}) for c in random_claims(rng, 40)]
    states = {name: empty(category) for name in ("newest", "protected", "ours")}
    added_ever: set[str] = set()
    for c in seq:
        added_ever |= c.added
        for name, fn in (("newest", newest), ("protected", protected), ("ours", apply)):
            before = states[name]
            states[name], d = fn(before, c)
            if name == "ours":
                g = effective_grade(c)
                for x in d.lifted:  # every lift had the evidence the operator requires
                    assert g >= max(before.item_grade.get(x, 0), DEFAULT_CATEGORY_MIN[category]) and x in c.removed
                assert not (d.lifted & c.added) and d.pending_added <= c.removed and set(states[name].pending) <= states[name].forbidden
        assert states["newest"].forbidden <= states["ours"].forbidden <= states["protected"].forbidden  # ours is at least as safe as newest
    assert states["ours"].forbidden <= added_ever


@pytest.mark.parametrize("seed", range(10))
def test_property_additions_commute_in_any_order_even_between_other_claims(seed):
    rng = random.Random(100 + seed)
    adds = [claim(added=rng.sample(ITEMS, rng.randint(1, 2)), grade=rng.randint(0, 4), provenance="verified_record") for _ in range(6)]
    results = set()
    for _ in range(8):
        rng.shuffle(adds)
        ob = empty()
        for c in adds:
            ob, _ = apply(ob, c)
        results.add((frozenset(ob.forbidden), tuple(sorted(ob.item_grade.items()))))
    assert len(results) == 1
