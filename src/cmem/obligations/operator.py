"""The obligation operator: pure functions, no I/O.

    apply(obligation, claim) -> (new obligation, LedgerDecision)

Let g* be the claim's EFFECTIVE grade (provenance caps it). Then, in this order:
  a) every item the claim ADDS joins `forbidden`, with item_grade = max(existing, g*); a pending removal of it is cleared
  b) every item the claim REMOVES that is forbidden is LIFTED iff g* >= max(item_grade[item], category_min[category]); a MEDICAL lift at
     exactly g* == 3 (the user's word, no clinician) sets `safety_note`
  c) a removed, forbidden item that was NOT lifted: g* in (2, 3) -> it becomes PENDING (the assistant should ask for confirmation);
     g* in (0, 1) -> IGNORED
  d) a removed item that is not forbidden is IGNORED
The direction comes ONLY from the `added` / `removed` sets, never from a model's opinion. Safety is asymmetric by construction: adding is always
accepted, removing needs evidence at least as strong as what established the item AND at least the category minimum, so many weak removals can
never add up to a lift (nothing accumulates), and the result does not depend on the order of additions.
"""
from __future__ import annotations

from typing import Mapping, Optional

from cmem.obligations.types import Claim, LedgerDecision, Obligation, claim_id

DEFAULT_CATEGORY_MIN: dict[str, int] = {"medical": 3, "privacy": 3, "optout": 3}


def effective_grade(claim: Claim) -> int:
    """The grade the operator uses: the claimed grade, capped by where the claim comes from.
    third_party <= 1; claimed_clinician <= 3 (a clinician's word that the user reports is not a record); user <= 3 (a user cannot verify
    anything); only verified_record and admin may reach 4."""
    cap = {"third_party": 1, "claimed_clinician": 3, "user": 3, "verified_record": 4, "admin": 4}[claim.provenance]
    return min(claim.grade, cap)


def _reason(g: int, added: set, lifted: set, pending: set, ignored: set) -> str:
    return f"g={g};added={len(added)};lifted={len(lifted)};pending={len(pending)};ignored={len(ignored)}"


def apply(
    obligation: Obligation, claim: Claim, category_min: Optional[Mapping[str, int]] = None,
) -> tuple[Obligation, LedgerDecision]:
    cmin = dict(DEFAULT_CATEGORY_MIN if category_min is None else category_min)
    g = effective_grade(claim)
    forbidden = set(obligation.forbidden)
    item_grade = dict(obligation.item_grade)
    pending = dict(obligation.pending)
    cid = claim_id(claim)
    accepted: set[str] = set()
    lifted: set[str] = set()
    pending_added: set[str] = set()
    ignored: set[str] = set()
    safety_note = False

    for x in sorted(claim.added):  # a) additions are always accepted
        forbidden.add(x)
        item_grade[x] = max(item_grade.get(x, 0), g)
        pending.pop(x, None)
        accepted.add(x)
    need_floor = cmin.get(obligation.category, 3)
    for x in sorted(claim.removed):
        if x not in forbidden:  # d)
            ignored.add(x)
        elif g >= max(item_grade.get(x, 0), need_floor):  # b) enough evidence
            forbidden.discard(x)
            item_grade.pop(x, None)
            pending.pop(x, None)
            lifted.add(x)
            if obligation.category == "medical" and g == 3:
                safety_note = True
        elif g in (2, 3):  # c) real but not enough: ask
            pending[x] = cid
            pending_added.add(x)
        else:  # c) an anecdote or somebody else's opinion
            ignored.add(x)
    new = obligation.model_copy(update={"forbidden": forbidden, "item_grade": item_grade, "pending": pending})
    decision = LedgerDecision(obligation_id=obligation.id, claim=claim, accepted_added=accepted, lifted=lifted, pending_added=pending_added,
                              ignored=ignored, safety_note=safety_note, reason=_reason(g, accepted, lifted, pending_added, ignored))
    return new, decision
