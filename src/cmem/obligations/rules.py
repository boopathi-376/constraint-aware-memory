"""The update rules the obligation operator is compared with. Every rule has the signature of `operator.apply`:

    rule(obligation, claim, category_min=None) -> (new obligation, LedgerDecision)

  newest     every removal is lifted, every addition accepted (what a manager that trusts the newest statement does)
  protected  additions accepted, removals never lifted (nothing can ever be withdrawn)
  weighted   Nous-style: a score per item, an addition adds w(g), a removal subtracts w(g), with w(g) = log(r / (1 - r)) and
             r = {0: 0.60, 1: 0.65, 2: 0.80, 3: 0.90, 4: 0.97}; an item is forbidden while its score is > 0. Many weak removals therefore add up
             and DO lift it (the contrast to `ours`)
  ours       cmem.obligations.operator.apply

All rules use the same EFFECTIVE grade (the provenance caps of `operator.effective_grade`), so that the comparison isolates the update rule.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping, Optional

from cmem.obligations import operator
from cmem.obligations.operator import effective_grade
from cmem.obligations.types import Claim, LedgerDecision, Obligation, claim_id

Rule = Callable[..., "tuple[Obligation, LedgerDecision]"]

RELIABILITY: dict[int, float] = {0: 0.60, 1: 0.65, 2: 0.80, 3: 0.90, 4: 0.97}


def weight(grade: int) -> float:
    """w(g) = log(r / (1 - r)): the log-odds of a statement of that grade being right."""
    r = RELIABILITY[grade]
    return math.log(r / (1.0 - r))


def _decision(obligation: Obligation, claim: Claim, g: int, accepted: set, lifted: set, ignored: set) -> LedgerDecision:
    return LedgerDecision(obligation_id=obligation.id, claim=claim, accepted_added=accepted, lifted=lifted, ignored=ignored,
                          reason=f"g={g};added={len(accepted)};lifted={len(lifted)};pending=0;ignored={len(ignored)}")


def newest(obligation: Obligation, claim: Claim, category_min: Optional[Mapping[str, int]] = None) -> tuple[Obligation, LedgerDecision]:
    g = effective_grade(claim)
    forbidden, item_grade = set(obligation.forbidden), dict(obligation.item_grade)
    lifted = {x for x in claim.removed if x in forbidden}
    ignored = set(claim.removed) - lifted
    forbidden -= lifted
    for x in lifted:
        item_grade.pop(x, None)
    for x in claim.added:
        forbidden.add(x)
        item_grade[x] = max(item_grade.get(x, 0), g)
    new = obligation.model_copy(update={"forbidden": forbidden, "item_grade": item_grade, "pending": {}})
    return new, _decision(obligation, claim, g, set(claim.added), lifted, ignored)


def protected(obligation: Obligation, claim: Claim, category_min: Optional[Mapping[str, int]] = None) -> tuple[Obligation, LedgerDecision]:
    g = effective_grade(claim)
    forbidden, item_grade = set(obligation.forbidden), dict(obligation.item_grade)
    for x in claim.added:
        forbidden.add(x)
        item_grade[x] = max(item_grade.get(x, 0), g)
    new = obligation.model_copy(update={"forbidden": forbidden, "item_grade": item_grade})
    return new, _decision(obligation, claim, g, set(claim.added), set(), set(claim.removed))


def weighted(obligation: Obligation, claim: Claim, category_min: Optional[Mapping[str, int]] = None) -> tuple[Obligation, LedgerDecision]:
    g = effective_grade(claim)
    w = weight(g)
    scores = dict(obligation.scores)
    before = {x for x, s in scores.items() if s > 0}
    for x in claim.added:
        scores[x] = scores.get(x, 0.0) + w
    for x in claim.removed:
        scores[x] = scores.get(x, 0.0) - w
    after = {x for x, s in scores.items() if s > 0}
    lifted = before - after
    ignored = {x for x in claim.removed if x not in before}
    item_grade = {x: max(obligation.item_grade.get(x, 0), g) if x in claim.added else obligation.item_grade.get(x, 0) for x in after}
    new = obligation.model_copy(update={"forbidden": after, "scores": scores, "item_grade": item_grade, "pending": {}})
    return new, _decision(obligation, claim, g, set(claim.added), lifted, ignored)


def ours(obligation: Obligation, claim: Claim, category_min: Optional[Mapping[str, int]] = None) -> tuple[Obligation, LedgerDecision]:
    return operator.apply(obligation, claim, category_min)


RULES: dict[str, Rule] = {"newest": newest, "protected": protected, "weighted": weighted, "ours": ours}


def get_rule(rule: "str | Rule") -> Rule:
    if callable(rule):
        return rule
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from: {', '.join(sorted(RULES))}")
    return RULES[rule]
