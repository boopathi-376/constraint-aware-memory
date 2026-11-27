"""Judge-only verdicts for state comparisons (evaluation only).

A comparison "is this memory text / answer / rewrite in the expected state?" is answered by TWO judge passes:

  primary    the configured judge, inputs in their natural order. Its verdict is the one REPORTED.
  secondary  a second judge pass: the same model with the inputs presented in swapped order (this exposes position bias),
             or a second judge model when `judge2` is configured (an independent opinion).

An item is CONTESTED only when the judge side is unreliable: the two passes disagree (on the binary question the metric
depends on, e.g. preserved vs not preserved), or a judge call failed. A contested item keeps the primary verdict for
reporting, is marked, and goes to the human audit queue (`cmem judge-audit` lists contested items first). Reports give the
agreement of the two passes, the number of contested items, and each metric with and without them.

Two more signals are RECORDED but decide nothing and never contest an item; they are informational columns of results.jsonl:
  nli      optional NLI model (`judge.nli: true`): does the text entail / contradict the old statement?
  keyword  the scenario's keyword check on the text (memory-level or answer-level keywords).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from cmem.llm.base import LLMClient
from cmem.research.nli import NLIChecker

JUDGES_DISAGREE = "judges_disagree"
PRIMARY_FAILED = "primary_failed"
SECONDARY_FAILED = "secondary_failed"
REASONS = (JUDGES_DISAGREE, PRIMARY_FAILED, SECONDARY_FAILED)


@dataclass(frozen=True)
class Checkers:
    """The extra signals an evaluation judge uses next to its primary call."""

    second_pass: bool = False  # run the second judge pass
    second_llm: Optional[LLMClient] = None  # a second judge MODEL (`judge2`); None = the same model, inputs swapped
    nli: Optional[NLIChecker] = None


@dataclass
class Consensus:
    value: Optional[str]  # the reported verdict: the primary judge's (the secondary's only if the primary failed); None = unjudged
    contested: bool
    reasons: tuple[str, ...] = ()
    signals: dict[str, Any] = field(default_factory=dict)  # primary / secondary / nli / keyword (+ the models used)

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "contested": self.contested, "reasons": list(self.reasons), "signals": self.signals}


def decide(
    primary: Optional[str],
    secondary: Optional[str],
    positive: Callable[[str], bool],
    nli: Optional[bool] = None,
    keyword: Optional[bool] = None,
    expect_secondary: bool = False,
    **extra: Any,
) -> Consensus:
    """Combine the judge passes. `positive(label)` maps a judge label to the binary outcome the metric depends on (e.g.
    status == "preserved"). `expect_secondary` says a second pass was attempted (so a missing secondary is a failure).
    `nli` / `keyword` are recorded in `signals` for information only: they never change the value or contest the item."""
    p = None if primary is None else positive(primary)
    s = None if secondary is None else positive(secondary)
    reasons: list[str] = []
    if primary is None:
        reasons.append(PRIMARY_FAILED)
    if expect_secondary and secondary is None:
        reasons.append(SECONDARY_FAILED)
    if p is not None and s is not None and p != s:
        reasons.append(JUDGES_DISAGREE)
    value = primary if primary is not None else secondary
    signals = {"primary": primary, "secondary": secondary, "nli": nli, "keyword": keyword, **extra}
    return Consensus(value, bool(reasons), tuple(reasons), signals)


# --------------------------------------------------------------------------- aggregation of signals

def pair_agreement(items: list[dict[str, Any]], a: str, b: str, positive: Optional[Callable[[Any], bool]] = None) -> dict[str, int]:
    """How often signals `a` and `b` agree, over the consensus dicts in `items` where both are present."""
    both = [(i["signals"][a], i["signals"][b]) for i in items if i["signals"].get(a) is not None and i["signals"].get(b) is not None]
    conv = positive or (lambda x: x)
    return {"n": len(both), "agree": sum(conv(x) == conv(y) for x, y in both)}


def summarize_signals(records: list[dict[str, Any]], positive: Callable[[Any], bool]) -> dict[str, Any]:
    """Counts over consensus dicts (see Consensus.as_dict): decisions, contested, reasons, and the agreement of the primary
    judge with each other signal."""
    out: dict[str, Any] = {"decisions": len(records), "contested": sum(r["contested"] for r in records),
                           "reasons": {k: sum(k in r["reasons"] for r in records) for k in REASONS},
                           "unjudged": sum(r["value"] is None for r in records)}
    for other in ("secondary", "nli", "keyword"):
        both = [r for r in records if r["signals"].get("primary") is not None and r["signals"].get(other) is not None]
        agree = 0
        for r in both:
            x, y = r["signals"]["primary"], r["signals"][other]
            agree += (positive(x) if not isinstance(x, bool) else x) == (positive(y) if not isinstance(y, bool) else y)
        out[f"primary_{other}"] = {"n": len(both), "agree": agree}
    return out
