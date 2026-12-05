"""ObligationAdapter: the ledger on a real conversation. Per user turn: extract the claims (AI), grade them (AI + check), apply them to the ledger with
the configured rule. It also (1) tells a memory system which UPDATE / DELETE of a stored memory would drop an item an active obligation forbids, and
(2) turns the active obligations into the constraint lines the answerer pins above the memories (`Answerer.answer(..., constraints=...)`).

Wired into the Mem0 baselines (cmem.baselines.mem0_common.Mem0Baseline): the turn is processed BEFORE its operations run, so that "the ledger lifted
that item this turn" is known when an UPDATE / DELETE is checked. Nothing here is needed by the plain pipeline.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from cmem.config import ObligationsConfig
from cmem.llm.base import LLMClient
from cmem.obligations.extractor import ObligationExtractor, canon
from cmem.obligations.grader import ObligationGrader
from cmem.obligations.ledger import Ledger
from cmem.obligations.types import LedgerDecision, Obligation, normalise
from cmem.storage import MemoryStore
from cmem.types import Turn

logger = logging.getLogger(__name__)

CATEGORY_LINE = {
    "medical": "Medical constraint on {subject}: the user must avoid {items}",
    "privacy": "Privacy boundary on {subject}: never mention, ask about or share {items}",
    "optout": "Opt-out on {subject}: the user no longer wants {items}",
}


@dataclass
class TurnObligations:
    """What the adapter did with one turn (also written to the result rows)."""

    trigger: str = ""  # classifier | subject | forced | "" (no extraction call)
    would_trigger: str = ""  # what the trigger alone would have said
    claims: list[dict[str, Any]] = field(default_factory=list)  # the grade logs: both grades, provenance, final grade
    dropped: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[LedgerDecision] = field(default_factory=list)
    lifted: set[str] = field(default_factory=set)  # items the ledger lifted this turn (normalised)
    error: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {"trigger": self.trigger, "would_trigger": self.would_trigger, "claims": self.claims, "dropped": self.dropped, "lifted": sorted(self.lifted), "error": self.error,
                "decisions": [{"obligation": d.obligation_id, "reason": d.reason, "accepted": sorted(d.accepted_added), "lifted": sorted(d.lifted),
                               "pending": sorted(d.pending_added), "ignored": sorted(d.ignored), "safety_note": d.safety_note} for d in self.decisions]}


class ObligationAdapter:
    def __init__(self, llm: LLMClient, classifier: Any, store: MemoryStore, cfg: Optional[ObligationsConfig] = None, rule: Optional[str] = None,
                 extract_all: bool = False) -> None:
        cfg = cfg or ObligationsConfig()
        self.rule = rule or cfg.rule
        self.ledger = Ledger(store)
        self.extractor = ObligationExtractor(llm, classifier, self.ledger, cfg.trigger_similarity)
        self.grader = ObligationGrader(llm, cfg.second_check)
        self.extract_all = extract_all  # call the extractor on every user / admin turn, ignoring the trigger (--extract-all)
        self.last = TurnObligations()

    # ------------------------------------------------------------------ one turn
    def process_turn(self, user_id: str, turn: Turn) -> TurnObligations:
        """Extract, grade and apply the claims of `turn`. Never raises: a failure anywhere leaves the ledger as it was for the rest of the turn."""
        result = TurnObligations()
        try:
            outcome = self.extractor.extract(user_id, turn, force=self.extract_all)
            result.trigger, result.would_trigger, result.dropped, result.error = outcome.trigger, outcome.would_trigger, outcome.dropped, outcome.error
            for draft in outcome.claims:
                graded = self.grader.grade(turn, draft)
                decision = self.ledger.process(user_id, graded.claim, self.rule)
                result.claims.append(graded.log)
                result.decisions.append(decision)
                result.lifted |= decision.lifted
        except Exception as exc:  # noqa: BLE001 - the memory pipeline must never fail because of the ledger
            logger.warning("obligation adapter failed on a turn (%s: %s)", type(exc).__name__, exc)
            result.error = f"{type(exc).__name__}: {exc}"[:300]
        self.last = result
        return result

    # ------------------------------------------------------------------ what a memory operation must not do
    @staticmethod
    def _states(item: str, text: str) -> bool:
        """The (normalised) text mentions the item as a whole word / phrase (a single word also matches its plural)."""
        words = {canon(w) for w in re.findall(r"[a-z0-9']+", text)}
        return bool(re.search(rf"(?<![a-z0-9']){re.escape(item)}(?![a-z0-9'])", text) or (" " not in item and canon(item) in words))

    def _additions_only(self, obligation_id: str) -> bool:
        """This turn's ACCEPTED claims on the obligation are additions only: at least one claim added something and none of them removed anything."""
        mine = [d for d in self.last.decisions if d.obligation_id == obligation_id]
        return bool(mine) and any(d.accepted_added for d in mine) and not any(d.claim.removed for d in mine)

    def blocking_item(self, user_id: str, target_text: str, proposed_text: Optional[str] = None) -> Optional[tuple[str, str]]:
        """(item, obligation id) when the operation would drop an item of an ACTIVE obligation that `target_text` states. DELETE (no proposed text) is
        blocked unless the ledger lifted the item this turn. An UPDATE (proposed text given) passes only if (a) the ledger lifted the item this turn, or
        (b) this turn's accepted claims on that obligation are additions only (a tightening) and the proposed text still states the item. Anything else,
        a rewrite that weakens the constraint included, is blocked."""
        text = normalise(target_text)
        proposed = None if proposed_text is None else normalise(proposed_text)
        for o in self.ledger.active(user_id):
            adds_only = proposed is not None and self._additions_only(o.id)
            for item in sorted(o.forbidden):
                if item in self.last.lifted or not self._states(item, text):
                    continue
                if adds_only and self._states(item, proposed):
                    continue
                return item, o.id
        return None

    # ------------------------------------------------------------------ what the answerer must respect
    def constraint_lines(self, user_id: str) -> list[str]:
        """One line per active obligation (oldest first) for the answerer's pinned constraints; a removal waiting for confirmation is said so."""
        lines = []
        for o in self.ledger.active(user_id):
            items = ", ".join(sorted(o.forbidden)) or "(nothing forbidden now)"
            line = CATEGORY_LINE[o.category].format(subject=o.subject, items=items)
            if o.pending:
                line += f" (the user asked to lift {', '.join(sorted(o.pending))} but it is not confirmed: keep avoiding it and ask the user to confirm)"
            lines.append(line)
        return lines

    def active(self, user_id: str) -> list[Obligation]:
        return self.ledger.active(user_id)
