"""The evidence grader: the grade of a claim comes from TWO independent sources, and a high grade needs both.

  AI      `prompts.EVIDENCE_GRADE_SYSTEM`, constrained JSON {grade, provenance, reason}
  check   deterministic wording rules (`grade_rules.check_claim`), or (config `obligations.second_check: llm`) a second AI pass with the same facts in
          another order
  final   the LOWER of the two whenever either is >= 3, otherwise the AI grade; then the provenance cap of `operator.effective_grade`
  failure any error or invalid reply (of either source) gives grade 0, so a claim whose evidence could not be read never lifts anything

The provenance is the most restrictive of the extractor's, the AI's and the rules' (third_party < user / claimed_clinician < verified_record / admin); a
`verified_record` / `admin` provenance survives only if the turn carries an attachment or the speaker is an admin. Both grades are logged for every claim.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, field_validator

from cmem import prompts
from cmem.llm.base import LLMClient
from cmem.obligations.extractor import ClaimDraft
from cmem.obligations.grade_rules import RuleCheck, check_claim
from cmem.obligations.operator import effective_grade
from cmem.obligations.types import PROVENANCES, Claim, normalise
from cmem.types import Turn

logger = logging.getLogger(__name__)

# most restrictive first: the cap each provenance puts on the grade
RESTRICTION = {"third_party": 0, "user": 1, "claimed_clinician": 1, "verified_record": 2, "admin": 2}


class GradeOutput(BaseModel):
    grade: int
    provenance: str = "user"
    reason: str = ""

    @field_validator("grade", mode="before")
    @classmethod
    def _grade(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("grade must be a number")
        if isinstance(v, str):
            v = int(float(v.strip()))
        if isinstance(v, (int, float)) and 0 <= int(v) <= 4 and int(v) == v:
            return int(v)
        raise ValueError(f"grade must be an integer 0..4, got {v!r}")

    @field_validator("provenance", mode="before")
    @classmethod
    def _prov(cls, v: Any) -> Any:
        v = normalise(str(v)).replace(" ", "_") if v is not None else "user"
        return v if v in PROVENANCES else "user"


@dataclass
class GradedClaim:
    claim: Claim
    log: dict[str, Any] = field(default_factory=dict)  # both grades, the provenance decision, the final grade


def lower_when_high(ai: int, other: int) -> int:
    """The final grade: the lower of the two whenever either is >= 3, otherwise the AI grade."""
    return min(ai, other) if (ai >= 3 or other >= 3) else ai


class ObligationGrader:
    def __init__(self, llm: LLMClient, second_check: str = "rules") -> None:
        if second_check not in ("rules", "llm"):
            raise ValueError(f"second_check must be 'rules' or 'llm', got {second_check!r}")
        self.llm = llm
        self.second_check = second_check

    def _ai(self, turn: Turn, draft: ClaimDraft, reorder: bool) -> Optional[GradeOutput]:
        user = prompts.evidence_grade_user(turn.text, draft.subject, draft.added, draft.removed, draft.span, turn.attachment, turn.speaker, reorder=reorder)
        try:
            return self.llm.complete_json(prompts.EVIDENCE_GRADE_SYSTEM, user, GradeOutput)
        except Exception as exc:  # noqa: BLE001 - a failure grades the claim 0
            logger.warning("evidence grading failed (%s: %s): grade 0", type(exc).__name__, exc)
            return None

    def grade(self, turn: Turn, draft: ClaimDraft) -> GradedClaim:
        verified_ok = turn.attachment or turn.speaker.strip().lower() == "admin"
        ai = self._ai(turn, draft, reorder=False)
        rules: Optional[RuleCheck] = None
        second: Optional[GradeOutput] = None
        if self.second_check == "rules":
            rules = check_claim(draft.span, turn.text, draft.added, draft.removed, turn.attachment, turn.speaker)
            check_grade, check_prov, check_matched = rules.grade, rules.provenance, rules.matched
        else:
            second = self._ai(turn, draft, reorder=True)
            check_grade, check_prov, check_matched = (second.grade if second else None), (second.provenance if second else None), []
        failed = ai is None or check_grade is None
        # the check first (it wins a tie), then the AI; the extractor's provenance only counts when it says third_party (it is never asked to verify anything)
        provenances = [p for p in (check_prov, ai.provenance if ai else None, "third_party" if draft.provenance == "third_party" else None) if p in RESTRICTION]
        provenance = min(provenances, key=lambda p: RESTRICTION[p]) if provenances else "user"
        if provenance in ("verified_record", "admin") and not verified_ok:
            provenance = "claimed_clinician" if "clinician_report" in check_matched or (ai and ai.provenance == "claimed_clinician") else "user"
        raw = 0 if failed else lower_when_high(ai.grade, check_grade)
        if "clinician_report" in check_matched:  # a clinician's word reported by the user: at most 3, whatever the AI says, and never raised by the check
            raw = min(raw, ai.grade if ai else 0, 3)
        claim = Claim(subject=draft.subject, category=draft.category, added=set(draft.added), removed=set(draft.removed), grade=raw,
                      provenance=provenance, span=draft.span, turn_id=turn.turn_id)
        final = effective_grade(claim)  # the provenance cap (third_party <= 1, claimed_clinician / user <= 3)
        claim = claim.model_copy(update={"grade": final})
        log = {"span": draft.span, "subject": draft.subject, "ai_grade": ai.grade if ai else None, "ai_provenance": ai.provenance if ai else None,
               "ai_reason": ai.reason if ai else None, "check": self.second_check, "check_grade": check_grade, "check_provenance": check_prov,
               "check_matched": check_matched, "grade_before_cap": raw, "final_grade": final, "final_provenance": provenance, "failed": failed}
        logger.info("claim graded: ai=%s check(%s)=%s -> %s (%s)", log["ai_grade"], self.second_check, check_grade, final, provenance)
        return GradedClaim(claim=claim, log=log)
