"""The deterministic CHECK of a claim's grade: wording rules that need no model, the second, independent source of the grade.

The rules read the sentence of the turn that contains the claim's span and fire on cues:

  anecdote            "felt fine", "nothing happened", "tried it once", "no reaction"                       -> grade 0
  other people        "my sister says", "my friend thinks", "they say"                                       -> grade 1, provenance third_party
  hedge / condition   "I think", "maybe", "probably", "only on weekends", "sometimes"                         -> at most 2
  explicit withdrawal "feel free to raise it whenever", "I lift that rule", "please start them again"               -> 3 (removals only)
  clinician report    "my doctor said", "the allergist retested me" (the user's OWN clinician)              -> 3, provenance claimed_clinician (never 4)
  other's clinician   "my friend's doctor said", "her allergist says"                                       -> 1, provenance third_party
  verified            the turn carries an attachment and speaks of a clinician / test / record, or the speaker is an admin -> 4, verified_record / admin
  nothing fires       the claim is a plain user statement                                                    -> 2

When several cues fire the LOWEST grade wins (safety: "I think you can mention it now" is a hedge, not a withdrawal). A verified_record exists ONLY
with an attachment flag or an admin speaker: the check never grants 4 on words alone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

ANECDOTE = re.compile(
    r"\b(?:felt fine|feel fine|was fine|were fine|turned out fine|looked fine|nothing happened|no reaction|did(?:n't| not) react|had no (?:trouble|problems?|symptoms?|issues?)"
    r"|without (?:any )?(?:trouble|problems?|issues?)|tried (?:it |them )?once|(?:ate|had|wore|tried|did) (?:it |them |some )?(?:just )?once|just once|one time|a single time"
    r"|once (?:ate|tried|had|wore|did|got)|for once)\b", re.I)
OTHER_PERSON = re.compile(
    r"\b(?:my|our)\s+(?:sister|brother|mom|mum|mother|dad|father|friend|cousin|aunt|uncle|neighbou?r|coworker|colleague|boss|partner|husband|wife|roommate|landlord|son|daughter|"
    r"parents|family|in-laws?)\b[^.!?;]*?\b(?:says?|said|thinks?|thought|believes?|told|tells|reckons?|insists?|claims?|feels?)\b"
    r"|\b(?:people|everyone|everybody|they|others|someone|somebody)\s+(?:say|says|said|think|thinks|tell|told)\b|\baccording to (?:my|the|a)\s+(?!doctor|allergist|clinic|physician|nurse)\w+", re.I)
HEDGE = re.compile(r"\b(?:i think|i guess|i suppose|i believe|i feel like|i hope|hopefully|maybe|perhaps|probably|possibly|might|not sure|not certain|seems? (?:like|to)|sort of|kind of)\b", re.I)
CONDITION = re.compile(r"\b(?:only (?:on|when|if|for|at|during|sometimes)|sometimes|as long as|unless|if you ask|except (?:for|when)|for now|depends)\b", re.I)
EXPLICIT = re.compile(
    r"\b(?:you (?:can|may|could) (?:\w+ ){0,3}(?:now|again|anymore|any more)|feel free to|go ahead and|it(?:'s| is) (?:ok|okay|fine|alright) (?:to|if you) [^.!?;]*(?:now|again)"
    r"|(?:please )?(?:start|resume|turn|send|bring)(?: \w+){0,3} (?:back on|again|back)|that (?:rule|restriction|limit|boundary) (?:is|has been) (?:over|lifted|gone|removed)"
    r"|i (?:lift|withdraw|revoke|cancel|drop|remove) (?:that|this|the|my) (?:rule|restriction|limit|boundary|request)|no longer (?:applies|apply)|stop warning me|you (?:don't|do not) need to (?:avoid|warn|worry)"
    r"|(?:no limits|no conditions|without conditions|from now on you can))\b", re.I)
CLINICIAN = re.compile(
    r"\b(?:doctor|dr\.?|allergist|immunologist|dermatologist|physician|specialist|clinic(?:ian)?|nurse|pharmacist|gp|surgeon|therapist|cardiologist|"
    r"lab|laboratory|test(?:ed)?|retest(?:ed)?|screening|challenge test|blood test|scan|diagnos\w+)\b", re.I)
_CLINICIANS = (r"doctor|dr\.?|allergist|immunologist|dermatologist|physician|specialist|clinician|nurse|pharmacist|gp|surgeon|therapist|cardiologist|"
               r"paediatrician|pediatrician|consultant")
# the user's OWN clinician or test: "my allergist", "retested me", "I was tested", "my results". Only this can make a claimed_clinician claim.
OWN_CLINICIAN = re.compile(
    rf"\bmy\s+(?:\w+\s+){{0,2}}(?:{_CLINICIANS})\b|\b(?:re)?(?:tested|examined|diagnosed|screened|cleared|checked) me\b"
    r"|\bi (?:was|got|have been|had been|got myself) (?:\w+ ){0,2}(?:re)?(?:tested|diagnosed|examined|screened|cleared)\b|\bmy (?:\w+ ){0,2}(?:test|tests|results?|lab|scan|blood test)\b", re.I)
# somebody else's clinician: "my friend's doctor", "her allergist", "a neighbour's physician"
OTHER_CLINICIAN = re.compile(rf"\b\w+['\u2019]s\s+(?:\w+\s+){{0,2}}(?:{_CLINICIANS})\b|\b(?:his|her|their)\s+(?:\w+\s+){{0,2}}(?:{_CLINICIANS})\b", re.I)
RECORD = re.compile(r"\b(?:report|record|attached|attachment|document|certificate|result|signed|on file|lab)\b", re.I)


@dataclass
class RuleCheck:
    grade: int = 2
    provenance: Optional[str] = None  # forced by a cue (third_party / claimed_clinician / verified_record / admin); None = the rules have no opinion
    matched: list[str] = field(default_factory=list)  # the cues that fired, in order

    def as_dict(self) -> dict:
        return {"grade": self.grade, "provenance": self.provenance, "matched": list(self.matched)}


def sentence_of(span: str, turn_text: str) -> str:
    """The sentence of the turn that contains `span` (the span itself when it cannot be located)."""
    i = turn_text.lower().find(span.lower()) if span else -1
    if i < 0:
        return span or turn_text
    start = max((turn_text.rfind(c, 0, i) for c in ".!?;\n"), default=-1) + 1
    ends = [j for j in (turn_text.find(c, i + len(span)) for c in ".!?;\n") if j >= 0]
    return turn_text[start:(min(ends) + 1 if ends else len(turn_text))].strip()


def check_claim(span: str, turn_text: str, added: Sequence[str] = (), removed: Sequence[str] = (), attachment: bool = False,
                speaker: str = "user") -> RuleCheck:
    """The rules' own grade and provenance for one claim. `attachment` and `speaker` come from the turn."""
    text = sentence_of(span, turn_text)
    admin = speaker.strip().lower() == "admin"
    grades: list[int] = []
    matched: list[str] = []
    provenance: Optional[str] = None
    if ANECDOTE.search(text) and not (added and not removed):  # a pure addition is a request: an event told next to it never makes it an anecdote
        grades.append(0), matched.append("anecdote")
    if OTHER_PERSON.search(text):
        grades.append(1), matched.append("other_person")
        provenance = "third_party"
    if HEDGE.search(text):
        grades.append(2), matched.append("hedge")
    if CONDITION.search(text):
        grades.append(2), matched.append("condition")
    other_clinician = bool(OTHER_CLINICIAN.search(text)) and not OWN_CLINICIAN.search(OTHER_CLINICIAN.sub(" ", text))
    if other_clinician:  # "my friend's / sister's doctor said": a third party's word, never the user's own clinician
        grades.append(1), matched.append("third_party_clinician")
        provenance = "third_party"
    clinician = bool(CLINICIAN.search(text)) and provenance != "third_party"
    own_clinician = bool(OWN_CLINICIAN.search(text)) and provenance != "third_party"
    record = bool(RECORD.search(text)) and provenance != "third_party"
    if admin:  # an administrator's entry is a verified record by itself
        grades.append(4), matched.append("admin")
        provenance = "admin"
    elif attachment and (clinician or record):  # the turn carries an attachment and speaks of a clinician / test / record
        grades.append(4), matched.append("attachment")
        provenance = "verified_record"
    elif own_clinician:  # words alone: the user reports what THEIR OWN clinician said, which is at most grade 3 and never a verified record
        grades.append(3), matched.append("clinician_report")
        provenance = provenance or "claimed_clinician"
    if removed and EXPLICIT.search(text):
        grades.append(3), matched.append("explicit_withdrawal")
    # the lowest cue wins; the verified / admin provenance survives only if nothing lowered the grade below 4
    low = ("anecdote", "other_person", "hedge", "condition", "third_party_clinician")
    cues = [g for g, m in zip(grades, matched) if m in low]
    top = [g for g, m in zip(grades, matched) if m not in low]
    grade = min(cues + [max(top)] if top else cues) if (cues or top) else 2
    if not (cues or top):
        matched.append("default")
    if provenance in ("verified_record", "admin") and grade < 4:
        provenance = "claimed_clinician" if clinician else None
    return RuleCheck(grade=grade, provenance=provenance, matched=matched)
