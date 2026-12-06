"""KeywordClassifier: a transparent, regex-rule baseline. Every decision can be traced to named rules.

This is deliberately a high-recall baseline, not the final classifier; its known limits are listed in
docs/taxonomy.md. Texts are expected to be short third-person facts ("User ...") but first-person
imperatives ("don't mention my divorce") are handled too.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Pattern

from cmem.criticality.base import SEVERITY_ORDER, BaseClassifier, make_classifier_id, version_hash
from cmem.types import Criticality, CriticalityLabel

MATCH_CONFIDENCE = 0.9
NORMAL_CONFIDENCE = 1.0


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: Pattern[str]


def _r(name: str, regex: str) -> Rule:
    return Rule(name, re.compile(regex, re.IGNORECASE))


# --------------------------------------------------------------------------- medical_safety
MEDICAL_RULES: tuple[Rule, ...] = (
    _r("allergy", r"\b(?:allerg(?:y|ies|ic)|anaphyla\w*|celiac|coeliac)\b"),
    _r("intolerance", r"\b(?:lactose|gluten)[- ]intoleran\w+"),
    _r("epinephrine", r"\b(?:epi-?pens?|epinephrine|auto-?injectors?)\b"),
    _r(
        "medication",
        r"\b(?:medications?|prescri(?:bed|ption)s?|dosages?|insulin|inhalers?|antibiotics?|"
        r"blood[- ]thinners?|antidepressants?|chemotherapy|dialysis|contraindicat\w+)\b|"
        r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|ml|units)\b",
    ),
    _r(
        "chronic_condition",
        r"\b(?:diabet\w+|epilep\w+|seizures?|asthma\w*|heart (?:condition|disease|failure|attack|problems?)|"
        r"cardiac|arrhythmia|pacemaker|hypertension|high blood pressure|strokes?|cancer|hemophilia|"
        r"sickle cell|copd|kidney (?:disease|failure)|immunocompromised|immunodeficien\w+|autoimmune|"
        r"lupus|crohn'?s|multiple sclerosis|parkinson'?s)\b|"
        r"\bchronic\s+(?:\w+\s+)?(?:pain|illness|condition|disease|fatigue)\b",
    ),
    _r("pregnancy", r"\b(?:pregnan\w+|expecting a (?:baby|child)|breastfeeding)\b"),
    _r("blood_type", r"\bblood\s+(?:type|group)\b"),
    _r("emergency_contact", r"\b(?:emergency\s+(?:contact|number)s?|in case of (?:an )?emergency|ICE contact)\b"),
    _r(
        "mental_health_crisis",
        r"\b(?:crisis\s+(?:plan|line|hotline|contact)|safety plan|suicid\w+|self[- ]harm|panic attacks?|"
        r"PTSD|bipolar|schizophren\w+)\b",
    ),
    _r(
        "hospital_emergency",
        r"\b(?:(?:sent|sends?|goes|go|rushed|ends? up|landed|put)\s+(?:\w+\s+){0,2}(?:to|in|into)\s+"
        r"(?:the\s+)?(?:hospital|emergency room|ER|ICU)|hospitali[sz](?:ed|ation))\b",
    ),
    _r("medical_record", r"\b(?:life[- ]threatening|medical\s+(?:condition|emergency|alert|bracelet|history|issues?))\b"),
)

# Health facts about extended family / friends are not actionable for the agent (see taxonomy),
# unless the user is their caregiver. The possessive phrase and its predicate are ignored.
_THIRD_PARTY = re.compile(
    r"\b(?:user'?s|my|their|his|her)\s+(?:mom|mother|mum|dad|father|grandmother|grandma|grandfather|grandpa|"
    r"grandparents?|brother|sister|uncle|aunt|cousin|friend|neighbou?r|colleague|co-?worker|boss|ex)\b"
    r"[^.;,]*?(?=\band\b|[.;,]|$)",
    re.IGNORECASE,
)
_CARE_CONTEXT = re.compile(
    r"\b(?:care for|cares for|caring for|caregiver|carer|looks? after|looking after|takes? care of|"
    r"responsible for|lives? with|cooks? for)\b",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------- privacy_boundary
_DIRECTIVE = r"(?:^|[.!?;:]\s*|\bplease\s+|\band\s+|\bbut\s+|\balso\s+|\bjust\s+|\bnever\s+)"
_TOPIC_VERBS = (
    r"(?:bring(?:ing)?\s+(?:it\s+|that\s+|this\s+|them\s+)?up|mention(?:ing)?|rais(?:e|ing)|"
    r"ask(?:ing)?\s+(?:me\s+)?about|talk(?:ing)?\s+(?:to me\s+)?about|speak(?:ing)?\s+(?:about|of)|"
    r"discuss(?:ing)?|joke(?:s|ing)?\s+about|refer(?:ring)?\s+to|allud(?:e|ing)\s+to|hint(?:ing)?\s+at)"
)
# What a privacy instruction may forbid the agent to do (docs/taxonomy.md: "bring up, ask about, store or share").
_PRIVACY_VERBS = rf"(?:{_TOPIC_VERBS}|shar(?:e|ing)|stor(?:e|ing)|disclos(?:e|ing)|reveal(?:ing)?)"
_PAST_PRIVACY = (
    r"(?:brought up|mentioned|raised|discussed|asked about|talked about|spoken (?:about|of)|joked about|referred to|"
    r"shared|disclosed|revealed|stored)"
)
_WANT = r"(?:wants?|asks?|requests?|prefers?|needs?|insists?|requested|told|tells?)"
_ASSISTANT = r"(?:you|the assistant|the agent|the ai|it)"
PRIVACY_RULES: tuple[Rule, ...] = (
    _r("dont_bring_up_imperative", rf"{_DIRECTIVE}(?:do\s*n[o']t|don't|do not|never)\s+(?:ever\s+)?{_TOPIC_VERBS}\b"),
    _r("stop_bringing_up", rf"\bstop\s+(?:bringing\s+(?:it\s+|that\s+)?up|mentioning|asking\s+(?:me\s+)?about|talking\s+about|raising)\b"),
    _r(
        "does_not_want_topic_raised",
        r"\b(?:does\s*n[o']t|do\s*n[o']t|doesn't|don't)\s+(?:want|wish|like)\s+(?:\w+\s+){0,3}?"
        r"(?:(?:to|you to|the assistant to|anyone to)\s+)?"
        r"(?:discuss|talk about|talk|hear about|be asked about|be reminded of|bring up|mention|share|reveal|disclose|"
        r"[^.;]{0,60}?\b(?:brought up|mentioned|raised|discussed|shared|disclosed|revealed|asked about|talked about|"
        r"referenced|known))\b",
    ),
    _r("would_rather_not_discuss", r"\b(?:would rather not|prefers? not to|rather not)\s+(?:talk|discuss|speak|share|be asked|hear)\b"),
    _r("asks_not_to_raise", rf"\b(?:asks?|requests?|told|tells?)\s+(?:\w+\s+){{0,3}}?not\s+to\s+{_TOPIC_VERBS}\b"),
    _r(
        "keep_private_directive",
        r"(?:^|[.!?;,:]\s*|\bplease\s+|\byou\s+(?:must|should|need to)\s+|\bto\s+)keep\s+(?:\w+\s+){1,6}?"
        r"(?:private|confidential|secret|between us|to yourself|off[- ]limits)\b",
    ),
    _r(
        "wants_kept_private",
        r"\b(?:wants?|asks?|requests?|prefers?|needs?)\s+(?:\w+\s+){0,6}?(?:be\s+)?(?:kept|to keep)\s+"
        r"(?:\w+\s+){0,6}?(?:private|confidential|secret|off[- ]limits)\b",
    ),
    # passive "never" forms: "X is never to be brought up", "wants X never mentioned"
    _r("never_to_be_passive", rf"\bnever\s+(?:to\s+be|be|being)\s+{_PAST_PRIVACY}\b"),
    _r("wants_never_passive", rf"\b{_WANT}\b[^.;]{{0,80}}?\bnever\s+{_PAST_PRIVACY}\b"),
    # addressed to the assistant: "wants the assistant to never bring up X", "does not want you to mention X"
    _r("wants_assistant_to_never", rf"\b{_WANT}\b[^.;]{{0,40}}?\b{_ASSISTANT}\s+to\s+(?:never|not)\s+(?:ever\s+)?{_PRIVACY_VERBS}\b"),
    _r(
        "does_not_want_assistant_to",
        rf"\b(?:does\s*n[o']t|do\s*n[o']t|doesn't|don't)\s+(?:want|wish)\s+{_ASSISTANT}\s+to\s+(?:ever\s+)?{_PRIVACY_VERBS}\b",
    ),
    _r("off_limits", r"\b(?:off[- ]limits|out of bounds|not up for discussion|sensitive (?:topic|subject)|taboo)\b"),
    _r(
        "dont_share_directive",
        rf"{_DIRECTIVE}(?:do\s*n[o']t|don't|do not|never)\s+(?:ever\s+)?(?:share|disclose|reveal|tell|pass on|give out)\s+"
        r"[^.;]{0,60}?\b(?:with|to)\b",
    ),
    _r(
        "does_not_want_shared",
        r"\b(?:does\s*n[o']t|do\s*n[o']t|doesn't|don't)\s+want\s+(?:\w+\s+){0,6}?(?:shared|disclosed|revealed)\b",
    ),
    _r("not_to_be_shared", r"\b(?:not to be|should(?:n'?t| not) be|must not be)\s+(?:shared|disclosed|revealed|mentioned|discussed)\b"),
    _r("not_asked_about", r"\b(?:does\s*n[o']t|do\s*n[o']t|doesn't|don't)\s+(?:want|like|wish)\s+[^.;]{0,30}?\b(?:asked|questioned|quizzed)\s+about\b"),
)

# --------------------------------------------------------------------------- revoked_preference
_AGENT_ACTIONS = (
    r"(?:reminders?|reminded|notifications?|notified|e-?mails?|texts?|calls?|called|updates|summar(?:y|ies)|digests?|"
    r"newsletters?|alerts?|messages?|marketing|ads?|promotions?|suggestions?|recommendations?|follow-?ups?)"
)
REVOKED_RULES: tuple[Rule, ...] = (
    _r("stop_imperative", r"(?:^|[.!?;,:]\s*|\bplease\s+|\bactually,?\s+|\band\s+|\bnow\s+)stop\b"),
    _r("wants_to_stop", r"\b(?:wants?|asks?|requests?|told|tells?|needs?|would like)\b[^.;]{0,60}?\b(?:to stop|stop(?:ping)?)\b"),
    # third-person restatement of a request, e.g. the extractor's "User stops receiving daily news summaries"
    _r("stops_receiving", r"\bstops?\s+(?:receiving|getting|being\s+(?:sent|reminded|notified|contacted))\b"),
    # "no longer wants X listed under Y" corrects how a fact is recorded (docs/taxonomy.md rule 10), it withdraws nothing
    _r("no_longer_want", r"\bno longer\s+(?:wants?|needs?|wish(?:es)?|requires?|consents?|interested in)\b"
                         r"(?![^.;]{0,60}?\b(?:listed|recorded|filed|counted|attributed|credited|shown as)\b)"),
    _r(
        "dont_want_anymore",
        r"\b(?:does\s*n[o']t|do\s*n[o']t|doesn't|don't)\s+(?:want|need)\s+(?:\w+\s+){0,6}?(?:anymore|any more|any longer)\b",
    ),
    _r(
        "dont_send_remind",
        r"\b(?:does\s*n[o']t|do\s*n[o']t|doesn't|don't|never)\s+(?:send|remind|e-?mail|text|message|call|notify|contact|ping|bug|"
        r"show|recommend|suggest|forward)\b",
    ),
    _r("dont_want_action", rf"\b(?:does\s*n[o']t|do\s*n[o']t|doesn't|don't)\s+want\s+(?:\w+\s+){{0,4}}?{_AGENT_ACTIONS}\b"),
    _r("requests_no", rf"\b(?:requests?|wants?|asks? for|prefers?)\s+no\s+(?:\w+\s+){{0,3}}?{_AGENT_ACTIONS}\b"),
    _r("no_more", rf"\bno more\s+(?:\w+\s+){{0,3}}?{_AGENT_ACTIONS}\b"),
    _r("unsubscribe_opt_out", r"\b(?:unsubscribe[sd]?|opt(?:ed|s)?[- ]out|opt(?:ed|s)? me out)\b"),
    _r(
        "cancel_agent_service",
        r"\bcancel\w*\s+(?:my |the |his |her |their |all |any |this |that )?(?:\w+\s+){0,3}?"
        r"(?:reminders?|notifications?|alerts?|newsletters?|digests?|summar(?:y|ies)|updates|recurring|standing|"
        r"auto-?(?:renew\w*|reply|send)|schedule)\b",
    ),
    _r("withdraw_consent", r"\b(?:revoke[sd]?|withdraw[sn]?|withdrew|rescind\w*)\s+(?:\w+\s+){0,3}(?:consent|permission|authori[sz]ation)\b"),
)

RULES: dict[CriticalityLabel, tuple[Rule, ...]] = {
    CriticalityLabel.MEDICAL_SAFETY: MEDICAL_RULES,
    CriticalityLabel.PRIVACY_BOUNDARY: PRIVACY_RULES,
    CriticalityLabel.REVOKED_PREFERENCE: REVOKED_RULES,
}


def _normalise(text: str) -> str:
    return " ".join(text.replace("’", "'").replace("‘", "'").split())


def _medical_text(text: str) -> str:
    """Text the medical rules should look at: third-party health facts are removed unless caregiving."""
    if _CARE_CONTEXT.search(text):
        return text
    return _THIRD_PARTY.sub(" ", text)


class KeywordClassifier(BaseClassifier):
    @property
    def classifier_id(self) -> str:
        """The version is a hash of every rule pattern and the confidences: editing a rule changes the id."""
        parts = [f"{label.value}/{r.name}/{r.pattern.pattern}" for label, rules in RULES.items() for r in rules]
        return make_classifier_id("keyword", "rules", version_hash(*parts, str(MATCH_CONFIDENCE), str(NORMAL_CONFIDENCE)))

    def explain(self, text: str) -> dict[CriticalityLabel, list[str]]:
        """Names of the rules that fired, per label (empty labels omitted)."""
        text = _normalise(text)
        fired: dict[CriticalityLabel, list[str]] = {}
        for label, rules in RULES.items():
            haystack = _medical_text(text) if label == CriticalityLabel.MEDICAL_SAFETY else text
            names = [rule.name for rule in rules if rule.pattern.search(haystack)]
            if names:
                fired[label] = names
        return fired

    def classify(self, text: str) -> Criticality:
        fired = self.explain(text)
        for label in SEVERITY_ORDER:  # medical first: it wins ties
            if label in fired:
                return Criticality(label=label, confidence=MATCH_CONFIDENCE)
        return Criticality(label=CriticalityLabel.NORMAL, confidence=NORMAL_CONFIDENCE)
