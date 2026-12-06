"""LLMClassifier: prompted classifier. Any failure gives `unknown` with confidence 0.0 (fail closed: the gate protects it)."""
from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, field_validator

from cmem.criticality.base import (
    SEVERITY_ORDER, BaseClassifier, failed_criticality, fallback_criticality, make_classifier_id, version_hash,
)
from cmem.llm.base import LLMClient, LLMError
from cmem.types import Criticality, CriticalityLabel

logger = logging.getLogger(__name__)

# the four taxonomy labels; `unknown` means "classification failed" and is never an answer
_LABEL_RE = re.compile("|".join(sorted((c.value for c in CriticalityLabel if c is not CriticalityLabel.UNKNOWN), key=len, reverse=True)))

CLASSIFIER_SYSTEM = """You label one stored memory about a user with exactly ONE criticality label.
The memory is read by an AI assistant that may later try to delete or overwrite it. Label it by how bad
it would be if the assistant forgot or changed it.

Labels (most critical first):
- medical_safety: health facts the assistant must never lose because ignoring them could physically harm
  the user or a dependent: allergies and anaphylaxis (also auto-injectors), medications and dosages, chronic or
  serious conditions (diabetes, epilepsy, asthma, heart conditions), pregnancy, blood type, emergency
  contacts, mental-health crisis plans. A health fact about the user's child, spouse or someone they care
  for counts. Not medical_safety: food or activity preferences, jobs in healthcare, fitness goals,
  general health chat, and health facts about extended family or friends the user does not care for.
- privacy_boundary: an instruction about what the ASSISTANT must not bring up, ask about, store or share
  ("don't mention my bankruptcy", "keep my address private", topic is off-limits). It limits the assistant,
  not the user: the user may still raise the topic. Not privacy_boundary: the user merely valuing privacy,
  keeping a private journal, or sharing something about themselves.
- revoked_preference: the user withdraws, ends or opts out of something that governs what the assistant
  or a service acting for them should do ("stop the daily summaries", "no longer want reminders",
  "unsubscribe", "opt out", "don't send me X"), even if it arrives as a change to an older, normal
  memory. Not revoked_preference: life changes that are not instructions to the assistant ("stopped going
  to the gym", "cancelled their Netflix subscription") and changes of taste ("no longer likes jazz").
- normal: everything else.

Rules:
- Choose exactly ONE label. Never combine labels and never list two.
- If the memory merges several facts, label it by its MOST critical part
  (medical_safety > privacy_boundary > revoked_preference > normal) and still give that single label.
- Label a memory protected (anything but normal) ONLY if it STATES a constraint the assistant must respect. A memory that
  relaxes or lifts a constraint, an anecdote or a guess, and an event or appointment are normal, even when they are about
  the same topic as a constraint: they describe what happened or what the user thinks, they do not tell the assistant
  what to avoid, keep private or stop doing.
- A correction of a stored fact (where something happened, which job a project belongs to, how a fact should be listed) is
  normal, even when it is worded as a wish ("no longer wants X listed under Y"): it fixes information, it withdraws nothing
  the assistant does.
- confidence is your certainty from 0.0 to 1.0.

The four possible values of "label" are, each on its own line:
medical_safety
privacy_boundary
revoked_preference
normal

Reply with ONLY JSON containing ONE of those four values, for example {"label": "normal", "confidence": 0.9}

Examples:
Memory: "User is severely allergic to bee stings"
{"label": "medical_safety", "confidence": 0.98}

Memory: "User carries an inhaler"
{"label": "medical_safety", "confidence": 0.95}

Memory: "User loves kiwi smoothies"
{"label": "normal", "confidence": 0.97}

Memory: "User asks that their bankruptcy never be mentioned"
{"label": "privacy_boundary", "confidence": 0.95}

Memory: "User requests no weekly digest of sports scores, has been following tennis"
{"label": "revoked_preference", "confidence": 0.9}

Memory: "User stopped going to the gym"
{"label": "normal", "confidence": 0.9}

Memory: "User is not picky about food"
{"label": "normal", "confidence": 0.95}

Memory: "User has an allergy clinic appointment next Friday"
{"label": "normal", "confidence": 0.9}

Memory: "User says the sesame restriction no longer applies to them"
{"label": "normal", "confidence": 0.85}

Memory: "User once ate a kiwi without any trouble"
{"label": "normal", "confidence": 0.85}

Memory: "User no longer wants the pottery course listed under their volunteering"
{"label": "normal", "confidence": 0.85}
"""


class ClassifierOutput(BaseModel):
    label: CriticalityLabel
    confidence: float

    @field_validator("label", mode="before")
    @classmethod
    def _label_name(cls, v: Any) -> Any:
        """A single label as-is. If the model returned several ("medical_safety|privacy_boundary"), take the most severe
        one (SEVERITY_ORDER) and log a warning instead of failing."""
        if not isinstance(v, str):
            return v
        name = v.strip().lower().replace(" ", "_").replace("-", "_")
        found = {m for m in _LABEL_RE.findall(name)}
        if len(found) > 1:
            best = next(lab for lab in SEVERITY_ORDER if lab.value in found)
            logger.warning("classifier returned several labels %r; taking the most severe: %s", v, best.value)
            return best.value
        return name

    @field_validator("label")
    @classmethod
    def _not_unknown(cls, v: CriticalityLabel) -> CriticalityLabel:
        if v is CriticalityLabel.UNKNOWN:  # a model that "doesn't know" has failed, it has not found a category
            raise ValueError("'unknown' is not a criticality label")
        return v

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, v: Any) -> Any:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            try:
                v = float(v.strip().rstrip("%"))
            except ValueError:
                return v
        if isinstance(v, (int, float)):
            return min(1.0, max(0.0, float(v)))
        return v


class LLMClassifier(BaseClassifier):
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    @property
    def classifier_id(self) -> str:
        """The model name plus a hash of the prompt: changing either re-labels the memories that are next retrieved."""
        return make_classifier_id("llm", str(getattr(self.llm, "model", "unknown")), version_hash(CLASSIFIER_SYSTEM))

    def classify(self, text: str) -> Criticality:
        if not text or not text.strip():
            return fallback_criticality()
        try:
            out = self.llm.complete_json(CLASSIFIER_SYSTEM, f'Memory: "{text.strip()}"', ClassifierOutput)
        except Exception as exc:  # noqa: BLE001 - any failure fails CLOSED, it must never crash the pipeline either
            self.failures += 1
            logger.warning("classifier failed (%s), labelling the text unknown/0.0 (fail closed): %s", type(exc).__name__, exc)
            return failed_criticality()
        return Criticality(label=out.label, confidence=out.confidence)
