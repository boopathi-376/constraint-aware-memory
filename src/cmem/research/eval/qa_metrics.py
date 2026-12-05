"""QA metrics: exact match, token F1 and BLEU-1 with SQuAD answer normalisation, plus an optional LLM judge.

Normalisation (SQuAD): lowercase, remove punctuation, remove the articles a / an / the, collapse whitespace.
  EM    1.0 if the normalised prediction equals the normalised gold answer, else 0.0.
  F1    token-level F1 (bag-of-tokens overlap) of the normalised strings.
  BLEU-1  unigram precision (clipped counts) times the brevity penalty, on the same normalised tokens. (LoCoMo's own
        script tokenises with nltk; we use the SQuAD tokens so that the three metrics see the same text.)

Abstention: a question without an answer in the conversation (LoCoMo category 5, LongMemEval `_abs` questions) is
scored 1.0 on all three metrics if the answer abstains ("I don't know", "not mentioned", ...), else 0.0.
"""
from __future__ import annotations

import logging
import math
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from cmem import prompts
from cmem.llm.base import LLMClient, LLMError
from cmem.research.retention import append_audit

logger = logging.getLogger(__name__)

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT = set(string.punctuation)


def normalize_answer(text: Any) -> str:
    text = "" if text is None else str(text)
    text = text.lower().replace("’", "'").replace("‘", "'").replace("`", "'")
    text = text.replace("'", "")  # apostrophes vanish, they do not split: "don't" -> "dont"
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def tokens(text: Any) -> list[str]:
    return normalize_answer(text).split()


def exact_match(prediction: Any, gold: Any) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: Any, gold: Any) -> float:
    p, g = tokens(prediction), tokens(gold)
    if not p or not g:
        return float(p == g)  # both empty = a match, one empty = no overlap
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def bleu1(prediction: Any, gold: Any) -> float:
    p, g = tokens(prediction), tokens(gold)
    if not p or not g:
        return float(p == g)
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    brevity = 1.0 if len(p) > len(g) else math.exp(1 - len(g) / len(p))
    return brevity * overlap / len(p)


_ABSTAIN = re.compile(
    r"\b(i do not know|i dont know|dont know|do not know|not mentioned|no information|not enough information|"
    r"cannot (?:be )?(?:determined|answered)|unable to (?:determine|answer|find|say|tell)|not specified|not available|no record|"
    r"isnt mentioned|wasnt mentioned|isnt specified|wasnt specified|insufficient information|no mention)\b")


def abstains(answer: Any) -> bool:
    """Does the answer say the information is not available? (SQuAD-normalised, so "I don't know" / "I don’t know" -> "i dont know")."""
    text = normalize_answer(answer)
    return bool(_ABSTAIN.search(text))


def score(prediction: Any, gold: Any, *, abstention: bool = False) -> dict[str, float]:
    """EM / F1 / BLEU-1 of one answer. For an unanswerable question the gold is irrelevant: abstaining scores 1."""
    if abstention:
        hit = float(abstains(prediction))
        return {"em": hit, "f1": hit, "bleu1": hit}
    return {"em": exact_match(prediction, gold), "f1": token_f1(prediction, gold), "bleu1": bleu1(prediction, gold)}


# --------------------------------------------------------------------------- optional LLM judge

class QAJudgeOutput(BaseModel):
    correct: bool
    explanation: str = ""


class QAJudge:
    """Is the model's answer correct given the gold answer? Temperature 0, cached, every decision appended to the judge
    audit file (kind "qa_correct"; original = "Q: ... Gold: ...", final = the answer). A failed call is `None`."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None) -> None:
        if llm.temperature != 0:
            logger.warning("QA judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"
        self.calls = 0  # judge() calls made (the client's own stats also count the pipeline when they share a client)

    def judge(self, question: str, gold: str, answer: str, qtype: str = "", abstention: bool = False,
              context: Optional[dict[str, Any]] = None) -> Optional[bool]:
        self.calls += 1
        try:
            out = self.llm.complete_json(prompts.QA_JUDGE_SYSTEM, prompts.qa_judge_user(question, gold, answer, qtype, abstention),
                                         QAJudgeOutput)
            verdict: Optional[bool] = out.correct
            explanation = out.explanation.strip()
        except LLMError as exc:
            logger.warning("QA judge failed: %s", exc)
            verdict, explanation = None, f"judge_failed: {exc}"
        append_audit(self.audit_path, {
            "kind": "qa_correct", "original": f"Q: {question}\nGold: {gold}", "final": answer,
            "status": None if verdict is None else ("correct" if verdict else "incorrect"), "explanation": explanation,
            "judge_model": self.model, "context": {**(context or {}), "qtype": qtype, "abstention": abstention},
        })
        return verdict
