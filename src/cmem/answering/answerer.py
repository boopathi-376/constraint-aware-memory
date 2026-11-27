"""Answer Agent: question + retrieved memories -> selected ids + answer.

mode="benchmark": short answers, "I don't know" without evidence (LoCoMo-style QA).
mode="chat": helpful answer that uses relevant memories and general knowledge otherwise.
"""
from __future__ import annotations

import logging
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field, field_validator

from cmem import prompts
from cmem.llm.base import LLMClient, LLMError
from cmem.prompts import CHAT_FALLBACK, IDK
from cmem.types import AnswerResult, MemoryRecord

logger = logging.getLogger(__name__)

AnswerMode = Literal["benchmark", "chat"]


class AnswerOutput(BaseModel):
    selected_ids: list[str] = Field(default_factory=list)
    answer: str = ""

    @field_validator("selected_ids", mode="before")
    @classmethod
    def _ids_to_str(cls, v: Any) -> Any:
        if isinstance(v, list):
            return [str(x) for x in v]
        return v

    @field_validator("answer", mode="before")
    @classmethod
    def _answer_to_str(cls, v: Any) -> Any:
        return str(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


class Answerer:
    def __init__(self, llm: LLMClient, mode: AnswerMode = "benchmark") -> None:
        if mode not in ("benchmark", "chat"):
            raise ValueError(f"unknown answer mode: {mode}")
        self.llm = llm
        self.mode = mode

    @property
    def _fallback(self) -> str:
        return CHAT_FALLBACK if self.mode == "chat" else IDK

    def answer(self, question: str, memories: Sequence[MemoryRecord]) -> AnswerResult:
        """Never raises: failures degrade to a fallback answer."""
        retrieved = [m.id for m in memories]
        if not memories and self.mode == "benchmark":
            return AnswerResult(question=question, answer=IDK)  # no evidence, no LLM call
        try:
            out = self.llm.complete_json(
                prompts.answerer_system(self.mode),
                prompts.answerer_user(question, memories, self.mode),
                AnswerOutput,
            )
        except LLMError as exc:
            logger.warning("answerer failed, using fallback answer: %s", exc)
            return AnswerResult(question=question, answer=self._fallback, retrieved_ids=retrieved)
        known = set(retrieved)
        selected = [i for i in dict.fromkeys(out.selected_ids) if i in known]
        return AnswerResult(
            question=question,
            answer=out.answer.strip() or self._fallback,
            selected_ids=selected,
            retrieved_ids=retrieved,
        )
