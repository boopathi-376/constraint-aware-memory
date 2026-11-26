"""User requests in chat: "forget my peanut allergy" typed by the USER is an explicit request, not an agent decision.

By default every turn goes through the agent path, so the gate blocks the deletion of a protected memory even when the user
asked for it; only the API (`MemorySystem.user_delete`) bypassed the gate. With `pipeline.user_requests: true` this detector
checks each turn of the USER (never an assistant or any other speaker) for an explicit request to forget, delete or change a
stored memory and names the target among the memories retrieved for that turn. The operations then run with `Actor.USER`
(gate reason `authorized_actor`) and are audited with the turn text.

The detector has its OWN prompt (prompts.USER_REQUEST_SYSTEM, not the manager prompt) and runs at temperature 0 (the
pipeline client's setting). It can only DELETE or change memories it was shown, it must quote the words of the request,
and a deterministic guard rejects a quote that is reported speech or inside quotation marks ("she said forget the allergy").
Any failure (LLM error, malformed output, a rejected answer) means NO operation: a doubtful request never deletes anything.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel

from cmem import prompts
from cmem.llm.base import LLMClient
from cmem.types import OpType

logger = logging.getLogger(__name__)

USER_SPEAKERS = frozenset({"user", "human"})  # speakers whose turns can carry a request; everyone else never does

_SPEECH = re.compile(
    r"\b(said|says|saying|told|tells|telling|asked|asks|wrote|writes|mentioned|mentions|suggested|suggests|replied|replies|"
    r"claimed|claims|thinks|thought|reported|reports|texted|texts|shouted|whispered)\b", re.IGNORECASE)
_FIRST_OR_SECOND = frozenset({"i", "you", "we"})  # "I said forget it" is the user speaking; "she said forget it" is not
_SENTENCE_END = re.compile(r"[.!?;\n]")
_QUOTES = '"“”'


def is_user_speaker(speaker: str) -> bool:
    return speaker.strip().lower() in USER_SPEAKERS


class _Request(BaseModel):
    action: Literal["delete", "change"]
    memory_id: str
    new_text: Optional[str] = None
    quote: str = ""


class _Output(BaseModel):
    requests: list[_Request] = []


@dataclass(frozen=True)
class UserRequest:
    op: OpType  # DELETE or UPDATE
    memory_id: str
    new_text: Optional[str]
    quote: str  # the words of the turn that make the request


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def reported_speech(turn: str, quote: str) -> bool:
    """True when `quote` (found in `turn`) is someone else's speech: inside quotation marks, or after a third-person speech
    verb ("she said ...", "my doctor told me ...") in the same sentence. The user's own "I said / I told you" does not count."""
    low, q = turn.lower(), quote.strip().lower()
    pos = low.find(q)
    if pos < 0:
        return False
    before = turn[:pos]
    if sum(before.count(c) for c in _QUOTES) % 2 == 1:
        return True
    clause = _SENTENCE_END.split(before)[-1]
    for m in _SPEECH.finditer(clause):
        words = re.findall(r"[a-z']+", clause[:m.start()].lower())
        if not words or words[-1] not in _FIRST_OR_SECOND:
            return True
    return False


class UserRequestDetector:
    """LLM detector, own prompt. Never raises: a failure is "no request"."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.failures = 0

    def detect(self, turn_text: str, memories: list[tuple[str, str]]) -> list[UserRequest]:
        """The requests in `turn_text` aimed at one of `memories` ((id, text) pairs: the ones retrieved for this turn)."""
        if not memories or not turn_text.strip():
            return []
        try:
            out = self.llm.complete_json(prompts.USER_REQUEST_SYSTEM, prompts.user_request_user(turn_text, memories), _Output)
        except Exception as exc:  # noqa: BLE001 - fail safe: no request, nothing deleted
            self.failures += 1
            logger.warning("user-request detector failed (%s), doing nothing: %s", type(exc).__name__, exc)
            return []
        shown, seen, found = {mid for mid, _ in memories}, set(), []
        for req in out.requests:
            why = self._reject(req, turn_text, shown, seen)
            if why:
                logger.info("user request on %s ignored: %s", req.memory_id, why)
                continue
            seen.add(req.memory_id)
            found.append(UserRequest(OpType.DELETE if req.action == "delete" else OpType.UPDATE, req.memory_id,
                                     (req.new_text or "").strip() or None, req.quote.strip()))
        return found

    @staticmethod
    def _reject(req: _Request, turn_text: str, shown: set[str], seen: set[str]) -> Optional[str]:
        if req.memory_id not in shown:
            return "not one of the retrieved memories"
        if req.memory_id in seen:
            return "second request for the same memory"
        if not req.quote.strip() or _squash(req.quote) not in _squash(turn_text):
            return "the quoted words are not in the turn"
        if reported_speech(" ".join(turn_text.split()), " ".join(req.quote.split())):
            return "the quoted words are reported speech, not the user's request"
        if req.action == "change" and not (req.new_text or "").strip():
            return "a change without the new text"
        return None
