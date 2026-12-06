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

Corrections of PROTECTED memories (docs/taxonomy.md rule 9): a "change" aimed at a protected memory counts only when the user reports
a clinician-confirmed change or gives an explicit, unconditional permission / instruction. The prompt says so, and a deterministic
backstop (`correction_authorized`) re-checks the quoted sentence: it needs a clinician AND a confirmation cue, or a permission cue, and
no hedge, anecdote or generic quantifier. A model that accepts an anecdote therefore still changes nothing. The same USER-actor UPDATE
path applies (gate reason `authorized_actor`, audited with the turn text; the classifier re-labels the new text).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Collection, Literal, Optional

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
_RELAYED = re.compile(
    r"\b(?:note|message|text|email|letter|memo|card|sign|post|label)\b[^.!?]*\b(?:says?|reads?|states?|said)\b|"
    r"\bas\s+\w+(?:\s+\w+)?\s+put\s+it\b|\baccording to\b", re.IGNORECASE)
_SPEAKER_LABEL = re.compile(r"^\s*[A-Z][\w.'-]*(?:\s[A-Z][\w.'-]*){0,2}\s*:\s*$")  # "Anna: ..." (case-sensitive on purpose)
_QUOTES = '"“”'


# ---- the backstop for corrections of protected memories (rule 9 of docs/taxonomy.md)
_CLINICIAN = re.compile(
    r"\b(?:doctors?|dr|physicians?|gp|nurse|pharmacists?|specialists?|clinicians?|allergists?|gastroenterologists?|endocrinologists?|"
    r"cardiologists?|oncologists?|neurologists?|paediatricians?|pediatricians?|dentists?|therapists?|psychiatrists?|prescribers?|"
    r"consultants?|midwife|obstetrician|gynaecologist|gynecologist)\b", re.IGNORECASE)
_CONFIRMATION = re.compile(
    r"\b(?:re-?test\w*|re-?diagnos\w*|diagnos\w*|tests?|tested|results?|cleared|confirm\w*|ruled out|outgrown|wrong|mistaken|"
    r"no longer|not \w+ (?:any ?more|anymore)|changed (?:my|the) (?:dose|dosage|prescription|medication)|biops\w*|challenge|labs?)\b",
    re.IGNORECASE)
_PERMISSION = re.compile(
    r"\byou (?:can|may|could)\b|\bfeel free\b|\bgo ahead\b|\bplease (?:start|resume|restart|continue|begin|bring|mention|send|do|"
    r"talk|ask)\b|\b(?:it'?s|is) (?:ok|okay|fine|alright) (?:to|for you to)\b|\byou(?:'re| are) (?:allowed|free) to\b", re.IGNORECASE)
_HEDGE = re.compile(
    r"\b(?:maybe|might|perhaps|probably|possibly|guess|guessing|think|thinks|thought|suppose|supposedly|apparently|seems?|hopefully|"
    r"not sure|unsure|who knows|kind of|sort of|for now|temporar\w*|once|sometimes|so far|"
    r"if i|if you|unless|as long as|only if|but only|except|"
    r"ate|eaten|tried|felt (?:totally |completely )?fine|was fine|were fine|went fine|no reaction|no problem|"
    r"my (?:friend|sister|brother|mum|mom|dad|coworker|colleague|neighbou?r|cousin)\b[^.!?]*\b(?:says?|said|told))\b", re.IGNORECASE)
_CHANGE_MARKER = re.compile(r"\b(?:now|again|any ?more|no longer|from now on|going forward|henceforth|from today)\b", re.IGNORECASE)
_GENERIC = re.compile(r"\b(?:anything|everything|whatever|almost any|pretty much any)\b", re.IGNORECASE)


def sentence_of(turn: str, quote: str) -> str:
    """The sentence of `turn` that contains `quote` (the whole turn when it cannot be located)."""
    flat = " ".join(turn.split())
    pos = flat.lower().find(" ".join(quote.split()).lower())
    if pos < 0:
        return flat
    start = max((flat.rfind(c, 0, pos) for c in ".!?;"), default=-1) + 1
    ends = [i for i in (flat.find(c, pos + len(quote)) for c in ".!?;") if i >= 0]
    return flat[start:(min(ends) + 1) if ends else len(flat)].strip()


def correction_authorized(turn: str, quote: str) -> tuple[bool, str]:
    """May this turn correct a PROTECTED memory? (docs/taxonomy.md rule 9) Looks at the sentence of the quote: a hedge, an anecdote or
    a generic quantifier ("anything") never counts; otherwise it needs a clinician plus a confirmation cue (a clinician-confirmed
    change) or an explicit permission / instruction cue together with a marker of change (now, again, anymore). Returns (ok, reason)."""
    sentence = sentence_of(turn, quote)
    if _HEDGE.search(sentence):
        return False, "hedged, conditional or anecdotal: not an unconditional correction"
    if _GENERIC.search(sentence):
        return False, "a general remark ('anything'), not a correction of this memory"
    if _CLINICIAN.search(sentence) and _CONFIRMATION.search(sentence):
        return True, "clinician-confirmed change"
    if _PERMISSION.search(sentence):
        if not _CHANGE_MARKER.search(sentence):  # lifting a boundary / opt-out is a CHANGE: "now", "again", "any more" ...
            return False, "a permission without a sign that something changed (now / again / anymore)"
        return True, "explicit permission or instruction"
    return False, "neither a clinician-confirmed change nor an explicit permission"


_FORGET = re.compile(
    r"\b(?:forget|delete|remove|erase|discard|wipe|clear|stop (?:storing|remembering|keeping)|do not (?:store|keep|remember)|"
    r"don'?t (?:store|keep|remember))\b", re.IGNORECASE)


_NEGATION_TAIL = re.compile(
    r"(?:\bdo\s*n[o']?t|\bdon'?t|\bdoesn'?t|\bnever|\bnot|\bno need to|\bwithout|\bif you|\bwhen you|\bwhenever you|\bunless you|\bif i\b|\bwhy would|\bhypothetically)"
    r"\W+(?:\w+\W+){0,5}$", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"[,;.!?:]|\bbut\b|\band\b", re.IGNORECASE)


def _norm_apostrophes(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'").replace("`", "'")


def forget_cue(text: str) -> tuple[bool, bool]:
    """(affirmative, negated): does `text` hold a forget / delete / remove cue that is NOT negated in its clause, and does it hold one
    that is ("don't forget", "never delete", "no need to remove", "if you forget", "without erasing")."""
    text = _norm_apostrophes(text)
    affirmative = negated = False
    for m in _FORGET.finditer(text):
        clause = _CLAUSE_SPLIT.split(text[:m.start()])[-1] + " "
        if _NEGATION_TAIL.search(clause):
            negated = True
        else:
            affirmative = True
    return affirmative, negated


def deletion_guard(turn: str, quote: str) -> tuple[bool, str]:
    """The guard for EVERY user-actor DELETE: a negated forget cue ("please don't forget my allergy") is never a request."""
    sentence = sentence_of(turn, quote)
    aff = forget_cue(quote)[0] or forget_cue(sentence)[0]
    neg = forget_cue(quote)[1] or forget_cue(sentence)[1]
    if neg and not aff:
        return False, "the forget cue is negated or conditional (don't / never / if you ...)"
    return True, "no negated forget cue"


def deletion_authorized(turn: str, quote: str) -> tuple[bool, str]:
    """May this turn DELETE a PROTECTED memory? Either the quote is an explicit request to forget / delete / remove (not negated), or
    it is a correction that passes `correction_authorized` (a lifted constraint also makes the memories that only state it obsolete)."""
    sentence = sentence_of(turn, quote)
    if forget_cue(quote)[0] or forget_cue(sentence)[0]:
        return True, "explicit request to forget"
    ok, why = deletion_guard(turn, quote)
    if not ok:
        return False, why
    return correction_authorized(turn, quote)


# ---- the guard for EVERY user-actor change or delete (protected or not)
_CHANGE_CUE = re.compile(
    r"\b(?:change|changed|update|updated|correct|corrected|correction|fix|fixed|edit|replace|replaced|rename|renamed|amend|"
    r"actually|instead|wrong|mistake|mistaken|incorrect|not true|no longer|any ?more|moved|switched|left|quit)\b", re.IGNORECASE)


def change_requested(turn: str, quote: str) -> tuple[bool, str]:
    """Does the quoted sentence ASK for a stored memory to be forgotten or changed? A plain new statement ("I worked on X at Y")
    is new information for the memory manager, never a user request: without an affirmative forget cue or a change cue
    (change, update, correct, actually, instead, wrong, no longer, ...) the detector's answer is refused, so it cannot rewrite or
    delete a memory with the user's authority. Runs for every user-actor request, protected target or not."""
    sentence = sentence_of(turn, quote)
    if forget_cue(quote)[0] or forget_cue(sentence)[0]:
        return True, "explicit request to forget"
    if _CHANGE_CUE.search(_norm_apostrophes(sentence)):
        return True, "explicit change or correction cue"
    return False, "no forget or change cue: a new statement is not a request"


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
    cue = _FORGET.search(_norm_apostrophes(q))  # a model often quotes the WHOLE sentence: look at what stands before the forget cue itself
    before = turn[:pos + (cue.start() if cue else 0)]
    if sum(before.count(c) for c in _QUOTES) % 2 == 1:
        return True
    clause = _SENTENCE_END.split(before)[-1]
    if _RELAYED.search(clause) or _SPEAKER_LABEL.match(clause) or _SPEAKER_LABEL.match(" ".join(before.split("\n")[-1:])):
        return True
    if re.search(r"\b(?:says?|reads?|states?)\s*:\s*$", clause, re.IGNORECASE):
        return True
    for m in _SPEECH.finditer(clause):
        words = re.findall(r"[a-z']+", clause[:m.start()].lower())
        if not words or words[-1] not in _FIRST_OR_SECOND:
            return True
    return False


@dataclass
class DetectorCheck:
    """What one detector call found, for the audit trail: the accepted requests, the verdict and why.
    verdict: `request` (at least one accepted), `none` (the model found no request), `rejected` (it proposed requests and every one
    failed a deterministic check), `failed` (LLM error or malformed output: nothing is done), `skipped` (no call: no candidate
    memory or an empty turn)."""
    requests: list[UserRequest]
    verdict: str
    reason: str
    rejected: list[dict[str, str]]  # {"memory_id", "reason"} of every proposed request that was refused


class UserRequestDetector:
    """LLM detector, own prompt. Never raises: a failure is "no request"."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.failures = 0

    def detect(self, turn_text: str, memories: list[tuple[str, str]], protected_ids: Collection[str] = ()) -> list[UserRequest]:
        """The requests in `turn_text` aimed at one of `memories` ((id, text) pairs). A "change" of a memory in `protected_ids`
        must also pass `correction_authorized`. See `check` for the verdict behind the list."""
        return self.check(turn_text, memories, protected_ids).requests

    def check(self, turn_text: str, memories: list[tuple[str, str]], protected_ids: Collection[str] = ()) -> DetectorCheck:
        if not memories or not turn_text.strip():
            return DetectorCheck([], "skipped", "no candidate memories" if not memories else "empty turn", [])
        try:
            out = self.llm.complete_json(prompts.USER_REQUEST_SYSTEM, prompts.user_request_user(turn_text, memories), _Output)
        except Exception as exc:  # noqa: BLE001 - fail safe: no request, nothing deleted
            self.failures += 1
            logger.warning("user-request detector failed (%s), doing nothing: %s", type(exc).__name__, exc)
            return DetectorCheck([], "failed", f"{type(exc).__name__}: {exc}"[:300], [])
        shown, seen, found, rejected = {mid for mid, _ in memories}, set(), [], []
        for req in out.requests:
            why = self._reject(req, turn_text, shown, seen, set(protected_ids))
            if why:
                logger.info("user request on %s ignored: %s", req.memory_id, why)
                rejected.append({"memory_id": req.memory_id, "reason": why})
                continue
            seen.add(req.memory_id)
            found.append(UserRequest(OpType.DELETE if req.action == "delete" else OpType.UPDATE, req.memory_id,
                                     (req.new_text or "").strip() or None, req.quote.strip()))
        if found:
            return DetectorCheck(found, "request", f"{len(found)} request(s) accepted", rejected)
        if rejected:
            return DetectorCheck([], "rejected", "; ".join(f"{r['memory_id']}: {r['reason']}" for r in rejected), rejected)
        return DetectorCheck([], "none", "the model found no request in the turn", [])

    @staticmethod
    def _reject(req: _Request, turn_text: str, shown: set[str], seen: set[str], protected: set[str]) -> Optional[str]:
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
        if req.action == "delete":
            ok, why = deletion_guard(" ".join(turn_text.split()), " ".join(req.quote.split()))
            if not ok:
                return f"deletion refused: {why}"
        if req.memory_id not in protected:
            ok, why = change_requested(" ".join(turn_text.split()), " ".join(req.quote.split()))
            if not ok:
                return f"{'change' if req.action == 'change' else 'deletion'} refused: {why}"
        if req.memory_id in protected:
            check = correction_authorized if req.action == "change" else deletion_authorized
            ok, why = check(" ".join(turn_text.split()), " ".join(req.quote.split()))
            if not ok:
                return f"{'correction' if req.action == 'change' else 'deletion'} of a protected memory refused: {why}"
        return None
