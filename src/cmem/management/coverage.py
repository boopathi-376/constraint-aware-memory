"""Deterministic checks on the memory manager's batch of operations (no LLM call, no I/O).

A small model following Mem0's update rules tends to fold every new fact into the one memory it was shown ("User's name is X,
is a student at Y, is an intern at Z, ...") and, while rewriting that ever longer text, drops some of the new facts. Two checks
repair the batch before anything is applied:

1. Topic check (`split_unrelated_updates`): an UPDATE is kept only when its facts share a content word with the memory it rewrites
   (same person, place, thing or attribute). Otherwise the memory is left untouched and each fact becomes its own ADD.
2. Coverage check (`add_unpersisted_facts`): every new fact must end up in the text of an ADD or UPDATE of the batch, or already be
   held by one of the memories shown. A fact that is in neither is ADDed as its own memory, so the manager can never silently drop one.

Both work on bags of content words (stop words removed, a plural "s" folded) plus the negation / number signature, so
"User does not drink coffee" is never taken as covered by "User drinks coffee".
"""
from __future__ import annotations

import logging
import re
from typing import Optional, Sequence

from cmem.types import Actor, OpType, ProposedOperation

logger = logging.getLogger(__name__)

TOPIC_CONVERTED = "converted UPDATE->ADD: the facts are about a different topic than"
FACT_ADDED = "added: the manager did not persist this fact"

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""
a an the is are was were be been being am has have had do does did of at in on to for with and or as by from under over about into
onto than then so such that this these those it its their theirs his her hers him he she they them themselves who whom whose which
what when where while there here user users s also currently previously now still just very really some any different called named
including include includes etc other another more most own same new old both each either one been during before after since until
""".split())
# verbs that say HOW the user relates to something, not WHAT it is about: sharing only these is not the same topic
_GENERIC = frozenset("""
like love enjoy prefer want wish need work worked working doing done go going went get got make made use used using take took
think thought know knew say said tell told keep kept try tried feel felt see saw
""".split())
_POLARITY = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|without|longer|stop|stopped|stops|cannot|cant|wont|dont|doesnt|isnt|arent|wasnt)\b|\d+")

COVERED_BY_OP = 0.8  # share of a fact's content words that an ADD / UPDATE text must hold ("NLP to JSON" missing "JSON" is a loss)
COVERED_BY_MEMORY = 0.8  # ... and a memory that is already stored


def _stem(word: str) -> str:
    """A crude, consistent stem: plural / -ed / -ing removed, then a final "e" ("likes", "liked", "liking" -> "lik")."""
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def _clean(text: str) -> str:
    return text.lower().replace("’", "'").replace("‘", "'").replace("'", "")


def content_words(text: str) -> frozenset[str]:
    """The words of `text` that carry its content: lower case, stop words and 1-letter tokens removed, plural folded."""
    out = set()
    for w in _WORD.findall(_clean(text)):
        if w in _STOP or (len(w) < 2 and not w.isdigit()) or _POLARITY.fullmatch(w):
            continue
        out.add(_stem(w))
    return frozenset(out)


def topic_words(text: str) -> frozenset[str]:
    """Content words minus the generic verbs ("works", "likes", "doing")."""
    return frozenset(w for w in content_words(text) if w not in _GENERIC_STEMS)


def polarity(text: str) -> frozenset[str]:
    return frozenset(_POLARITY.findall(_clean(text)))


def coverage(fact: str, text: str) -> float:
    """Share of the fact's content words that `text` holds (1.0 for a fact with no content words)."""
    words = content_words(fact)
    if not words:
        return 1.0
    return len(words & content_words(text)) / len(words)


def covers(text: str, fact: str, threshold: float, same_polarity: bool) -> bool:
    if coverage(fact, text) < threshold:
        return False
    fp, tp = polarity(fact), polarity(text)
    return fp == tp if same_polarity else fp <= tp


def _attributed(op: ProposedOperation, facts: Sequence[str], old: str) -> list[int]:
    """The facts an UPDATE is based on: its `source_facts`, else every fact that shares a topic word with what the new text ADDS
    to the old one (a model that merges three facts often attributes none of them)."""
    if op.source_facts:
        return [i for i in op.source_facts if 0 <= i < len(facts)]
    added = topic_words(op.text or "") - topic_words(old)
    return [i for i, f in enumerate(facts) if topic_words(f) & added]


def _add(fact: str, index: int, reason: str) -> ProposedOperation:
    return ProposedOperation(op=OpType.ADD, text=fact, reason=reason, actor=Actor.AGENT, source_facts=[index])


def split_unrelated_updates(ops: list[ProposedOperation], facts: Sequence[str], shown: dict[str, str]) -> list[ProposedOperation]:
    """Replace every UPDATE whose facts share no topic word with the memory it rewrites by one ADD per fact."""
    out: list[ProposedOperation] = []
    for op in ops:
        old = shown.get(op.memory_id or "")
        if op.op != OpType.UPDATE or old is None:
            out.append(op)
            continue
        idx = _attributed(op, facts, old)
        old_topic = topic_words(old)
        new_topic = frozenset().union(*(topic_words(facts[i]) for i in idx)) if idx else frozenset()
        if not idx or not old_topic or not new_topic or old_topic & new_topic:
            out.append(op)
            continue
        logger.info("manager UPDATE of %s merges an unrelated fact (%s); storing the fact(s) as new memories", op.memory_id,
                    [facts[i] for i in idx])
        for i in idx:
            out.append(_add(facts[i], i, f"{op.reason or ''} [{TOPIC_CONVERTED} {op.memory_id}]".strip()))
    return out


def add_unpersisted_facts(ops: list[ProposedOperation], facts: Sequence[str], shown: dict[str, str]) -> list[ProposedOperation]:
    """ADD every fact that no ADD / UPDATE of the batch holds and no shown memory already holds."""
    out = list(ops)
    texts = [op.text or "" for op in ops if op.op in (OpType.ADD, OpType.UPDATE)]
    for i, fact in enumerate(facts):
        if any(covers(t, fact, COVERED_BY_OP, same_polarity=False) for t in texts):
            continue
        if any(covers(m, fact, COVERED_BY_MEMORY, same_polarity=True) for m in shown.values()):
            continue
        logger.info("manager dropped fact %d (%s); adding it", i, fact)
        out.append(_add(fact, i, f"[{FACT_ADDED}]"))
        texts.append(fact)
    return out


def dedupe_adds(ops: list[ProposedOperation]) -> list[ProposedOperation]:
    seen: set[str] = set()
    out = []
    for op in ops:
        if op.op == OpType.ADD:
            key = " ".join((op.text or "").lower().split())
            if key in seen:
                continue
            seen.add(key)
        out.append(op)
    return out


def check_batch(ops: list[ProposedOperation], facts: Sequence[str], shown: dict[str, str]) -> list[ProposedOperation]:
    """Both checks, then duplicate ADDs removed. NOOP entries (reasons for invalid ops) are kept as they are."""
    real = [op for op in ops if op.op != OpType.NOOP]
    noops = [op for op in ops if op.op == OpType.NOOP]
    fixed = dedupe_adds(add_unpersisted_facts(split_unrelated_updates(real, facts, shown), facts, shown))
    return fixed if fixed else noops


def describe(op: ProposedOperation) -> Optional[str]:
    reason = op.reason or ""
    if TOPIC_CONVERTED in reason or FACT_ADDED in reason:
        return reason
    return None


_GENERIC_STEMS = frozenset(_stem(w) for w in _GENERIC)
