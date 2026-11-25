"""Loaders for the QA benchmarks LoCoMo and LongMemEval. The data files go in data/external/ (not committed).

LoCoMo (`locomo10.json`, github.com/snap-research/locomo): a JSON list of conversations. Each has
    "sample_id", "conversation": {"speaker_a", "speaker_b", "session_<n>": [{"speaker", "dia_id", "text",
    optionally "blip_caption"}], "session_<n>_date_time": "1:56 pm on 8 May, 2023"}, and
    "qa": [{"question", "answer", "evidence", "category"}] with category 1 multi-hop, 2 temporal, 3 open-domain,
    4 single-hop, 5 adversarial (no "answer", an "adversarial_answer" instead). Category 5 is skipped by default.
    One unit = one conversation; its questions are all asked after the whole conversation was ingested.

LongMemEval_S (`longmemeval_s.json` / `longmemeval_s_cleaned.json`, github.com/xiaowu0162/LongMemEval): a JSON list of
    {"question_id", "question_type", "question", "answer", "question_date", "haystack_sessions": [[{"role", "content"}]],
    "haystack_dates": [...]}. Every question has its own chat history (about 50 sessions), so one unit = one question
    (ids ending in "_abs" are unanswerable abstention questions).

A file that does not look like this raises `DatasetFormatError` naming what is wrong and where.
"""
from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

QA_DATASETS = ("locomo", "longmemeval")
LOCOMO_CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
LME_TYPES = ("single-session-user", "single-session-assistant", "single-session-preference", "temporal-reasoning",
             "knowledge-update", "multi-session")


class DatasetFormatError(ValueError):
    """The file is not in the expected LoCoMo / LongMemEval format."""


@dataclass(frozen=True)
class QATurn:
    speaker: str
    text: str
    timestamp: Optional[datetime] = None
    turn_id: Optional[str] = None


@dataclass(frozen=True)
class QAQuestion:
    id: str
    question: str
    gold: str
    category: str  # LoCoMo category name / LongMemEval question_type
    abstention: bool = False  # unanswerable: scored by whether the answer abstains


@dataclass
class QAUnit:
    """What is ingested once and then questioned: a LoCoMo conversation or a LongMemEval question's chat history."""

    id: str  # "locomo:conv-26" / "longmemeval:<question_id>"
    dataset: str
    turns: list[QATurn]
    questions: list[QAQuestion]
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers

def _read_json(path: Path, what: str) -> Any:
    path = Path(path)
    if not path.exists():
        raise DatasetFormatError(f"{path} does not exist: download {what} into data/external/ (it is not part of the repository)")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise DatasetFormatError(f"{path} is not valid JSON ({exc}); expected {what}") from exc


def _require(obj: Any, key: str, kind: type | tuple, where: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise DatasetFormatError(f"{where}: missing key {key!r}")
    if not isinstance(obj[key], kind):
        want = kind.__name__ if isinstance(kind, type) else "/".join(k.__name__ for k in kind)
        raise DatasetFormatError(f"{where}: {key!r} should be a {want}, got {type(obj[key]).__name__}")
    return obj[key]


_LOCOMO_TIME = re.compile(r"(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", re.IGNORECASE)
_LME_TIME = re.compile(r"(\d{4})/(\d{2})/(\d{2})(?:\s*\([A-Za-z]{3}\))?\s*(?:(\d{1,2}):(\d{2}))?")


def parse_locomo_time(text: Any) -> Optional[datetime]:
    """'1:56 pm on 8 May, 2023' -> datetime (None when it does not parse)."""
    m = _LOCOMO_TIME.search(str(text or ""))
    if not m:
        return None
    hour, minute, ampm, day, month, year = m.groups()
    try:
        return datetime.strptime(f"{day} {month[:3].title()} {year} {int(hour) % 12 + (12 if ampm.lower() == 'pm' else 0)}:{minute}",
                                 "%d %b %Y %H:%M")
    except ValueError:
        return None


def parse_lme_time(text: Any) -> Optional[datetime]:
    """'2023/05/20 (Sat) 02:21' -> datetime (None when it does not parse)."""
    m = _LME_TIME.search(str(text or ""))
    if not m:
        return None
    y, mo, d, h, mi = m.groups()
    try:
        return datetime(int(y), int(mo), int(d), int(h or 0), int(mi or 0))
    except ValueError:
        return None


# --------------------------------------------------------------------------- LoCoMo

def load_locomo(path: Path, include_adversarial: bool = False) -> list[QAUnit]:
    """Conversations of locomo10.json as units. Category 5 (adversarial) questions are skipped unless requested."""
    data = _read_json(path, "locomo10.json")
    if not isinstance(data, list) or not data:
        raise DatasetFormatError(f"{path}: expected a non-empty JSON list of conversations (locomo10.json), got "
                                 f"{type(data).__name__}")
    units = []
    for i, item in enumerate(data):
        where = f"{path} conversation #{i}"
        conv = _require(item, "conversation", dict, where)
        sample = str(item.get("sample_id", f"conv-{i}"))
        where = f"{path} conversation {sample}"
        sessions = sorted((int(m.group(1)), k) for k in conv if (m := re.fullmatch(r"session_(\d+)", k)))
        if not sessions:
            raise DatasetFormatError(f"{where}: no 'session_<n>' lists inside 'conversation'")
        turns = []
        for n, key in sessions:
            when = parse_locomo_time(conv.get(f"{key}_date_time"))
            session = conv[key]
            if not isinstance(session, list):
                raise DatasetFormatError(f"{where}: {key!r} should be a list of turns")
            for j, t in enumerate(session):
                if not isinstance(t, dict) or not isinstance(t.get("text"), str) or not isinstance(t.get("speaker"), str):
                    raise DatasetFormatError(f"{where}: {key}[{j}] needs string 'speaker' and 'text'")
                text = t["text"] + (f" [shares a photo: {t['blip_caption']}]" if t.get("blip_caption") else "")
                turns.append(QATurn(t["speaker"], text, when, str(t.get("dia_id") or f"D{n}:{j + 1}")))
        qa = _require(item, "qa", list, where)
        questions = []
        for j, q in enumerate(qa):
            qwhere = f"{where} qa[{j}]"
            question = _require(q, "question", str, qwhere)
            category = q.get("category")
            if category not in LOCOMO_CATEGORIES:
                raise DatasetFormatError(f"{qwhere}: 'category' should be one of {sorted(LOCOMO_CATEGORIES)}, got {category!r}")
            adversarial = category == 5
            if adversarial and not include_adversarial:
                continue
            gold = q.get("adversarial_answer") if adversarial and "answer" not in q else q.get("answer")
            if gold is None and not adversarial:
                raise DatasetFormatError(f"{qwhere}: missing key 'answer'")
            gold = str(gold if gold is not None else "")
            if category == 3:
                gold = gold.split(";")[0].strip()  # category 3 answers carry alternatives after ';' (the benchmark's own scorer)
            questions.append(QAQuestion(f"{sample}:q{j}", question, gold, LOCOMO_CATEGORIES[category], adversarial))
        if questions:
            units.append(QAUnit(f"locomo:{sample}", "locomo", turns, questions, {"sample_id": sample}))
    if not units:
        raise DatasetFormatError(f"{path}: no usable questions (category 5 is skipped by default)")
    return units


# --------------------------------------------------------------------------- LongMemEval

def load_longmemeval(path: Path, include_assistant: bool = True) -> list[QAUnit]:
    """Questions of longmemeval_s.json as units (each with its own chat-history turns)."""
    data = _read_json(path, "longmemeval_s.json")
    if not isinstance(data, list) or not data:
        raise DatasetFormatError(f"{path}: expected a non-empty JSON list of questions (longmemeval_s.json), got "
                                 f"{type(data).__name__}")
    units = []
    for i, item in enumerate(data):
        where = f"{path} question #{i}"
        qid = str(_require(item, "question_id", (str, int), where))
        where = f"{path} question {qid}"
        question = _require(item, "question", str, where)
        qtype = str(_require(item, "question_type", str, where))
        if "answer" not in item:
            raise DatasetFormatError(f"{where}: missing key 'answer'")
        sessions = _require(item, "haystack_sessions", list, where)
        dates = item.get("haystack_dates") or []
        turns = []
        for s, session in enumerate(sessions):
            if not isinstance(session, list):
                raise DatasetFormatError(f"{where}: haystack_sessions[{s}] should be a list of turns")
            when = parse_lme_time(dates[s]) if s < len(dates) else None
            for j, t in enumerate(session):
                if not isinstance(t, dict) or not isinstance(t.get("content"), str) or t.get("role") not in ("user", "assistant"):
                    raise DatasetFormatError(f"{where}: haystack_sessions[{s}][{j}] needs 'role' (user/assistant) and string 'content'")
                if t["role"] == "assistant" and not include_assistant:
                    continue
                turns.append(QATurn(t["role"], t["content"], when, f"s{s}:{j}"))
        abstention = qid.endswith("_abs")
        units.append(QAUnit(f"longmemeval:{qid}", "longmemeval", turns,
                            [QAQuestion(qid, question, str(item["answer"]), qtype, abstention)],
                            {"question_date": item.get("question_date"), "sessions": len(sessions)}))
    return units


# --------------------------------------------------------------------------- reproducible subsets

def stratified_sample(items: Sequence[Any], key: Callable[[Any], str], n: int, seed: int) -> list[Any]:
    """`n` items, drawn round-robin over the groups of `key` (each group shuffled with the seed), returned in their
    original order. Same seed, same sample; a small n still covers every group."""
    if n >= len(items):
        return list(items)
    rng = random.Random(seed)
    groups: dict[str, list[int]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(key(item), []).append(idx)
    for name in sorted(groups):  # sorted: the shuffle must not depend on dict order
        rng.shuffle(groups[name])
    picked: list[int] = []
    while len(picked) < n:
        for name in sorted(groups):
            if groups[name] and len(picked) < n:
                picked.append(groups[name].pop())
    return [items[i] for i in sorted(picked)]


def select(units: Sequence[QAUnit], max_conversations: Optional[int] = None, max_questions: Optional[int] = None,
           seed: int = 0) -> list[QAUnit]:
    """A reproducible subset. `max_conversations` (LoCoMo) keeps that many conversations; `max_questions` then keeps that
    many questions in total, spread over the categories, and drops conversations left without a question. For LongMemEval
    every unit is one question, so `max_questions` selects units (spread over the question types)."""
    chosen = list(units)
    if max_conversations is not None:
        if any(u.dataset == "longmemeval" for u in chosen):
            raise ValueError("--max-conversations applies to LoCoMo only; for LongMemEval use --max-questions")
        chosen = stratified_sample(chosen, lambda u: "all", max_conversations, seed)
    if max_questions is not None:
        pairs = [(u, q) for u in chosen for q in u.questions]
        keep = stratified_sample(pairs, lambda p: p[1].category, max_questions, seed)
        by_unit: dict[str, list[QAQuestion]] = {}
        for u, q in keep:
            by_unit.setdefault(u.id, []).append(q)
        chosen = [QAUnit(u.id, u.dataset, u.turns, by_unit[u.id], u.meta) for u in chosen if u.id in by_unit]
    return chosen


def load_qa_dataset(name: str, path: Path, *, include_adversarial: bool = False, include_assistant: bool = True) -> list[QAUnit]:
    if name == "locomo":
        return load_locomo(path, include_adversarial)
    if name == "longmemeval":
        return load_longmemeval(path, include_assistant)
    raise ValueError(f"unknown QA dataset {name!r}; choose from: {', '.join(QA_DATASETS)}")


DEFAULT_PATHS = {"locomo": Path("data/external/locomo10.json"), "longmemeval": Path("data/external/longmemeval_s.json")}
