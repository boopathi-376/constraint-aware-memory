"""Our implementation of Mem0's v2.0.0 additive `add()` and hybrid `search()` (tag v2.0.0, commit fb224083e4f82fb9a1604b5f113c30378587a7f0).

Source: mem0/memory/main.py `Memory._add_to_vector_store` lines 699-971 ("V3 phased batch pipeline"), `Memory.search` 1126-1237,
`_search_vector_store` 1335-1430; mem0/utils/scoring.py (whole file); mem0/memory/storage.py `get_last_messages` / `save_messages`
(257-324). The extraction prompt and its user-prompt builder are vendored in mem0_prompts.py. No `mem0ai` import anywhere.

add(), one call per turn (`messages` = [that turn]):
  0. context = the last 10 messages saved for this user (saved AFTER the call, even when nothing is extracted; only the latest 10 kept)
  1. ONE retrieval for the whole turn: query = "user: ...\\n" (parse_messages), top_k = 10, user filter, no threshold   (main.py:706-714)
  2. ids mapped to "0", "1", ... (main.py:716-721)
  3. one LLM call: system = ADDITIVE_EXTRACTION_PROMPT, user = generate_additive_extraction_prompt(existing memories, new messages,
     last_k_messages) -> {"memory": [{"text": ...}, ...]}; an LLM error returns [] (main.py:723-748)
  4. md5 hash dedup of each text against the retrieved memories (and within the batch), then ADD ONLY (main.py:784-863)
  Operations: ADD only. This class has no code path that updates or deletes a memory.

search(query, top_k=20, threshold=0.1): semantic candidates (top max(4*top_k, 60)) + a BM25 boost, `score_and_rank` additive scoring
(main.py:1335-1430, scoring.py). BM25 is ours (numpy), with the parameters of the fastembed "Qdrant/bm25" model that Mem0's default
Qdrant store uses (k=1.2, b=0.75, avg_len=256, Qdrant's IDF modifier); spaCy lemmatisation is replaced by lower-casing + stop-word
removal; ENTITY LINKING IS OMITTED (no entity store, no entity boost: `entity_boosts` is always empty). See docs/mem0_baselines.md.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from typing import Any, Optional

import numpy as np

from cmem.baselines import mem0_prompts as prompts
from cmem.baselines.mem0_common import Mem0Baseline, turn_to_messages
from cmem.baselines.mem0_utils import extract_json, parse_messages, remove_code_blocks
from cmem.types import AnswerResult, MemoryRecord, OperationOutcome, OpType, Turn, TurnResult

logger = logging.getLogger(__name__)

LAST_MESSAGES = 10  # storage.py:298 `limit=10`, main.py:703; save_messages keeps the latest 10 (storage.py:279-)
EXISTING_TOP_K = 10  # main.py:712
SEARCH_TOP_K = 20  # main.py:1130
SEARCH_THRESHOLD = 0.1  # main.py:1132
ENTITY_BOOST_WEIGHT = 0.5  # scoring.py:60 (only used for the divisor when an entity boost is active; we have none)

BM25_K, BM25_B, BM25_AVG_LEN = 1.2, 0.75, 256.0  # fastembed Bm25 defaults (Qdrant/bm25), used by Mem0's Qdrant keyword_search

_STOP = frozenset(
    "a an and are as at be but by for from had has have he her his i if in into is it its me my of on or our she so than that the their "
    "them then there these they this to was we were what when which who will with you your".split())
_TOKEN = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------------------------------- scoring.py (re-implemented)
def get_bm25_params(query: str, *, lemmatized: Optional[str] = None) -> tuple[float, float]:
    """scoring.py:17-42: sigmoid (midpoint, steepness) by the number of query terms."""
    lemmatized = lemmatize_for_bm25(query) if lemmatized is None else lemmatized
    num_terms = len(lemmatized.split()) if lemmatized else 1
    if num_terms <= 3:
        return 5.0, 0.7
    if num_terms <= 6:
        return 7.0, 0.6
    if num_terms <= 9:
        return 9.0, 0.5
    if num_terms <= 15:
        return 10.0, 0.5
    return 12.0, 0.5


def normalize_bm25(raw_score: float, midpoint: float, steepness: float) -> float:
    """scoring.py:45-57: logistic sigmoid to [0, 1]."""
    return 1.0 / (1.0 + math.exp(-steepness * (raw_score - midpoint)))


def score_and_rank(semantic_results: list[dict[str, Any]], bm25_scores: dict[str, float], entity_boosts: dict[str, float],
                   threshold: float, top_k: int) -> list[dict[str, Any]]:
    """scoring.py:63-121: combined = (semantic + bm25 + entity) / max_possible; the threshold gates the SEMANTIC score before combining."""
    max_possible = 1.0
    if bm25_scores:
        max_possible += 1.0
    if entity_boosts:
        max_possible += ENTITY_BOOST_WEIGHT
    scored = []
    for result in semantic_results:
        mem_id = result.get("id")
        if mem_id is None:
            continue
        semantic = result.get("score", 0.0)
        if semantic < threshold:
            continue
        key = str(mem_id)
        combined = min((semantic + bm25_scores.get(key, 0.0) + entity_boosts.get(key, 0.0)) / max_possible, 1.0)
        scored.append({"id": key, "score": combined, "payload": result.get("payload")})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------------------------------------------- BM25 (ours)
def lemmatize_for_bm25(text: str) -> str:
    """Stand-in for mem0/utils/lemmatization.py (spaCy): lower-case alphanumeric tokens without stop words, no lemmas."""
    return " ".join(t for t in _TOKEN.findall(text.lower()) if t not in _STOP)


def bm25_scores(query: str, documents: list[str]) -> np.ndarray:
    """Raw BM25 score of every document for `query`, as Qdrant computes it for the fastembed Qdrant/bm25 vectors with the IDF modifier:
    score(q, d) = sum over the UNIQUE query tokens t of IDF(t) * tf(t, d) * (k + 1) / (tf(t, d) + k * (1 - b + b * |d| / avg_len)),
    IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)) with N and n_t counted over `documents` (the user's active memories)."""
    docs = [lemmatize_for_bm25(d).split() for d in documents]
    out = np.zeros(len(docs), dtype=np.float64)
    terms = list(dict.fromkeys(lemmatize_for_bm25(query).split()))
    if not docs or not terms:
        return out
    n = len(docs)
    for term in terms:
        df = sum(term in set(d) for d in docs)
        if df == 0:
            continue
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        tf = np.array([d.count(term) for d in docs], dtype=np.float64)
        length = np.array([len(d) for d in docs], dtype=np.float64)
        out += idf * tf * (BM25_K + 1.0) / (tf + BM25_K * (1.0 - BM25_B + BM25_B * length / BM25_AVG_LEN) + 1e-12) * (tf > 0)
    return out


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()  # main.py:799 (the same hash Mem0 stores in `hash`)


# ------------------------------------------------------------------------------------------------------------------------ system
class Mem0Additive(Mem0Baseline):
    """Mem0 v2.0.0 on our store, embedder and LLM client. ADD only."""

    arm = "mem0_additive"

    def __init__(self, *args, observation_date: Optional[str] = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._recent: dict[str, list[dict[str, str]]] = {}  # per user: the saved messages (storage.py save_messages / get_last_messages)
        self.observation_date = observation_date  # None = today, exactly like the source (add() passes no date); tests / reruns may pin it

    # ------------------------------------------------------------------ add()
    def ingest_turn(self, user_id: str, turn: Turn | str, speaker: str = "user") -> TurnResult:
        if isinstance(turn, str):
            turn = Turn(user_id=user_id, speaker=speaker, text=turn)
        turn_id = turn.turn_id or self._next_turn_id()
        messages = turn_to_messages(turn)
        self._obligations_step(user_id, turn)  # the ledger (not a Mem0 step); the additive algorithm never updates or deletes, so nothing is blocked
        texts, outcomes = self._add(user_id, messages, turn_id)
        written = [o.operation.text for o in outcomes if o.applied and o.operation.text]
        return TurnResult(turn=turn, facts=texts, outcomes=outcomes, fact_info=self._fact_info(texts, written), obligations=self._obligations_log())

    def _save(self, user_id: str, messages: list[dict[str, str]]) -> None:
        saved = self._recent.setdefault(user_id, [])
        saved.extend({"role": m["role"], "content": m["content"]} for m in messages)
        del saved[:-LAST_MESSAGES]  # only the latest 10 are kept (storage.py:279-)

    def _add(self, user_id: str, messages: list[dict[str, str]], turn_id: str) -> tuple[list[str], list[OperationOutcome]]:
        last_messages = list(self._recent.get(user_id, []))[-LAST_MESSAGES:]  # phase 0
        parsed = parse_messages(messages)
        existing = self.store.search(user_id, parsed, EXISTING_TOP_K, apply_floor=False)  # phase 1: one retrieval, no threshold
        existing_memories = [{"id": str(i), "text": rec.text} for i, (rec, _) in enumerate(existing)]  # integer ids
        user_prompt = prompts.generate_additive_extraction_prompt(  # phase 2
            existing_memories=existing_memories, new_messages=parsed, last_k_messages=last_messages, current_date=self.observation_date)
        try:
            response = self.llm.complete([{"role": "system", "content": prompts.ADDITIVE_EXTRACTION_PROMPT},
                                          {"role": "user", "content": user_prompt}], json_mode=True)
        except Exception as exc:  # noqa: BLE001 - main.py:746-748: an LLM failure returns [] (and the messages are NOT saved)
            logger.error("LLM extraction failed: %s", exc)
            self.observed["parse_failures"]["additive_call"] += 1
            return [], []
        extracted = self._parse(response, self.observed)
        if not extracted:
            self._save(user_id, messages)
            return [], []
        texts = [m["text"] for m in extracted if isinstance(m, dict) and isinstance(m.get("text"), str) and m["text"]]
        existing_hashes = {md5(rec.text) for rec, _ in existing}  # phase 4/5: hashes of the retrieved memories
        seen: set[str] = set()
        outcomes: list[OperationOutcome] = []
        for text in texts:
            self.observed["proposed"]["ADD"] += 1  # proposed = extracted, applied = stored after the hash dedup
            h = md5(text)
            if h in existing_hashes or h in seen:  # main.py:800-802: a duplicate is skipped
                continue
            seen.add(h)
            rec = self._write_add(user_id, text, turn_id)  # phase 6: ADD (the only operation this class has)
            self._audit(user_id, OpType.ADD, rec.id, text, "applied", "mem0_additive", "additive ADD", turn_id)
            outcomes.append(self._outcome(OpType.ADD, rec.id, text, "mem0_additive", applied=True))
        self._save(user_id, messages)
        return texts, outcomes

    @staticmethod
    def _parse(response: str, observed: Optional[dict] = None) -> list:
        """main.py:750-763. `observed`: an empty reply or invalid JSON is counted as a parse failure (a valid empty list is not)."""
        def failed() -> list:
            if observed is not None:
                observed["parse_failures"]["additive_call"] += 1
            return []

        try:
            response = remove_code_blocks(response)
            if not response or not response.strip():
                return failed()
            try:
                return json.loads(response, strict=False).get("memory", [])
            except json.JSONDecodeError:
                return json.loads(extract_json(response), strict=False).get("memory", [])
        except Exception as exc:  # noqa: BLE001
            logger.error("Error parsing extraction response: %s", exc)
            return failed()

    # ------------------------------------------------------------------ search()
    def search(self, user_id: str, query: str, top_k: int = SEARCH_TOP_K, threshold: float = SEARCH_THRESHOLD) -> list[tuple[MemoryRecord, float]]:
        """main.py:1335-1430. Returns (memory, combined score), best first."""
        lemmatized = lemmatize_for_bm25(query)  # step 1
        internal_limit = max(top_k * 4, 60)  # step 3
        semantic = self.store.search(user_id, query, internal_limit, apply_floor=False)
        active = self.store.list(user_id)  # step 4-5: keyword search over the user's memories, top `internal_limit` by BM25
        raw = bm25_scores(query, [m.text for m in active]) if active else np.zeros(0)
        order = np.argsort(-raw, kind="stable")[:internal_limit]
        normalised: dict[str, float] = {}
        if len(order):
            midpoint, steepness = get_bm25_params(query, lemmatized=lemmatized)
            for i in order:
                if raw[i] > 0:
                    normalised[active[i].id] = normalize_bm25(float(raw[i]), midpoint, steepness)
        candidates = [{"id": rec.id, "score": score, "payload": rec} for rec, score in semantic]  # step 7
        ranked = score_and_rank(candidates, normalised, {}, threshold, top_k)  # step 8 (no entity boosts: entity linking is omitted)
        return [(r["payload"], r["score"]) for r in ranked]

    # ------------------------------------------------------------------ answering uses Mem0's search() (defaults: top_k 20, threshold 0.1)
    def ask(self, user_id: str, question: str) -> AnswerResult:
        hits = self.search(user_id, question)
        return self._answer(user_id, question, [rec for rec, _ in hits])
