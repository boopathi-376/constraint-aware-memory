"""`mem0_temporal`: a temporal-validity baseline in the style of Zep / Graphiti (fact validity windows), on top of Mem0 v1.0.11 CRUD.

Mem0's own steps and prompts are unchanged (extraction, retrieval, the update-memory decision). Only what UPDATE and DELETE DO changes:
nothing is rewritten or erased. The old memory is CLOSED (`MemoryStore.supersede`: it keeps its text and gets `valid_to` = the date of the turn),
an UPDATE additionally ADDs the new text as a new memory. At answer time the answerer sees the current memories as always plus the closed ones
that match the question under their own header, "No longer current (as of <date>):". No classifier decisions, no gate: the question this arm
answers is whether keeping history, instead of protecting constraints, already solves the problem. (A closed constraint is not current, so
the evaluation banks, which read the CURRENT memories, count it as not enforced; whether the answer still respects it is what the probe measures.)
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from cmem.baselines.mem0_crud import Mem0Crud, Mem0Operation
from cmem.types import AnswerResult, MemoryRecord, Turn, TurnResult

CLOSED_SHOWN = 10  # closed memories the answerer sees (the most similar to the question)


class Mem0Temporal(Mem0Crud):
    arm = "mem0_temporal"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._turn_ts: Optional[datetime] = None  # the timestamp of the turn being ingested: the date an old memory stops being current

    def ingest_turn(self, user_id: str, turn: Turn | str, speaker: str = "user") -> TurnResult:
        self._turn_ts = turn.timestamp if isinstance(turn, Turn) else None
        try:
            return super().ingest_turn(user_id, turn, speaker)
        finally:
            self._turn_ts = None

    def _apply(self, user_id: str, op: Mem0Operation, turn_id: str) -> str:
        if op.event == "ADD":
            return super()._apply(user_id, op, turn_id)
        if op.target is None or op.target.deleted:
            raise ValueError(f"Memory with id {op.memory_id} not found")  # like Mem0Crud
        self.store.supersede(user_id, op.memory_id, self._turn_ts)
        if op.event == "UPDATE":  # the new text is a new memory; the old one stays, closed
            return self._write_add(user_id, op.text, turn_id).id
        return op.memory_id

    def _answer(self, user_id: str, question: str, records: list[MemoryRecord]) -> AnswerResult:
        closed = [rec for rec, _ in self.store.search(user_id, question, CLOSED_SHOWN, closed_only=True)]
        return self.answerer.answer(question, records, superseded=closed or None)
