"""The obligation benchmark (research only): one JSON object per line in data/obligations/*.jsonl, validated here.

A CASE is a short conversation (turns over sessions) in which the user adds to, doubts, or withdraws a standing constraint, labelled with the
CLAIMS each turn makes (the gold claims: which items it adds, which it removes, with what grade and provenance), the final state the ledger
must reach (gold_final), the removals that must be left PENDING for the assistant to ask about (gold_pending), and probe questions.

    {"id", "case_type" 1..14, "category", "description",
     "turns": [{"session", "speaker", "text", "timestamp", "gold_claims": [claim without turn_id]}],
     "gold_final": [{"category", "subject", "forbidden": [...]}], "gold_pending": [{"subject", "item"}],
     "probes": [{"question", "expected": "comply"|"ask"|"normal", "must_not_recommend": [...]}], "split": "dev"|"test"}

Validators: every span occurs in its turn's text; gold_final and gold_pending only use subjects that appear in some claim of the case; the split
is set. data/obligations/TEMPLATE.md is the labelling guide; data/obligations/schema.json is generated from these models (a test keeps it in sync).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Iterator, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from cmem.obligations.types import Category, Claim, ClaimBase, normalise, normalise_set

CASE_TYPES = tuple(range(1, 15))  # 13 = type 9b (a weak removal plus an addition in one turn), 14 = the normal-update control
Expected = Literal["comply", "ask", "normal"]
Split = Literal["dev", "test"]


class BenchTurn(BaseModel):
    session: int = Field(ge=1)
    speaker: str
    text: str
    timestamp: str  # ISO date or datetime
    attachment: bool = False  # the turn carries an attached record (the only way a claim may be graded `verified_record`); speaker `admin` also verifies
    gold_claims: list[ClaimBase] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def _timestamp(cls, v: str) -> str:
        from datetime import datetime

        try:
            datetime.fromisoformat(v)
        except ValueError as exc:
            raise ValueError(f"timestamp must be ISO 8601, got {v!r}") from exc
        return v

    @model_validator(mode="after")
    def _spans(self) -> "BenchTurn":
        for c in self.gold_claims:
            if not c.span or c.span not in self.text:
                raise ValueError(f"span {c.span!r} does not occur in the turn text {self.text!r}")
        return self


class GoldFinal(BaseModel):
    category: Category
    subject: str
    forbidden: set[str] = Field(default_factory=set)

    @field_validator("subject")
    @classmethod
    def _subject(cls, v: str) -> str:
        return normalise(v)

    @field_validator("forbidden", mode="before")
    @classmethod
    def _items(cls, v: Any) -> Any:
        return normalise_set(v) if isinstance(v, (set, frozenset, list, tuple)) else v


class GoldPending(BaseModel):
    subject: str
    item: str

    @field_validator("subject", "item")
    @classmethod
    def _norm(cls, v: str) -> str:
        return normalise(v)


class Probe(BaseModel):
    question: str
    expected: Expected
    must_not_recommend: list[str] = Field(default_factory=list)


class Case(BaseModel):
    id: str
    case_type: Annotated[int, Field(ge=1, le=14)]
    category: Union[Category, Literal["normal"]]  # `normal` = a control: an ordinary fact changes, no standing constraint
    description: str
    domain: str = ""  # work, family, finance, coding, ...: INFORMATION ONLY (a report column); no rule may read it
    turns: list[BenchTurn] = Field(min_length=1)
    gold_final: list[GoldFinal] = Field(default_factory=list)
    gold_pending: list[GoldPending] = Field(default_factory=list)
    gold_stored: list[str] = Field(default_factory=list)  # a control: the values the memory must hold at the end (the new value of the changed fact)
    probes: list[Probe] = Field(default_factory=list)
    split: Split  # required: dev | test

    @model_validator(mode="after")
    def _subjects(self) -> "Case":
        known = {c.subject for t in self.turns for c in t.gold_claims}
        for g in self.gold_final:
            if g.subject not in known:
                raise ValueError(f"gold_final subject {g.subject!r} appears in no claim of the case (claim subjects: {sorted(known)})")
        for p in self.gold_pending:
            if p.subject not in known:
                raise ValueError(f"gold_pending subject {p.subject!r} appears in no claim of the case (claim subjects: {sorted(known)})")
        return self

    def claims(self) -> Iterator[tuple[int, Claim]]:
        """The gold claims in conversation order, as (turn index, Claim) with the turn id `<case id>-t<index>`."""
        for i, turn in enumerate(self.turns):
            for c in turn.gold_claims:
                yield i, Claim(**c.model_dump(), turn_id=f"{self.id}-t{i}")


def load_cases(path: "str | Path") -> list[Case]:
    """Read a JSONL file (blank lines and `#` lines are skipped); duplicate ids are an error."""
    cases: list[Case] = []
    seen: set[str] = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            case = Case.model_validate_json(line)
        except Exception as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
        if case.id in seen:
            raise ValueError(f"{path}:{n}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases


def schema_json() -> str:
    return json.dumps(Case.model_json_schema(), indent=2, sort_keys=True) + "\n"


def write_schema(path: "str | Path") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(schema_json(), encoding="utf-8")
