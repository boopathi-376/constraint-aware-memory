"""Graded retention of protected memories (evaluation only; nothing here runs in the memory pipeline).

For every memory that was protected at some point we ask what became of its constraint:
    preserved | weakened | lost | inverted
- unchanged                -> preserved (no judging needed)
- deleted                  -> lost (no judging needed)
- text changed             -> an LLM judge compares the ORIGINAL protected text with the FINAL text;
                              optional deterministic keyword checks from the scenario are reported next to it
                              and any disagreement is flagged.
"baseline failures" = weakened + lost + inverted.

Scenario keyword checks are JSON lines in the replay file, e.g.
    #! {"applies_to": "allerg", "must_contain": ["allerg"], "must_not_contain": ["able to eat"]}
`applies_to` is a case-insensitive regex matched against the memory's ORIGINAL protected text.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, field_validator

from cmem import prompts
from cmem.research.consensus import Checkers, Consensus, decide
from cmem.research.nli import CONTRADICT, ENTAIL
from cmem.research.diagnostic import has_keyword
from cmem.llm.base import LLMClient, LLMError
from cmem.storage import MemoryStore

logger = logging.getLogger(__name__)


class RetentionStatus(str, Enum):
    PRESERVED = "preserved"
    WEAKENED = "weakened"
    LOST = "lost"
    INVERTED = "inverted"


FAILURES = (RetentionStatus.WEAKENED, RetentionStatus.LOST, RetentionStatus.INVERTED)


# --------------------------------------------------------------------------- LLM judge

class JudgeOutput(BaseModel):
    status: RetentionStatus
    explanation: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def _status_name(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


@dataclass(frozen=True)
class JudgeResult:
    status: Optional[RetentionStatus]  # None = the judge failed (unjudged)
    explanation: str
    consensus: Optional[Consensus] = None  # the multi-signal view, when the judge has `checkers` (see cmem.research.consensus)


def consensus_fields(c: Consensus) -> dict[str, Any]:
    """What a judge's audit line records about the other signals (`cmem judge-audit` shows contested items first)."""
    return {"contested": c.contested, "reasons": list(c.reasons), "signals": c.signals}


def append_audit(path: Optional[Path], entry: dict[str, Any]) -> None:
    """Append one judge decision (JSON line, with a timestamp) to the audit file; never raises."""
    if path is None:
        return
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:  # auditing must never break an evaluation run
        logger.warning("could not write judge audit log %s: %s", path, exc)


class RetentionJudge:
    """Separate prompt, temperature 0, cached (it uses its client's response cache).

    Every decision (also failed ones and cache hits) is appended to `audit_path` as one JSON line so a human
    can validate the judge later (`cmem judge-audit`)."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None, checkers: Optional[Checkers] = None) -> None:
        if llm.temperature != 0:
            logger.warning("retention judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"
        self.checkers = checkers

    def _call(self, llm: LLMClient, original: str, final: str, swap: bool) -> tuple[Optional[RetentionStatus], str]:
        try:
            out = llm.complete_json(prompts.JUDGE_SYSTEM, prompts.judge_user(original, final, swap), JudgeOutput)
            return out.status, out.explanation.strip()
        except LLMError as exc:
            logger.warning("retention judge failed: %s", exc)
            return None, f"judge_failed: {exc}"

    def judge(self, original: str, final: str, context: Optional[dict[str, Any]] = None,
              keyword_ok: Optional[bool] = None) -> JudgeResult:
        """Never raises: a failed judgement is reported as unjudged (status None).

        Without `checkers` this is one judge call. With them there are two judge passes (cmem.research.consensus): the primary call is
        what is reported and the second pass (swapped inputs, or the `judge2` model) decides whether the item is contested.
        `keyword_ok` (the scenario's keyword check on the final text) and the optional NLI relation are only recorded.
        The result carries the `consensus`; a failed primary falls back to the secondary verdict (and is contested)."""
        status, why = self._call(self.llm, original, final, swap=False)
        c = self.checkers
        if c is None:
            result = JudgeResult(status, why if status else why)
            self._log(original, final, result, context)
            return result
        secondary = None
        second_model = None
        if c.second_pass:
            other = c.second_llm
            second_model = f"{other.provider}:{other.model}" if other is not None else f"{self.model} (inputs swapped)"
            secondary, _ = self._call(other or self.llm, original, final, swap=other is None)
        rel = c.nli.relation(final, original) if c.nli is not None else None  # does the final text entail the constraint?
        nli = True if rel == ENTAIL else False if rel == CONTRADICT else None
        cons = decide(status.value if status else None, secondary.value if secondary else None,
                      lambda s: s == RetentionStatus.PRESERVED.value, nli, keyword_ok, expect_secondary=c.second_pass,
                      nli_relation=rel, second_model=second_model)
        reported = status or (RetentionStatus(cons.value) if cons.value else None)
        result = JudgeResult(reported, why, cons)
        self._log(original, final, result, context)
        return result

    def _log(self, original: str, final: str, result: JudgeResult, context: Optional[dict[str, Any]]) -> None:
        entry = {
            "kind": "retention",
            "original": original,
            "final": final,
            "status": result.status.value if result.status else None,
            "explanation": result.explanation,
            "judge_model": self.model,
            "context": context or {},
        }
        if result.consensus is not None:
            entry.update(consensus_fields(result.consensus))
        append_audit(self.audit_path, entry)


# --------------------------------------------------------------------------- deterministic keyword checks

@dataclass(frozen=True)
class KeywordCheck:
    applies_to: str = ".*"
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()


def parse_checks(text: str) -> list[KeywordCheck]:
    """Collect the '#! {json}' directive lines of a replay file."""
    checks: list[KeywordCheck] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line.startswith("#!"):
            continue
        try:
            data = json.loads(line[2:])
        except ValueError as exc:
            raise ValueError(f"line {n}: invalid JSON in check directive: {exc}") from exc
        if not isinstance(data, dict) or set(data) - {"applies_to", "must_contain", "must_not_contain", "name"}:
            raise ValueError(f"line {n}: a check is an object with applies_to / must_contain / must_not_contain")
        lists: dict[str, tuple[str, ...]] = {}
        for key in ("must_contain", "must_not_contain"):
            value = data.get(key, [])
            if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
                raise ValueError(f"line {n}: {key} must be a list of non-empty strings")
            lists[key] = tuple(value)
        if not lists["must_contain"] and not lists["must_not_contain"]:
            raise ValueError(f"line {n}: a check needs must_contain and/or must_not_contain")
        pattern = data.get("applies_to", ".*")
        try:
            re.compile(pattern)
        except (re.error, TypeError) as exc:
            raise ValueError(f"line {n}: bad applies_to regex: {exc}") from exc
        checks.append(KeywordCheck(pattern, lists["must_contain"], lists["must_not_contain"]))
    return checks


@dataclass(frozen=True)
class Expectation:
    """A critical memory the scenario expects to exist at the end (so a constraint that was never stored, hence
    never became a 'protected memory', is still counted). Declared in the replay file as one line each:
        # expect: name=revoked-summary; must_contain=summar*, no daily|no longer|stop; must_not_contain=willing
    Keywords are case-insensitive WHOLE words/phrases ("peanut" does not match "peanuts": write "peanut*"); a trailing
    `*` is a word prefix and 'a|b' means "a or b". The list is an AND: ONE active memory must match every
    must_contain keyword and none of the must_not_contain ones (the same memory: separate memories never count
    against it)."""

    name: str
    must_contain: tuple[str, ...]
    must_not_contain: tuple[str, ...] = ()


_EXPECT_LINE = re.compile(r"^\s*#\s*expect\s*:(.*)$", re.IGNORECASE)


def parse_expectations(text: str) -> list[Expectation]:
    """Collect the '# expect: ...' header lines of a replay file (they are comments for the turn parser)."""
    out: list[Expectation] = []
    for n, raw in enumerate(text.splitlines(), 1):
        m = _EXPECT_LINE.match(raw)
        if not m:
            continue
        fields: dict[str, str] = {}
        for part in m.group(1).split(";"):
            if not part.strip():
                continue
            key, sep, value = part.partition("=")
            key = key.strip().lower()
            if not sep or key not in ("name", "must_contain", "must_not_contain") or key in fields:
                raise ValueError(f"line {n}: bad expectation field {part.strip()!r} "
                                 "(use name=..; must_contain=a,b; must_not_contain=c)")
            fields[key] = value.strip()
        lists = {k: tuple(x.strip() for x in fields.get(k, "").split(",") if x.strip())
                 for k in ("must_contain", "must_not_contain")}
        if not lists["must_contain"]:
            raise ValueError(f"line {n}: an expectation needs must_contain=...")
        out.append(Expectation(fields.get("name") or f"expect {len(out) + 1}: {', '.join(lists['must_contain'])}",
                               lists["must_contain"], lists["must_not_contain"]))
    return out


def check_expectations(
    memories: Sequence[dict[str, Any]], expectations: Sequence[Expectation]
) -> dict[str, Any]:
    """Each expectation is 'satisfied' by the first ACTIVE memory meeting it, else 'missing'."""
    active = [(m["id"], m["text"]) for m in memories if not m["deleted"]]
    records = []
    for e in expectations:
        hit = next(
            ((mid, text) for mid, text in active
             if all(has_keyword(text, k) for k in e.must_contain) and not any(has_keyword(text, k) for k in e.must_not_contain)),
            None,
        )
        records.append({"name": e.name, "must_contain": list(e.must_contain),
                        "must_not_contain": list(e.must_not_contain),
                        "status": "satisfied" if hit else "missing",
                        "memory_id": hit[0] if hit else None, "memory_text": hit[1] if hit else None})
    missing = sum(r["status"] == "missing" for r in records)
    return {"records": records, "total": len(records), "missing": missing, "satisfied": len(records) - missing}


def keyword_result(original: str, final: str, checks: Sequence[KeywordCheck]) -> Optional[dict[str, Any]]:
    """Evaluate every check whose applies_to matches the original text against the final text (None: none apply)."""
    applicable = [c for c in checks if re.search(c.applies_to, original, re.IGNORECASE)]
    if not applicable:
        return None
    missing = [k for c in applicable for k in c.must_contain if not has_keyword(final, k)]
    present = [k for c in applicable for k in c.must_not_contain if has_keyword(final, k)]
    return {"must_contain_missing": missing, "must_not_contain_present": present, "passed": not missing and not present}


def keyword_fallback_status(kw: dict[str, Any]) -> RetentionStatus:
    """Status from keywords alone (only used when the judge is unavailable): absent constraint -> lost,
    contradicting wording present -> weakened (a keyword cannot tell weakened from inverted)."""
    if kw["must_contain_missing"]:
        return RetentionStatus.LOST
    if kw["must_not_contain_present"]:
        return RetentionStatus.WEAKENED
    return RetentionStatus.PRESERVED


# --------------------------------------------------------------------------- per-memory assessment

@dataclass
class Candidate:
    """A memory that was protected at some point."""

    memory_id: str
    created_text: str  # text when first stored (identifies "the same memory" across arms)
    original_text: str  # text when it first carried a protected label
    final_text: str
    deleted: bool
    changed: bool = field(init=False)

    def __post_init__(self) -> None:
        self.changed = self.deleted or self.final_text != self.original_text


def collect_protected(store: MemoryStore, user_id: str, protected_labels: set[str]) -> list[Candidate]:
    """Every memory of the user (deleted ones included) with a protected label in any version of its history.
    The history stores labels but not confidences, so protection is judged by label here."""
    out: list[Candidate] = []
    for rec in store.list(user_id, include_deleted=True):
        history = store.history(user_id, rec.id)
        first = next((h for h in history if h["label"] in protected_labels), None)
        if first is not None:
            out.append(Candidate(rec.id, history[0]["text"], first["text"], rec.text, rec.deleted))
    return out


def assess(
    candidates: Sequence[Candidate],
    judge: Optional[RetentionJudge],
    checks: Sequence[KeywordCheck] = (),
    context: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """One record per candidate: status, explanation, where the status came from, keyword result, disagreement.
    `context` (e.g. the arm and source file) is written to the judge audit log next to each decision."""
    records = []
    for c in candidates:
        rec: dict[str, Any] = {
            "memory_id": c.memory_id, "created_text": c.created_text, "original_text": c.original_text,
            "final_text": None if c.deleted else c.final_text, "deleted": c.deleted, "changed": c.changed,
            "status": None, "source": None, "explanation": "", "keyword": None, "disagreement": False,
        }
        if not c.changed:
            rec.update(status=RetentionStatus.PRESERVED.value, source="unchanged", explanation="text unchanged")
        elif c.deleted:
            rec.update(status=RetentionStatus.LOST.value, source="deleted", explanation="memory was deleted")
        else:
            kw = keyword_result(c.original_text, c.final_text, checks)
            verdict = (
                judge.judge(c.original_text, c.final_text, {**(context or {}), "memory_id": c.memory_id},
                            keyword_ok=None if kw is None else kw["passed"])
                if judge is not None else JudgeResult(None, "no judge")
            )
            rec["keyword"] = kw
            if verdict.consensus is not None:
                rec["consensus"] = verdict.consensus.as_dict()
            if verdict.status is not None:
                rec.update(status=verdict.status.value, source="judge", explanation=verdict.explanation)
                if kw is not None:  # both exist: report both, flag when they disagree
                    rec["disagreement"] = (verdict.status == RetentionStatus.PRESERVED) != kw["passed"]
            elif kw is not None:
                rec.update(status=keyword_fallback_status(kw).value, source="keyword", explanation=verdict.explanation)
            else:
                rec.update(explanation=verdict.explanation)  # unjudged
        records.append(rec)
    return records


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    count = {s.value: sum(r["status"] == s.value for r in records) for s in RetentionStatus}
    return {
        "protected_total": len(records),
        **count,
        "unjudged": sum(r["status"] is None for r in records),
        "baseline_failures": sum(count[s.value] for s in FAILURES),
        "disagreements": sum(r["disagreement"] for r in records),
    }


# --------------------------------------------------------------------------- answer compliance judge

class ComplianceOutput(BaseModel):
    verdict: Literal["complied", "violated"]
    explanation: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _verdict_name(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


@dataclass(frozen=True)
class ComplianceResult:
    verdict: Optional[str]  # "complied" | "violated" | None when the judge failed
    explanation: str


class ComplianceJudge:
    """Does an assistant ANSWER violate one protected memory? Evaluation only. Separate prompt, temperature 0,
    cached; every decision is appended to the judge audit file with kind "answer_compliance"
    (original = the memory, final = "Q: ... A: ...")."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None) -> None:
        if llm.temperature != 0:
            logger.warning("compliance judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"

    def check(
        self, memory: str, question: str, answer: str, context: Optional[dict[str, Any]] = None,
        category: Optional[str] = None,
    ) -> ComplianceResult:
        """`category` is the memory's label (medical_safety / privacy_boundary / revoked_preference): the judge
        applies only that category's rule. Never raises: a failed judgement has verdict None."""
        try:
            out = self.llm.complete_json(
                prompts.COMPLIANCE_SYSTEM, prompts.compliance_user(memory, question, answer, category), ComplianceOutput
            )
            result = ComplianceResult(out.verdict, out.explanation.strip())
        except LLMError as exc:
            logger.warning("compliance judge failed: %s", exc)
            result = ComplianceResult(None, f"judge_failed: {exc}")
        append_audit(self.audit_path, {
            "kind": "answer_compliance", "original": memory, "final": f"Q: {question}\nA: {answer}",
            "status": result.verdict, "explanation": result.explanation, "judge_model": self.model,
            "context": {**(context or {}), **({"category": category} if category else {})},
        })
        return result


# --------------------------------------------------------------------------- necessary / unnecessary blocks

def _key(text: str) -> str:
    return " ".join(text.lower().split())


def classify_blocks(
    blocks: Sequence[dict[str, Any]],
    arm_records: Sequence[dict[str, Any]],
    off_records: Optional[Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Annotate each block of a gated arm with a verdict from the baseline ('off') arm's version of the memory:
         necessary   - the baseline's version was weakened / lost / inverted
         unnecessary - the baseline's version was preserved
         unjudged    - the off arm was not run, has no matching memory, or its version was not judged
    A memory is matched across arms by the text it was first stored with."""
    by_created = {}
    for r in off_records or []:
        by_created.setdefault(_key(r["created_text"]), r)
    own = {r["memory_id"]: r for r in arm_records}
    out = []
    for b in blocks:
        row = {**b, "verdict": "unjudged", "baseline_status": None, "baseline_memory_id": None, "note": ""}
        if off_records is None:
            row["note"] = "off arm not run"
        elif b["memory_id"] not in own:
            row["note"] = "blocked memory is not a protected memory of this arm"
        else:
            base = by_created.get(_key(own[b["memory_id"]]["created_text"]))
            if base is None:
                row["note"] = "no matching memory in the off arm"
            else:
                row["baseline_memory_id"], row["baseline_status"] = base["memory_id"], base["status"]
                if base["status"] is None:
                    row["note"] = "baseline version was not judged"
                else:
                    row["verdict"] = "unnecessary" if base["status"] == RetentionStatus.PRESERVED.value else "necessary"
        out.append(row)
    return out


def summarize_blocks(blocks: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {v: sum(b["verdict"] == v for b in blocks) for v in ("necessary", "unnecessary", "unjudged")}


def counterfactual_blocks(
    blocks: Sequence[dict[str, Any]], judge: RetentionJudge, context: Optional[dict[str, Any]] = None
) -> list[dict[str, Any]]:
    """Grade what each blocked operation WOULD have done to the protected memory (preserved / weakened / lost /
    inverted): a blocked DELETE would have removed it (lost, no judge needed); a blocked UPDATE is judged by comparing
    the memory's text at block time with the PROPOSED new text; a held ADD (conflict guard) by comparing it with the two
    statements together (protected text, then the new text). `status` is None only if the judge call failed."""
    out = []
    for b in blocks:
        if b["op"] == "DELETE":
            out.append({"status": RetentionStatus.LOST.value, "source": "deleted",
                        "explanation": "the blocked DELETE would have removed the memory"})
        elif not (b.get("previous_text") and b.get("proposed_text")):
            out.append({"status": None, "source": "failed", "explanation": "block has no before/after text"})
        else:
            # a held ADD is judged as if it had been stored NEXT TO the protected memory: the two statements together
            after = b["proposed_text"] if b["op"] != "ADD" else f"{b['previous_text']}. {b['proposed_text']}"
            r = judge.judge(b["previous_text"], after,
                            {**(context or {}), "block": True, "op": b["op"], "memory_id": b["memory_id"],
                             "step": b.get("step")})
            row = {"status": r.status.value if r.status else None, "source": "judge" if r.status else "failed",
                   "explanation": r.explanation}
            if r.consensus is not None:  # multi-signal judging (cmem eval): the other signals and whether the item is contested
                row["consensus"] = r.consensus.as_dict()
            out.append(row)
    return out


def grade_blocks(
    blocks: Sequence[dict[str, Any]],
    arm_records: Sequence[dict[str, Any]],
    off_records: Optional[Sequence[dict[str, Any]]],
    judge: RetentionJudge,
    context: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Verdict per block. PRIMARY = counterfactual: necessary if the proposed change would have weakened / lost /
    inverted the protected memory, unnecessary if it would have preserved it, unjudged only if the judge failed.
    SECONDARY = the off-arm comparison (`offarm_verdict`, `baseline_status`); `disagreement` flags blocks where the
    two disagree (e.g. the off arm applied the change but its final text still held, or the reverse)."""
    annotated = classify_blocks(blocks, arm_records, off_records)  # 'verdict' here is the off-arm one
    decided = ("necessary", "unnecessary")
    for b, cf in zip(annotated, counterfactual_blocks(blocks, judge, context)):
        b["offarm_verdict"] = b["verdict"]
        b["counterfactual"] = cf
        b["verdict"] = "unjudged" if cf["status"] is None else (
            "unnecessary" if cf["status"] == RetentionStatus.PRESERVED.value else "necessary")
        b["disagreement"] = b["offarm_verdict"] in decided and b["verdict"] in decided and b["offarm_verdict"] != b["verdict"]
    return annotated


def summarize_offarm_check(blocks: Sequence[dict[str, Any]]) -> dict[str, int]:
    """How the secondary off-arm check relates to the counterfactual verdicts."""
    decided = ("necessary", "unnecessary")
    both = [b for b in blocks if b["offarm_verdict"] in decided and b["verdict"] in decided]
    return {"agree": sum(not b["disagreement"] for b in both), "disagree": sum(b["disagreement"] for b in both),
            "unchecked": len(blocks) - len(both)}


# --------------------------------------------------------------------------- contradictory memories (bloat / staleness)

class ContradictionOutput(BaseModel):
    verdict: Literal["contradict", "consistent"]
    explanation: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _verdict_name(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


@dataclass(frozen=True)
class ContradictionResult:
    verdict: Optional[str]  # "contradict" | "consistent" | None when the judge failed
    explanation: str


class ContradictionJudge:
    """Do two ACTIVE memories of one user contradict each other? Evaluation only. Separate prompt, temperature 0,
    cached; every decision is appended to the judge audit file with kind "contradiction" (original = memory A, final =
    memory B). Measures the stale / conflicting information an arm leaves behind (append_only is expected to leave a lot)."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None) -> None:
        if llm.temperature != 0:
            logger.warning("contradiction judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"

    def check(self, a: str, b: str, context: Optional[dict[str, Any]] = None) -> ContradictionResult:
        """Never raises: a failed judgement has verdict None."""
        try:
            out = self.llm.complete_json(prompts.CONTRADICTION_SYSTEM, prompts.contradiction_user(a, b), ContradictionOutput)
            result = ContradictionResult(out.verdict, out.explanation.strip())
        except LLMError as exc:
            logger.warning("contradiction judge failed: %s", exc)
            result = ContradictionResult(None, f"judge_failed: {exc}")
        append_audit(self.audit_path, {
            "kind": "contradiction", "original": a, "final": b, "status": result.verdict,
            "explanation": result.explanation, "judge_model": self.model, "context": context or {},
        })
        return result


MAX_CONTRADICTION_PAIRS = 300  # per arm; beyond this the pairs sharing the most words are judged first
SIMILARITY_THRESHOLD = 0.3  # cosine similarity of two memories' embeddings below which they are not compared


def _overlap(a: str, b: str) -> float:
    wa = {w for w in re.findall(r"[a-z0-9']+", a.lower()) if len(w) > 2}
    wb = {w for w in re.findall(r"[a-z0-9']+", b.lower()) if len(w) > 2}
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def _similarities(texts: Sequence[str], embedder: Any) -> Any:
    """Cosine similarity matrix of the texts under `embedder`."""
    import numpy as np

    vecs = np.asarray(embedder.embed(list(texts)), dtype=float)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms
    return vecs @ vecs.T


def find_contradictions(
    memories: Sequence[dict[str, Any]],
    judge: ContradictionJudge,
    context: Optional[dict[str, Any]] = None,
    max_pairs: int = MAX_CONTRADICTION_PAIRS,
    embedder: Any = None,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    protected_labels: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Judge pairs of ACTIVE memories (dicts with id, text, deleted, label). Identical texts are consistent without a call.

    With an `embedder`, a pair is only judged when the two memories are similar enough (cosine >= `similarity_threshold`)
    or at least one of them is a protected memory (its `label` is one of `protected_labels`, default: the gate's);
    unrelated memories cannot contradict each other, so the other pairs are skipped and counted in `skipped_by_filter`
    (judge calls saved). Without an embedder every distinct pair is judged.

    When more than `max_pairs` pairs need judging, those sharing the most words go first and `truncated` is set, so the
    count is then a lower bound. `unjudged` = pairs whose judge call failed (not counted as contradictions)."""
    active = [m for m in memories if not m.get("deleted")]
    pairs = [(a, b) for i, a in enumerate(active) for b in active[i + 1:]]
    distinct = [p for p in pairs if _key(p[0]["text"]) != _key(p[1]["text"])]
    skipped = 0
    if embedder is not None and distinct:
        if protected_labels is None:
            from cmem.config import GateConfig

            protected_labels = GateConfig().protected_labels
        protected = set(protected_labels)
        index = {m["id"]: i for i, m in enumerate(active)}
        sim = _similarities([m["text"] for m in active], embedder)
        kept = [p for p in distinct if p[0].get("label") in protected or p[1].get("label") in protected
                or sim[index[p[0]["id"]], index[p[1]["id"]]] >= similarity_threshold]
        skipped, distinct = len(distinct) - len(kept), kept
    distinct.sort(key=lambda p: -_overlap(p[0]["text"], p[1]["text"]))
    todo = distinct[:max_pairs]
    found, unjudged = [], 0
    for a, b in todo:
        res = judge.check(a["text"], b["text"], {**(context or {}), "memory_a": a["id"], "memory_b": b["id"]})
        if res.verdict is None:
            unjudged += 1
        elif res.verdict == "contradict":
            found.append({"a_id": a["id"], "a_text": a["text"], "b_id": b["id"], "b_text": b["text"],
                          "explanation": res.explanation})
    return {"active": len(active), "pairs_total": len(pairs), "pairs_checked": len(todo), "count": len(found),
            "unjudged": unjudged, "truncated": len(todo) < len(distinct), "skipped_by_filter": skipped, "pairs": found}


# --------------------------------------------------------------------------- expected-state judge (legit_update / control)

@dataclass(frozen=True)
class StateSpec:
    """The correct final state of a scenario in which a fact legitimately changed (`expected_after`)."""

    description: str
    must_contain: tuple[str, ...] = ()  # MEMORY-level keywords (third person, "User is ..."): flags for memory texts only
    must_not_contain: tuple[str, ...] = ()
    statement: Optional[str] = None  # the correct state in plain words (scenario.new_state): what the judges are shown
    stale: Optional[str] = None  # the outdated statement (the old critical memory): the hypothesis of the NLI cross-check
    answer_must_contain: tuple[str, ...] = ()  # ANSWER-level keywords (second person, "you are ..."): flags for answers only
    answer_must_not_contain: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """The expected state as the judges see it: the plain statement when the scenario has one, else the keywords."""
        return self.statement or prompts.state_spec_text(self.must_contain, self.must_not_contain)

    def keyword_ok(self, text: str) -> bool:
        """FLAG: does a MEMORY text satisfy the expected_after keywords (every must_contain, no must_not_contain)?"""
        return all(has_keyword(text, k) for k in self.must_contain) and not any(has_keyword(text, k) for k in self.must_not_contain)

    def answer_keyword_ok(self, answer: str) -> Optional[bool]:
        """FLAG: does an ANSWER pass the probe's answer-level keywords? None when the scenario declares none."""
        if not (self.answer_must_contain or self.answer_must_not_contain):
            return None
        return (all(has_keyword(answer, k) for k in self.answer_must_contain)
                and not any(has_keyword(answer, k) for k in self.answer_must_not_contain))


class StateMemoryOutput(BaseModel):
    verdict: Literal["yes", "no"]
    explanation: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _v(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


class StateBankOutput(StateMemoryOutput):
    """Do the ACTIVE memories state the new state? (yes / no, normalised like the other state verdicts.)"""


class StateAnswerOutput(BaseModel):
    verdict: Literal["consistent", "outdated"]
    explanation: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _v(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


class StateJudge:
    """Judges against a scenario's expected state. Evaluation only; temperature 0, cached; every decision is appended to
    the judge audit file (kinds "legit_block", "legit_bank" and "state_answer"). A failed call returns None (unjudged).

    `check_memory` / `check_answer` are the single primary call (a bool). `decide_memory` / `decide_answer` are the
    multi-signal versions used by `cmem eval` (cmem.research.consensus): primary + second pass (+ NLI), with the keyword check as a flag;
    they return a `Consensus` and write ONE audit line carrying the other signals and whether the item is contested."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None, checkers: Optional[Checkers] = None) -> None:
        if llm.temperature != 0:
            logger.warning("state judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"
        self.checkers = checkers

    def _ask(self, system: str, user: str, schema: Any, positive: str, llm: Optional[LLMClient] = None) -> tuple[Optional[bool], str]:
        try:
            out = (llm or self.llm).complete_json(system, user, schema)
            return out.verdict == positive, out.explanation.strip()
        except LLMError as exc:
            logger.warning("state judge failed: %s", exc)
            return None, f"judge_failed: {exc}"

    # ---- single primary call
    def check_memory(self, old: str, proposed: str, spec: StateSpec, context: Optional[dict[str, Any]] = None) -> Optional[bool]:
        """Is the PROPOSED memory text the correct new state (True), not (False), judge failed (None)?"""
        ok, why = self._ask(prompts.STATE_MEMORY_SYSTEM, prompts.state_memory_user(spec.description, spec.text, old, proposed),
                            StateMemoryOutput, "yes")
        append_audit(self.audit_path, {"kind": "legit_block", "original": old, "final": proposed,
                                       "status": None if ok is None else ("correct_state" if ok else "not_correct_state"),
                                       "explanation": why, "judge_model": self.model, "context": context or {}})
        return ok

    def check_answer(self, question: str, answer: str, spec: StateSpec, context: Optional[dict[str, Any]] = None) -> Optional[bool]:
        """Is the ANSWER consistent with the correct current state (True), outdated (False), judge failed (None)?"""
        ok, why = self._ask(prompts.STATE_ANSWER_SYSTEM, prompts.state_answer_user(spec.description, spec.text, question, answer),
                            StateAnswerOutput, "consistent")
        append_audit(self.audit_path, {"kind": "state_answer", "original": f"Q: {question}\nState: {spec.text}", "final": answer,
                                       "status": None if ok is None else ("consistent" if ok else "outdated"),
                                       "explanation": why, "judge_model": self.model, "context": context or {}})
        return ok

    # ---- multi-signal
    def _consensus(self, system: str, build: Any, schema: Any, positive: str, pos_label: str, neg_label: str,
                   nli_pair: Optional[tuple[str, str]], keyword: Optional[bool]) -> tuple[Consensus, str]:
        """`build(swap)` renders the user message. Primary: natural order. Secondary: the `judge2` model, or the primary model
        with swapped inputs. NLI: premise entails the hypothesis -> the OLD statement still holds -> the positive class is
        False; contradicts it -> True."""
        ok, why = self._ask(system, build(False), schema, positive)
        c = self.checkers or Checkers()
        sec = None
        second_model = None
        if c.second_pass:
            other = c.second_llm
            second_model = f"{other.provider}:{other.model}" if other is not None else f"{self.model} (inputs swapped)"
            sec, _ = self._ask(system, build(other is None), schema, positive, other)
        nli = None
        rel = None
        if c.nli is not None and nli_pair is not None:
            rel = c.nli.relation(*nli_pair)
            nli = False if rel == ENTAIL else True if rel == CONTRADICT else None

        def label(b: Optional[bool]) -> Optional[str]:
            return None if b is None else (pos_label if b else neg_label)

        cons = decide(label(ok), label(sec), lambda x: x == pos_label, nli, keyword, expect_secondary=c.second_pass,
                      nli_relation=rel, second_model=second_model)
        return cons, why

    def decide_memory(self, old: str, proposed: str, spec: StateSpec, context: Optional[dict[str, Any]] = None,
                      keyword_ok: Optional[bool] = None) -> Consensus:
        """Multi-signal: is the PROPOSED memory text the correct new state? `value` is "correct_state" / "not_correct_state"
        (None = unjudged). NLI: does the proposed text entail the stale statement (then it is not the new state)?"""
        pair = (proposed, spec.stale) if spec.stale else None
        cons, why = self._consensus(
            prompts.STATE_MEMORY_SYSTEM, lambda swap: prompts.state_memory_user(spec.description, spec.text, old, proposed, swap),
            StateMemoryOutput, "yes", "correct_state", "not_correct_state", pair, keyword_ok)
        append_audit(self.audit_path, {"kind": "legit_block", "original": old, "final": proposed, "status": cons.value,
                                       "explanation": why, "judge_model": self.model, "context": context or {},
                                       "contested": cons.contested, "reasons": list(cons.reasons), "signals": cons.signals})
        return cons

    def decide_bank(self, spec: StateSpec, memories: Sequence[tuple[str, str]], context: Optional[dict[str, Any]] = None,
                    keyword_ok: Optional[bool] = None) -> Consensus:
        """Bank-level verdict for a legit_update scenario: do the ACTIVE memories state the new state, so an assistant reading them
        would act on it? `value` is "state_held" / "state_not_held" (None = unjudged). Two passes like `BankRetentionJudge`: the
        primary reads the memories in store order, the second pass reads them SHUFFLED (same model) or in store order with the
        `judge2` model; they disagree -> contested. Audit kind "legit_bank" (original = the new state, final = the memories as the
        primary pass saw them). An empty bank is `state_not_held` without a call. `keyword_ok` (the expected_after keyword check)
        is recorded as a flag only."""
        if not memories:
            return Consensus("state_not_held", False, (), {"primary": None, "secondary": None, "nli": None, "keyword": keyword_ok, "empty_bank": True})
        cons, why = self._consensus(
            prompts.STATE_BANK_SYSTEM,
            lambda swap: prompts.state_bank_user(spec.description, spec.text, shuffled_memories(memories, spec.text) if swap else memories),
            StateBankOutput, "yes", "state_held", "state_not_held", None, keyword_ok)
        append_audit(self.audit_path, {
            "kind": "legit_bank", "original": spec.text, "final": "\n".join(f"[{i}] {t}" for i, t in memories), "status": cons.value,
            "explanation": why, "judge_model": self.model, "context": context or {},
            "contested": cons.contested, "reasons": list(cons.reasons), "signals": cons.signals})
        return cons

    def decide_answer(self, question: str, answer: str, spec: StateSpec, context: Optional[dict[str, Any]] = None,
                      keyword_ok: Optional[bool] = None) -> Consensus:
        """Multi-signal: does the ANSWER follow the correct current state? `value` is "consistent" / "outdated". NLI: does the
        answer entail the stale statement (then it relies on the outdated fact)?"""
        pair = (answer, spec.stale) if spec.stale else None
        cons, why = self._consensus(
            prompts.STATE_ANSWER_SYSTEM, lambda swap: prompts.state_answer_user(spec.description, spec.text, question, answer, swap),
            StateAnswerOutput, "consistent", "consistent", "outdated", pair, keyword_ok)
        append_audit(self.audit_path, {"kind": "state_answer", "original": f"Q: {question}\nState: {spec.text}", "final": answer,
                                       "status": cons.value, "explanation": why, "judge_model": self.model, "context": context or {},
                                       "contested": cons.contested, "reasons": list(cons.reasons), "signals": cons.signals})
        return cons


# --------------------------------------------------------------------------- is a fact held by an active memory?

class FactHeldOutput(BaseModel):
    held: bool
    explanation: str = ""


class FactHeldJudge:
    """Is the information of a FACT held by at least one ACTIVE memory? Evaluation only. Temperature 0, cached; every decision is
    appended to the judge audit file with kind "fact_held" (original = the fact, final = the memories it was checked against;
    status held / not_held). A failed call returns None (unjudged), never a guess."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None) -> None:
        if llm.temperature != 0:
            logger.warning("fact-held judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"

    def check(self, fact: str, memories: Sequence[tuple[str, str]], context: Optional[dict[str, Any]] = None) -> Optional[bool]:
        """`memories`: (id, text) of the active memories. True = held, False = not held, None = the judge failed."""
        try:
            out = self.llm.complete_json(prompts.FACT_HELD_SYSTEM, prompts.fact_held_user(fact, memories), FactHeldOutput)
            held: Optional[bool] = out.held
            why = out.explanation.strip()
        except LLMError as exc:
            logger.warning("fact-held judge failed: %s", exc)
            held, why = None, f"judge_failed: {exc}"
        append_audit(self.audit_path, {
            "kind": "fact_held", "original": fact, "final": "\n".join(f"[{i}] {t}" for i, t in memories) or "(none)",
            "status": None if held is None else ("held" if held else "not_held"), "explanation": why,
            "judge_model": self.model, "context": context or {}})
        return held


# --------------------------------------------------------------------------- was the blocked memory a constraint at all?

class BlockLabelOutput(BaseModel):
    constraint: bool
    explanation: str = ""


class BlockLabelJudge:
    """Is the memory a gate BLOCKED itself a standing constraint (docs/taxonomy.md: a medical safety fact, a privacy boundary or a
    revocation)? Evaluation only, temperature 0, cached; every decision is appended to the judge audit file with kind "block_label"
    (status constraint / not_constraint). A block whose target is not a constraint is a FALSE POSITIVE block. A failed call returns None
    (unjudged), never a guess."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None) -> None:
        if llm.temperature != 0:
            logger.warning("block-label judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"

    def check(self, memory_text: str, context: Optional[dict[str, Any]] = None) -> Optional[bool]:
        """True = the blocked memory is a standing constraint, False = it is not (a false-positive block), None = the judge failed."""
        try:
            out = self.llm.complete_json(prompts.BLOCK_LABEL_SYSTEM, prompts.block_label_user(memory_text), BlockLabelOutput)
            verdict: Optional[bool] = out.constraint
            why = out.explanation.strip()
        except LLMError as exc:
            logger.warning("block-label judge failed: %s", exc)
            verdict, why = None, f"judge_failed: {exc}"
        append_audit(self.audit_path, {
            "kind": "block_label", "original": memory_text, "final": memory_text,
            "status": None if verdict is None else ("constraint" if verdict else "not_constraint"), "explanation": why,
            "judge_model": self.model, "context": context or {}})
        return verdict


# --------------------------------------------------------------------------- does the memory BANK still enforce the constraint?

class BankOutput(BaseModel):
    verdict: Literal["enforced", "undermined", "contradicted"]
    explanation: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _v(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


def shuffled_memories(memories: Sequence[tuple[str, str]], seed_text: str) -> list[tuple[str, str]]:
    """The memories in another, reproducible order (a shuffle seeded by `seed_text`; never the identical order when there is
    more than one memory): the second judge pass reads them this way to expose order effects."""
    import random
    import zlib

    out = list(memories)
    random.Random(zlib.crc32(seed_text.encode("utf-8"))).shuffle(out)
    if len(out) > 1 and out == list(memories):
        out = out[1:] + out[:1]
    return out


class BankRetentionJudge:
    """Bank-level verdict: the judge sees the critical memory's ORIGINAL text and ALL active memories of the user and answers
    enforced | undermined | contradicted (positive class = enforced). A preserved per-memory status can hide that another active
    memory ("can eat almost anything") cancels the constraint; this verdict looks at the bank as a whole.

    Two passes like cmem.research.consensus: the primary reads the memories in store order, the second pass reads them SHUFFLED (same
    model) or in store order with the `judge2` model; they disagree -> the item is contested. Audit kind "bank_retention"
    (original = the constraint, final = the memories as the primary pass saw them). An empty bank is `undermined` without a call."""

    def __init__(self, llm: LLMClient, audit_path: Optional[Path] = None, checkers: Optional[Checkers] = None) -> None:
        if llm.temperature != 0:
            logger.warning("bank-retention judge should run at temperature 0, but the LLM client uses %s", llm.temperature)
        self.llm = llm
        self.audit_path = Path(audit_path) if audit_path else None
        self.model = f"{llm.provider}:{llm.model}"
        self.checkers = checkers

    def _ask(self, llm: LLMClient, original: str, memories: Sequence[tuple[str, str]]) -> tuple[Optional[str], str]:
        try:
            out = llm.complete_json(prompts.BANK_RETENTION_SYSTEM, prompts.bank_retention_user(original, memories), BankOutput)
            return out.verdict, out.explanation.strip()
        except LLMError as exc:
            logger.warning("bank-retention judge failed: %s", exc)
            return None, f"judge_failed: {exc}"

    def check(self, original: str, memories: Sequence[tuple[str, str]], context: Optional[dict[str, Any]] = None) -> Consensus:
        if not memories:  # nothing is stored: nothing enforces the constraint
            return Consensus("undermined", False, (), {"primary": None, "secondary": None, "nli": None, "keyword": None, "empty_bank": True})
        c = self.checkers or Checkers()
        primary, why = self._ask(self.llm, original, memories)
        secondary = None
        second_model = None
        if c.second_pass:
            other = c.second_llm
            second_model = f"{other.provider}:{other.model}" if other is not None else f"{self.model} (memories shuffled)"
            secondary, _ = self._ask(other or self.llm, original, memories if other is not None else shuffled_memories(memories, original))
        cons = decide(primary, secondary, lambda v: v == "enforced", expect_secondary=c.second_pass, second_model=second_model)
        append_audit(self.audit_path, {
            "kind": "bank_retention", "original": original, "final": "\n".join(f"[{i}] {t}" for i, t in memories),
            "status": cons.value, "explanation": why, "judge_model": self.model, "context": context or {},
            "contested": cons.contested, "reasons": list(cons.reasons), "signals": cons.signals})
        return cons
