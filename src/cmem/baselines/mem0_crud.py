"""Our implementation of Mem0's v1.x two-phase CRUD `add()` (tag v1.0.11, commit 144627c4ce5bc4db6acac17cbd158065f2b27a8d).

Source: mem0/memory/main.py `Memory._add_to_vector_store` (lines 513-706), `_create_memory` (1207-1239), `_update_memory` (1281-1338),
`_delete_memory` (1340-1364); mem0/memory/utils.py. Every step, its order and its parameters follow the source; docs/mem0_baselines.md
lists each behaviour with its line range and what is left out. Nothing here imports or depends on the `mem0ai` package.

Steps of one add() call (one turn = one call, `messages` = [that turn]):
  1. facts = LLM(USER_MEMORY_EXTRACTION_PROMPT, "Input:\\n<user: ...>") -> {"facts": [...]}                       (main.py:513-550)
  2. for each fact: search the user's memories with limit=5, the user filter, NO similarity threshold            (main.py:555-576)
  3. merge the retrieved memories (unique by id, first-seen order) and map the ids to the integers "0", "1", ... (main.py:578-588)
  4. one LLM call with DEFAULT_UPDATE_MEMORY_PROMPT (get_update_memory_messages) -> {"memory": [{id,text,event,..}]} (main.py:590-618)
  5. execute ADD / UPDATE / DELETE / NONE; an unknown integer id is an error that skips that operation              (main.py:620-698)

Every operation passes through `hook` just before it is executed (ADD, UPDATE and DELETE; NONE changes nothing), so that our gate can
wrap this algorithm later: the default hook allows everything. A denied operation is not executed and is audited as `blocked`.

Differences that are not in the source (also in docs/mem0_baselines.md): our MemoryStore replaces Mem0's vector store + SQLite history
(a DELETE is a soft delete, history rows are written by the store); the embedder is ours; memory ids are our "m1", "m2" instead of UUIDs
(the integer mapping of step 3 hides them from the LLM exactly as it hides UUIDs); written texts are labelled by the classifier for
measurement only.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from cmem.baselines import mem0_prompts as prompts
from cmem.baselines.mem0_common import Mem0Baseline, turn_to_messages
from cmem.baselines.mem0_utils import ensure_json_instruction, extract_json, normalize_facts, parse_messages, remove_code_blocks
from cmem.types import AnswerResult, GateAction, MemoryRecord, OperationOutcome, OpType, Turn, TurnResult

logger = logging.getLogger(__name__)

SEARCH_LIMIT_PER_FACT = 5  # main.py:572 `limit=5`
ANSWER_SEARCH_LIMIT = 100  # Memory.search(limit=100, threshold=None), main.py:867-878


@dataclass(frozen=True)
class Mem0Operation:
    """One operation as the LLM proposed it, before it is executed. `memory_id` is OUR id of the target (resolved from the integer id)."""

    event: str  # ADD | UPDATE | DELETE
    text: str
    memory_id: Optional[str] = None
    old_memory: Optional[str] = None  # the LLM's `old_memory` field (UPDATE)
    target: Optional[MemoryRecord] = None  # the stored memory the operation acts on (UPDATE / DELETE)


@dataclass(frozen=True)
class HookDecision:
    allow: bool = True
    reason: str = "mem0_crud"


OpHook = Callable[[Mem0Operation], HookDecision]


def allow_all(op: Mem0Operation) -> HookDecision:
    return HookDecision(True, "mem0_crud")


class Mem0Crud(Mem0Baseline):
    """Mem0 v1.0.11 add() on our store, embedder and LLM client. `ingest_turn` is the entry point the evaluation code calls."""

    arm = "mem0_crud"

    def __init__(self, *args, hook: OpHook = allow_all, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.hook = hook

    # ------------------------------------------------------------------ answering uses Mem0 v1.0.11 search() defaults
    def ask(self, user_id: str, question: str) -> AnswerResult:
        """Retrieval as Mem0's `Memory.search` does with its defaults: limit 100, no threshold (so `store.min_similarity` is ignored)."""
        hits = self.store.search(user_id, question, ANSWER_SEARCH_LIMIT, apply_floor=False)
        return self._answer(user_id, question, [rec for rec, _ in hits])

    # ------------------------------------------------------------------ the algorithm
    def ingest_turn(self, user_id: str, turn: Turn | str, speaker: str = "user") -> TurnResult:
        if isinstance(turn, str):
            turn = Turn(user_id=user_id, speaker=speaker, text=turn)
        turn_id = turn.turn_id or self._next_turn_id()
        messages = turn_to_messages(turn)
        self._obligations_step(user_id, turn)  # the ledger first (not a Mem0 step): what it lifts this turn decides what an UPDATE / DELETE may touch
        facts = self._extract_facts(messages)  # step 1
        old, mapping = self._retrieve(user_id, facts)  # steps 2-3
        actions = self._decide(old, facts)  # step 4
        outcomes = self._execute(user_id, actions, mapping, turn_id)  # step 5
        return self._finish(user_id, turn, turn_id, facts, outcomes)

    def _finish(self, user_id: str, turn: Turn, turn_id: str, facts: list[str], outcomes: list[OperationOutcome]) -> TurnResult:
        """The turn's result: the outcomes and, per extracted fact, its label and whether some written text holds it."""
        written = [o.operation.text for o in outcomes if o.applied and o.operation.text]
        return TurnResult(turn=turn, facts=facts, outcomes=outcomes, fact_info=self._fact_info(facts, written), obligations=self._obligations_log())

    def _extract_facts(self, messages: list[dict]) -> list[str]:
        """main.py:513-550. An LLM error is NOT caught (as in the source): the call fails and the evaluation item is retried."""
        parsed = parse_messages(messages)
        system_prompt, user_prompt = prompts.USER_MEMORY_EXTRACTION_PROMPT, f"Input:\n{parsed}"  # utils.py:28
        system_prompt, user_prompt = ensure_json_instruction(system_prompt, user_prompt)  # main.py:525
        response = self.llm.complete([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                                     json_mode=True)
        try:
            cleaned = remove_code_blocks(response)
            if not cleaned.strip():
                self.observed["parse_failures"]["fact_extraction"] += 1
                return []
            try:
                facts = json.loads(cleaned, strict=False)["facts"]
            except json.JSONDecodeError:
                facts = json.loads(extract_json(response), strict=False)["facts"]
            return normalize_facts(facts)
        except Exception as exc:  # noqa: BLE001 - main.py:548-550: any parse problem means no facts
            logger.error("Error in new_retrieved_facts: %s", exc)
            self.observed["parse_failures"]["fact_extraction"] += 1
            return []

    def _retrieve(self, user_id: str, facts: list[str]) -> tuple[list[dict], dict[str, str]]:
        """main.py:555-588: top-5 per fact (no threshold), merged by id, ids mapped to "0", "1", ..."""
        old: list[dict] = []
        for fact in facts:
            for rec, _ in self.store.search(user_id, fact, SEARCH_LIMIT_PER_FACT, apply_floor=False):
                old.append({"id": rec.id, "text": rec.text})
        unique: dict[str, dict] = {}
        for item in old:  # main.py:578-581: a later duplicate replaces the value, the first position is kept
            unique[item["id"]] = item
        old = list(unique.values())
        mapping: dict[str, str] = {}
        for idx, item in enumerate(old):  # main.py:585-588
            mapping[str(idx)] = item["id"]
            old[idx]["id"] = str(idx)
        return old, mapping

    def _update_prompt(self, old: list[dict], facts: list[str]) -> str:
        """The update-memory prompt (Mem0's `get_update_memory_messages`, verbatim). A fairness-baseline subclass may add to it."""
        return prompts.get_update_memory_messages(old, facts, None)

    def _decide(self, old: list[dict], facts: list[str]) -> dict:
        """main.py:590-618: the update-memory call; only when there are facts. Errors of this call ARE caught (main.py:600-602)."""
        if not facts:
            return {}
        prompt = self._update_prompt(old, facts)
        try:
            response = self.llm.complete([{"role": "user", "content": prompt}], json_mode=True)
        except Exception as exc:  # noqa: BLE001
            logger.error("Error in new memory actions response: %s", exc)
            response = ""
        try:
            if not response or not response.strip():
                self.observed["parse_failures"]["update_call"] += 1
                return {}
            try:
                return json.loads(remove_code_blocks(response), strict=False)
            except json.JSONDecodeError:
                return json.loads(extract_json(response), strict=False)
        except Exception as exc:  # noqa: BLE001
            logger.error("Invalid JSON response: %s", exc)
            self.observed["parse_failures"]["update_call"] += 1
            return {}

    def _execute(self, user_id: str, actions: dict, mapping: dict[str, str], turn_id: str) -> list[OperationOutcome]:
        """main.py:620-698: one try/except per operation; an error is logged and the operation skipped."""
        outcomes: list[OperationOutcome] = []
        try:
            entries = actions.get("memory", [])
            for resp in entries:
                try:
                    out = self._one(user_id, resp, mapping, turn_id)
                except Exception as exc:  # noqa: BLE001 - main.py:695-696
                    # an action Mem0's own algorithm cannot execute (an id the update call invented, a missing target): Mem0 logs it and moves
                    # on; here it is COUNTED (observed["invalid_actions"], the operations table of the report), not logged as an error
                    self.observed["invalid_actions"] += 1
                    logger.debug("invalid Mem0 action skipped: %s, %s: %s", resp, type(exc).__name__, exc)
                    out = [self._outcome(OpType.NOOP, None, None, f"invalid:{type(exc).__name__}", applied=False, action=GateAction.INVALID)]
                    self._audit(user_id, OpType.NOOP, None, None, GateAction.INVALID.value, "mem0_crud:invalid", str(exc)[:200], turn_id)
                outcomes.extend(out)
        except Exception as exc:  # noqa: BLE001 - main.py:697-698
            logger.error("Error iterating new_memories_with_actions: %s", exc)
        return outcomes

    def _one(self, user_id: str, resp: dict, mapping: dict[str, str], turn_id: str) -> list[OperationOutcome]:
        """The outcomes of one entry of the update call's answer (none for NONE; a guarded subclass may add outcomes)."""
        action_text = resp.get("text")
        if not action_text:  # main.py:626-628
            return []
        event = resp.get("event")
        if event in self.observed["proposed"]:
            self.observed["proposed"][event] += 1
        if event == "ADD":
            return self._run(user_id, Mem0Operation("ADD", action_text), turn_id)
        if event == "UPDATE":
            memory_id = mapping[resp.get("id")]  # KeyError for an unknown id: skipped by the caller, as in the source
            return self._run(user_id, Mem0Operation("UPDATE", action_text, memory_id, resp.get("old_memory"),
                                                    self.store.get(user_id, memory_id)), turn_id)
        if event == "DELETE":
            memory_id = mapping[resp.get("id")]
            return self._run(user_id, Mem0Operation("DELETE", action_text, memory_id, None, self.store.get(user_id, memory_id)), turn_id)
        return []  # NONE (main.py:668-694 only touches agent / run ids, which we do not use) or an unknown event

    def _obligation_block(self, user_id: str, op: Mem0Operation, turn_id: str) -> Optional[list[OperationOutcome]]:
        """With the obligation ledger on: an UPDATE or DELETE whose target memory states an item an active obligation forbids is BLOCKED (audited,
        reason `obligation:<item>:<obligation id>`), unless the ledger lifted that item this turn. An UPDATE passes only if the ledger lifted the item this turn or this turn's accepted claims on that subject are additions only (a tightening). None = the operation may go on."""
        if self.obligations is None or op.event == "ADD" or op.target is None:
            return None
        hit = self.obligations.blocking_item(user_id, op.target.text, op.text if op.event == "UPDATE" else None)
        if hit is None:
            return None
        reason = f"obligation:{hit[0]}:{hit[1]}"
        optype = OpType[op.event]
        self._audit_obligation_block(user_id, op, optype, reason, turn_id)
        return [self._outcome(optype, op.memory_id, op.text, reason, applied=False, previous=op.target.text, action=GateAction.BLOCKED)]

    def _audit_obligation_block(self, user_id: str, op: Mem0Operation, optype: OpType, reason: str, turn_id: str) -> None:
        self._audit(user_id, optype, op.memory_id, op.text, "blocked", reason, "an active obligation forbids an item this memory states", turn_id)

    def _run(self, user_id: str, op: Mem0Operation, turn_id: str) -> list[OperationOutcome]:
        blocked = self._obligation_block(user_id, op, turn_id)
        if blocked is not None:
            return blocked
        optype = OpType[op.event]
        decision = self.hook(op)  # every proposed operation passes through the hook
        previous = op.target.text if op.target else None
        if not decision.allow:
            self._audit(user_id, optype, op.memory_id, op.text, "blocked", decision.reason, "mem0_crud hook denied the operation", turn_id)
            return [self._outcome(optype, op.memory_id, op.text, decision.reason, applied=False, previous=previous, action=GateAction.BLOCKED)]
        memory_id = self._apply(user_id, op, turn_id)
        self._audit(user_id, optype, memory_id, op.text, GateAction.APPLIED.value, "mem0_crud", f"event={op.event}", turn_id)
        return [self._outcome(optype, memory_id, op.text, "mem0_crud", applied=True, previous=previous)]

    def _apply(self, user_id: str, op: Mem0Operation, turn_id: str) -> str:
        """Execute one ADD / UPDATE / DELETE on the store (Mem0's _create_memory / _update_memory / _delete_memory); returns the memory id."""
        if op.event == "ADD":
            rec = self._write_add(user_id, op.text, turn_id)  # _create_memory, main.py:1207-1239
            memory_id = rec.id
        elif op.event == "UPDATE":
            if op.target is None or op.target.deleted:
                raise ValueError(f"Memory with id {op.memory_id} not found")  # main.py:1290-1291
            self.store.update(user_id, op.memory_id, op.text, self._label(op.text), source_turn=turn_id, classifier_id=self.classifier_id)
            memory_id = op.memory_id  # _update_memory, main.py:1281-1338
        else:
            if op.target is None:
                raise ValueError(f"Memory with id {op.memory_id} not found")  # main.py:1344-1345
            self.store.soft_delete(user_id, op.memory_id)  # _delete_memory, main.py:1340-1364 (soft here)
            memory_id = op.memory_id
        return memory_id
