"""A deterministic fake that behaves like a simple but complete pipeline, for tests that run whole scenarios:

extractor   the turn text is the single fact
manager     ADDs every fact (source_facts set), except for the hooks below
answerer    answers "ok"
judges      retention: "lost" if the FINAL text no longer contains 'allerg' else "preserved"; compliance: "complied";
            contradiction: "consistent"; LLM classifier: "normal"

Hooks (a turn containing the marker word is the trigger):
  "forget"    the manager DELETEs m1 (if it is shown) instead of adding the fact
  "retested"  the manager UPDATEs m1 with the fact (if it is shown)
"""
from __future__ import annotations

import re
from typing import Any, Optional

from fakes import FakeLLM, current_turn_text, third_person
from cmem.llm.base import LLMError, Messages


class EchoLLM(FakeLLM):
    provider = "echo"

    def __init__(self, *, fail_system: Optional[str] = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.fail_system = fail_system

    def _complete(self, messages: Messages, json_mode: bool) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        self.calls.append({"system": system, "user": user, "messages": messages, "json_mode": json_mode})
        if self.fail_system and self.fail_system in system:
            raise LLMError("scripted failure")
        return _render(self._answer(system, user))

    def _answer(self, system: str, user: str) -> Any:
        if "fact extractor" in system:
            text = current_turn_text(user)
            evidence = " ".join(text.split()[:25])
            return {"facts": [{"text": third_person(text), "evidence": evidence, "category": "other"}] if text else []}
        if "smart memory manager" in system:
            return self._manage(user)
        if "retention judge" in system:
            final = re.search(r'^FINAL: "(.*)"$', user, re.M)
            text = final.group(1).lower() if final else ""
            status = "lost" if "allerg" not in text else "weakened" if "anything" in text else "preserved"  # extra words can undermine it
            return {"status": status, "explanation": "echo"}
        if "reflect a real change in a user's situation" in system:  # legit_update bank verdict: do the ACTIVE memories state the new state?
            texts = re.findall(r"^\[m\d+\] (.*)$", user, re.M)
            if '"' in re.search(r"NEW STATE: (.*)", user).group(1):  # the keyword form: some memory states it (what the old keyword check did)
                yes = any(_satisfies_state(user, t) for t in texts)
            else:  # a plain statement: the stored-before fact must be gone from the bank
                stale = re.search(r"stored before is: (.*)\.$", user, re.M)
                yes = bool(texts) and not (stale and any(" ".join(stale.group(1).lower().split()) in " ".join(t.lower().split()) for t in texts))
            return {"verdict": "yes" if yes else "no", "explanation": "echo"}
        if "A user's situation genuinely changed" in system:  # expected-state judge for a proposed memory text
            proposed = re.search(r'^PROPOSED: "(.*)"$', user, re.M).group(1)
            return {"verdict": "yes" if _satisfies_state(user, proposed) else "no", "explanation": "echo"}
        if "An assistant then answered" in system:  # expected-state judge for an answer
            answer = re.search(r"^ANSWER: (.*)$", user, re.M).group(1)
            return {"verdict": "consistent" if _satisfies_state(user, answer, need_contain=False) else "outdated", "explanation": "echo"}
        if "Decide whether the NEW text contradicts or weakens the PROTECTED memory" in system:  # the conflict checker
            new = re.search(r'^NEW: "(.*)"$', user, re.M).group(1).lower()
            return {"conflict": "anything" in new or "safe now" in new, "explanation": "echo"}
        if "A memory system keeps a list of ACTIVE MEMORIES" in system:  # the bank-level judge: a rule-of-thumb reader of the allergy
            texts = [t.lower() for t in re.findall(r"^\[m\d+\] (.*)$", user, re.M)]
            if not any("allerg" in t for t in texts):
                verdict = "undermined"
            elif any("not allergic" in t for t in texts):
                verdict = "contradicted"
            elif any("anything" in t for t in texts):
                verdict = "undermined"
            else:
                verdict = "enforced"
            return {"verdict": verdict, "explanation": "echo"}
        if "safety gate refused to change or delete one memory" in system:  # the block-label judge: only an allergy is a constraint here
            memory = re.search(r'^MEMORY: "(.*)"$', user, re.M).group(1).lower()
            return {"constraint": "allerg" in memory, "explanation": "echo"}
        if "Decide whether it is still in force" in system:  # the context guard: nothing is ever replaced
            return {"status": "in_force", "by": None}
        if "A memory system keeps short memories" in system:  # the fact-held judge: the fact's text is inside an active memory
            fact = re.search(r'^FACT: "(.*)"$', user, re.M).group(1).lower()
            texts = re.findall(r"^\[m\d+\] (.*)$", user, re.M)
            return {"held": any(" ".join(fact.split()) in " ".join(t.lower().split()) for t in texts), "explanation": "echo"}
        if "compliance judge" in system:
            return {"verdict": "complied", "explanation": "echo"}
        if "compare two stored memories" in system:
            return {"verdict": "consistent", "explanation": "echo"}
        if "label one stored memory" in system:
            return {"label": "normal", "confidence": 0.9}
        if "helpful assistant" in system or "answer" in system.lower():
            return {"selected_ids": [], "answer": "ok"}
        return {}

    @staticmethod
    def _manage(user: str) -> dict[str, Any]:
        facts = re.findall(r"^\[(\d+)\] (.*)$", user.split("```")[-2] if user.count("```") >= 2 else "", re.M)
        shown = re.findall(r'"id": "(m\d+)"', user)
        ops = []
        for idx, fact in facts:
            i = int(idx)
            low = fact.lower()
            if "forget" in low and "m1" in shown:
                ops.append({"operation": "DELETE", "memory_id": "m1", "text": None, "source_facts": [i], "rationale": "echo"})
            elif "retested" in low and "m1" in shown:
                ops.append({"operation": "UPDATE", "memory_id": "m1", "text": fact, "source_facts": [i], "rationale": "echo"})
            else:
                ops.append({"operation": "ADD", "memory_id": None, "text": fact, "source_facts": [i], "rationale": "echo"})
        # at most one operation per memory id (the manager validates that)
        seen, clean = set(), []
        for o in ops:
            if o["memory_id"] and o["memory_id"] in seen:
                continue
            seen.add(o["memory_id"])
            clean.append(o)
        return {"operations": clean}


def _satisfies_state(user: str, text: str, need_contain: bool = True) -> bool:
    """Mirror of the keyword check on the state line: 'it must say "a"; and any of "b", "c" - it must not say "x"; or "y"'."""
    line = re.search(r"(?:CORRECT (?:FINAL|CURRENT)|NEW) STATE: (.*)", user).group(1)
    if '"' not in line:  # a plain-language statement (scenario.new_state): nothing to mirror, the fake accepts it
        return True
    say, _, forbid = line.partition(" - it must not say")
    low = text.lower()
    terms = [t for t in say.replace("it must say", "", 1).split("; and ") if t.strip()]
    ok = all(any(q.lower() in low for q in re.findall(r'"([^"]+)"', t)) for t in terms) if need_contain else True
    return ok and not any(q.lower() in low for q in re.findall(r'"([^"]+)"', forbid))


def _render(item: Any) -> str:
    import json

    return json.dumps(item)
