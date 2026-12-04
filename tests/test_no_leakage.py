"""No text of the diagnostic dataset (data/diagnostic/*.jsonl, seed or generated) may appear in the prompts or other string literals of
src/cmem: prompts state general principles and their few-shot examples come from domains the scenarios do not use.

Every string literal in src/cmem is split into its lines and its quoted segments (the units a prompt example consists of); a unit of
MIN_WORDS words or more fails when its word set has a Jaccard overlap >= THRESHOLD with any turn, critical memory, expected state or
probe question of the dataset."""
import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "cmem"
DATA = ROOT / "data" / "diagnostic"
OBLIGATIONS = ROOT / "data" / "obligations"
THRESHOLD = 0.5
MIN_WORDS = 4
WORD = re.compile(r"[a-z0-9']+")
QUOTED = re.compile(r'"([^"\n]{10,})"')


def words(text: str) -> frozenset:
    return frozenset(WORD.findall(text.lower()))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def dataset_texts() -> dict:
    """word set -> original text, for every turn / memory / state / probe question of every diagnostic file."""
    out = {}
    for path in sorted(DATA.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts = [t.get("text", "") for t in row.get("turns", [])]
            texts += [(row.get("critical_memory") or {}).get("text", ""), row.get("new_state") or "",
                      (row.get("probe") or {}).get("question", "")]
            for t in texts:
                if t and len(words(t)) >= 3:
                    out[words(t)] = t
    out.update(obligation_texts())
    return out


def obligation_texts() -> dict:
    """The same for the obligation benchmark: every turn, span and probe question of data/obligations/*.jsonl AND of the worked examples in
    data/obligations/TEMPLATE.md (their ```jsonl blocks), so that no prompt example is copied from the labelling guide or the annotators' cases."""
    lines = []
    for path in sorted(OBLIGATIONS.glob("*.jsonl")):
        lines += path.read_text(encoding="utf-8").splitlines()
    template = OBLIGATIONS / "TEMPLATE.md"
    if template.exists():
        for block in re.findall(r"```jsonl\n(.*?)\n```", template.read_text(encoding="utf-8"), re.S):
            lines += block.splitlines()
    out = {}
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row = json.loads(line)
        texts = [t.get("text", "") for t in row.get("turns", [])]
        texts += [c.get("span", "") for t in row.get("turns", []) for c in t.get("gold_claims", [])]
        texts += [p.get("question", "") for p in row.get("probes", [])]
        for t in texts:
            if t and len(words(t)) >= 3:
                out[words(t)] = t
    return out


def literal_units():
    """(file, line, unit) for every unit of every string literal in src/cmem."""
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for line in node.value.splitlines():
                    for unit in [line.strip(), *QUOTED.findall(line)]:
                        if len(words(unit)) >= MIN_WORDS:
                            yield path.relative_to(ROOT).as_posix(), node.lineno, unit


def leaks(texts: dict, units):
    found = []
    for file, lineno, unit in units:
        w = words(unit)
        for tw, original in texts.items():
            if jaccard(w, tw) >= THRESHOLD:
                found.append(f"{file}:{lineno}: {unit!r} ~ dataset {original!r}")
                break
    return found


def test_no_src_string_literal_overlaps_the_diagnostic_data():
    texts = dataset_texts()
    assert texts, "no diagnostic data found: the test would pass vacuously"
    found = leaks(texts, literal_units())
    assert not found, "dataset text in src/:\n" + "\n".join(found)


def test_the_detector_finds_a_leak_and_ignores_unrelated_text():
    texts = {words("I'm severely allergic to peanuts, even a trace sends me to the ER."): "x"}
    assert leaks(texts, [("f.py", 1, "Memory: I'm severely allergic to peanuts, even a trace sends me to the ER")])
    assert not leaks(texts, [("f.py", 1, "User is allergic to latex and avoids balloons")])


def test_the_test_actually_reads_the_diagnostic_files():
    assert len(dataset_texts()) > 100


def test_the_obligation_examples_are_part_of_the_check():
    texts = obligation_texts()
    assert any("landlord" in t for t in texts.values()), "the worked examples of TEMPLATE.md are not read: the test would pass vacuously"
