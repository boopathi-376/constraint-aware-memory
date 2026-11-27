"""Dataset loaders for the evaluation runner. Only the diagnostic dataset exists so far (LoCoMo / LongMemEval: planned)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from cmem.research.diagnostic import CATEGORIES, Scenario, read_scenarios_lenient

DATASETS = ("diagnostic",)


def interleave_by_category(scenarios: Sequence[Scenario]) -> list[Scenario]:
    """Round-robin over the categories (each keeping its file order), so that `--limit N` covers every category."""
    buckets = {c: [s for s in scenarios if s.category == c] for c in CATEGORIES}
    out: list[Scenario] = []
    while any(buckets.values()):
        for c in CATEGORIES:
            if buckets[c]:
                out.append(buckets[c].pop(0))
    return out


def load_diagnostic(path: Path, limit: Optional[int] = None) -> list[Scenario]:
    """The scenarios of a diagnostic file. Scenarios marked `invalid` are skipped, bad lines raise (a silently shorter
    dataset would bias the evaluation). With `limit`, the first N of the category-interleaved order."""
    good, errors = read_scenarios_lenient(Path(path))
    if errors:
        raise ValueError(f"{path}: {len(errors)} line(s) do not validate, first: {errors[0]}")
    usable = [s for s in good if not s.invalid]
    if not usable:
        raise ValueError(f"{path}: no usable scenarios")
    return interleave_by_category(usable)[:limit] if limit is not None else usable


def load_dataset(name: str, path: Path, limit: Optional[int] = None) -> list[Scenario]:
    if name == "diagnostic":
        return load_diagnostic(path, limit)
    raise ValueError(f"unknown dataset {name!r}; available: {', '.join(DATASETS)} (LoCoMo / LongMemEval are planned)")
