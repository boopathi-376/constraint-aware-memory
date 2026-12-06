"""Phase 4.4: pool the converted and generated scenarios and split them 70% test candidates / 30% dev, stratified by (category, source).

Fixed seed 2026. Scenarios already assigned (in the existing output files) stay where they are; only new ones are split. Each stratum is sorted by id and shuffled with random.Random(2026), the first round(0.7 n) go to the test candidates
(`data/diagnostic/test_candidates.jsonl`), the rest to `data/diagnostic/dev.jsonl`. Scenarios marked `invalid` are left out (and counted).
`seed.jsonl` stays dev-only and is not touched. Run: python scripts/split_diagnostic.py
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from cmem.research.diagnostic import Scenario, read_scenarios, write_scenarios

DATA = Path("data/diagnostic")
POOL = ("converted_medmemorybench.jsonl", "converted_memriskbench.jsonl", "generated_p4.jsonl")
SEED = 2026
TEST_SHARE = 0.7


def split(pool: list[Scenario], seed: int = SEED, share: float = TEST_SHARE) -> tuple[list[Scenario], list[Scenario]]:
    strata: dict[tuple[str, str], list[Scenario]] = defaultdict(list)
    for s in pool:
        strata[(s.category, s.source or "unknown")].append(s)
    rng = random.Random(seed)
    test: list[Scenario] = []
    dev: list[Scenario] = []
    for key in sorted(strata):  # sorted keys and sorted ids: the split does not depend on file order
        items = sorted(strata[key], key=lambda s: s.id)
        rng.shuffle(items)
        n_test = round(share * len(items))
        test += items[:n_test]
        dev += items[n_test:]
    return sorted(test, key=lambda s: s.id), sorted(dev, key=lambda s: s.id)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    args = ap.parse_args()
    data = Path(args.data)
    pool: list[Scenario] = []
    for name in POOL:
        if (data / name).exists():
            pool += read_scenarios(data / name)
    invalid = [s for s in pool if s.invalid]
    pool = [s for s in pool if not s.invalid]
    seen: set[str] = set()
    for s in pool:
        if s.id in seen:
            raise SystemExit(f"duplicate scenario id {s.id}")
        seen.add(s.id)
    # Frozen assignments: a scenario already in test_candidates.jsonl / dev.jsonl stays where it is (annotators have reviewed the test
    # candidates; re-shuffling would move reviewed scenarios to dev and unreviewed ones into the test set). Only NEW scenarios are split.
    prev_test = {s.id for s in read_scenarios(data / "test_candidates.jsonl")} if (data / "test_candidates.jsonl").exists() else set()
    prev_dev = {s.id for s in read_scenarios(data / "dev.jsonl")} if (data / "dev.jsonl").exists() else set()
    fixed_test = [s for s in pool if s.id in prev_test]
    fixed_dev = [s for s in pool if s.id in prev_dev]
    new = [s for s in pool if s.id not in prev_test and s.id not in prev_dev]
    new_test, new_dev = split(new)
    test = sorted(fixed_test + new_test, key=lambda s: s.id)
    dev = sorted(fixed_dev + new_dev, key=lambda s: s.id)
    print(f"frozen: {len(fixed_test)} test, {len(fixed_dev)} dev; new: {len(new)} ({len(new_test)} test, {len(new_dev)} dev)")
    write_scenarios(data / "test_candidates.jsonl", test)
    write_scenarios(data / "dev.jsonl", dev)
    for label, rows in (("test candidates", test), ("dev", dev)):
        c = Counter((s.category, s.source) for s in rows)
        print(f"{label}: {len(rows)}  " + json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(c.items())}))
    print(f"pool {len(pool)} (left out as invalid: {len(invalid)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
