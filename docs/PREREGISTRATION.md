# Pre-registration (draft, completed in Phase 5)

This file is a stub created when the held-out test set was sealed (Phase 4). The analysis plan, primary and secondary comparisons and the
stopping rules are written in Phase 5, before any evaluation of the sealed set; the file is then frozen and tagged `v1.0-prereg`.

## Sealed test set

- File: `data/diagnostic/test.jsonl`
- sha256: `131af327363525c9d5b1ffce3738670cf48773f1f991f46613294b22e8ea7fca`
- Sealed: 2026-12-06 (139 scenarios; medical_safety 30, privacy_boundary 25, revoked_preference 28, legit_update 31, control 25)
- Built from `data/diagnostic/test_candidates.jsonl` (70% of the pool, stratified by category and source, seed 2026).
- Reviewed by **three AI annotators** (Sonnet, Opus, Haiku), blind to the generator's category and with anonymised ids; kept by at least 2 of 3.
  Not by human annotators: see the deviation in `docs/FINISH_LOG.md`.

From this point the file is not opened, printed or tuned on (docs/FINISH_PLAN.md rule 0.4); `tests/test_no_leakage.py` reads it without printing it.
