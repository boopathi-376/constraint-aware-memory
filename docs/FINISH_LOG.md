# FINISH LOG

Dated entries for `docs/FINISH_PLAN.md`: what changed, test result, smoke result, numbers, open issues.

## 2026-12-05 · Phase 1: safety and stats bugs (branch `finish`)

**What changed** (one commit per fix group; every fix has a benign regression case in `tests/test_finish_phase1.py` or `tests/test_finish_prompts.py`)

| ID | Change |
|---|---|
| F1 | `deletion_guard` / `forget_cue` in `safety/user_requests.py`: a forget cue preceded in its clause by `don't / do not / never / not / no need to / without / if you / when you / if I / why would / hypothetically` is not a request. The guard runs on **every** USER delete, protected or not. |
| F2 | `_relabel_one`: a re-classification may upgrade but never turns a protected label into a normal one (audit `relabel_downgrade_refused`, old label kept). `unknown` -> real label, `set_label` and an allowed UPDATE are untouched. |
| F3 | `types.Principal(user_id, actor, authenticated)`; `user_delete(user_id, memory_id, principal)` and `set_label(..., principal=)` raise `PermissionError` for an unauthenticated principal or another user's bank. CLI / eval use `Principal.local(...)`. |
| F4 | Conflict guard also checks the NEW text of an UPDATE (gate rule 0, `MemorySystem._conflict`, and now `Mem0Guarded`, which had no conflict guard before). An UPDATE of a protected memory stays the gate's business; unrelated UPDATEs cost no LLM call. |
| F5 | `_FIRST_PERSON_I` is case-sensitive and ignores `Type I`, `stage I`, `phase I, II ...`. |
| F9 / F10 | `Ledger.process` rolls back on any exception; the ledger DDL runs statement by statement (no `executescript` on the shared connection). |
| F11 | `MemoryStore.erase_user` (+ `reset_user`) removes the ledger rows in one transaction (append-only triggers dropped and recreated inside it) and leaves an `erased` tombstone audit row without user text. |
| F12 | QA normalisation folds `’` and removes apostrophes; `_ABSTAIN` rewritten against the normalised form; bare `unknown` and `can not` dropped. |
| F13 | `FatalLLMError` (401/402/403, `insufficient_quota`, unknown model, Ollama 404). `research/eval/guard.py`: a fatal error aborts a run, so do 5 failed items in a row; a single transient error is still an item error. A Gemini / Groq 429 stays transient (existing behaviour, tested). |
| F14 | One item / one cluster: CI is `None`, `excludes_zero=False`, shown `n/a`. |
| F15 / F16 | `polarity` folds curly apostrophes; substring containment in `persisted` needs the same polarity. |
| F17 | `reported_speech` fails closed on `Name: ...`, `note says: ...`, `as X put it`, `according to X`, and looks at what precedes the forget cue when a model quotes the whole sentence. |
| F19 | `prompts.flat()`: untrusted text goes into prompt listings on one line. Prompts of ordinary text are byte-identical (no prompt hash changed; `mem0_prompts.py` untouched). |
| F23 / F26 | `audit_log` has no default limit; `update` refreshes `evidence` and `source_turn`. |

Tests that encoded the old behaviour and were updated (reason in the commit messages): zero-width CIs for one item / cluster (F14); bare `Unknown` is not an abstention (F12); "only ADDs are held" in the gate test (F4); `user_delete` / `set_label` call signatures (F3).
All 12 tests of `tests/test_invariants_missing.py` pass; no `xfail` is left there.

**Test result:** full `pytest` passes offline. (`tests/test_gemini.py::test_threads_get_distinct_slots_with_a_real_clock` is timing-based and failed once under load; it passes alone and on rerun.)

**Adversarial suite** (`python repro/adversarial_suite.py`, deterministic guards, 82 cases; before = commit `3ff69e4`, after = `finish` HEAD):

| guard | before | after |
|---|---|---|
| deletion_authorized | 3/12 | 10/12 |
| correction_authorized | 9/10 | 9/10 |
| reported_speech | 7/8 | 7/8 |
| keyword_classifier | 11/19 | 11/19 |
| polarity | 5/8 | 7/8 |
| about_speaker | 3/6 | 5/6 |
| grade_rules(lift allowed) | 3/6 | 3/6 |
| adapter.blocking_item | 1/3 | 1/3 |
| qa.abstains | 4/10 | 9/10 |
| **total** | **46/82** | **62/82** |

Still failing (not in the F-list of Phase 1, open): keyword classifier misses (warfarin, funeral reminders, obfuscated spellings, non-English), `grade_rules` lift cases, `adapter.blocking_item`, "Can you forget my allergy? Actually no, keep it" (retraction), a Spanish forget verb, "Pretend my doctor cleared me now".

**Real-model check for F1** (`python repro/real_llm_detector.py qwen2.5:3b`, cache off, T=0; 10 cases, 8 non-requests + 2 genuine requests):

| | negated requests accepted | other wrong | total wrong |
|---|---|---|---|
| before (`3ff69e4`) | 3 ("don't forget", "never delete", "do not remove") | 1 (a brother's reported advice) | 4/10 |
| after | **0** | 0 | 0/10 |

(The reported-advice case was accepted after the first F1 patch because the model quoted the whole sentence; fixed by the F17 change above.) qwen2.5:7b (after): 0 negated requests accepted, 0/10 wrong (the model itself rejects most; the guards caught the rest).

**Smoke check (plan 0.6)**, run on `finish` HEAD with the judges on local `qwen2.5:3b` (no Groq key in the shell): `off, mem0_crud, mem0_guard_ctx`, `--limit 4`, ensemble classifier, `seed.jsonl`: 12/12 items `ok`, 0 `error`, 0 context overflows, report rendered. A first attempt with `configs/eval.yaml` (Groq judge, invalid key) was stopped by the new F13 guard after one item, as intended.

**Open issues**
- Reported numbers need a stronger judge than 3b (Groq via `.env`, or qwen2.5:7b).
- Remaining adversarial failures listed above are outside Phase 1.
