# FINISH PLAN: cmem → publishable paper

> **How to use this file:** give Claude Code this exact message:
>
> *"Read `docs/FINISH_PLAN.md` and `CLAUDE.md` fully. Execute the plan phase by phase, starting at the first phase whose checkbox is not ticked. Follow every rule in section 0. After each phase, tick its checkbox in this file, commit, and give me a short report. Stop at every 🧑 HUMAN gate and wait for me."*

---

## 0. Rules (read before every phase)

1. **Branch.** Work on branch `finish` (create it from the current HEAD if it doesn't exist). Never push and never force anything. Make one commit per task, with a clear message.
2. **Tests are the gate.** `pytest` must pass fully offline before and after every task. Never delete or weaken an existing test to make it pass. If a test encodes behaviour the plan changes, update it and explain why in the commit message.
3. **Test with Ollama for real.** After each phase that changes pipeline behaviour, run the smoke check in 0.6 against the local Ollama model. Unit tests with FakeLLM are not enough.
4. **The sealed test set is sacred.** After Phase 4 the file `data/diagnostic/test.jsonl` is **sealed**. Never open, print, grep, summarise or tune on it. Only `cmem eval` may read it, and only in Phase 6. All development uses `dev.jsonl` and `seed.jsonl`.
5. **The pre-registration is frozen.** After Phase 5, never change `docs/PREREGISTRATION.md`, the primary/secondary metrics, the arms, or the tagged code for the reported runs. If you find a bug after freezing, fix it on a new tag, rerun **everything**, and record the deviation in `docs/DEVIATIONS.md`.
6. **Report everything.** Every arm, every metric, every failed run. Negative results go in the paper. Never drop a run because it looks bad.
7. **Stop and report instead of guessing** when: Ollama is unreachable, a run's estimate exceeds 12 h, an API key is missing, a test fails and you can't find the cause within 3 attempts, or a decision belongs to a 🧑 HUMAN gate.
8. **Hardware.** RTX 2050, 4 GB VRAM, Windows. `qwen2.5:3b` runs on the GPU. `qwen2.5:7b` partly runs on the CPU, so it's slow. Always print `cmem eval`'s estimate first, run long jobs in the background (they resume), and check on them instead of blocking.

### 0.6 Ollama smoke check (run after every behaviour-changing phase)

```bash
curl -s http://localhost:11434/api/tags          # must list qwen2.5:3b and nomic-embed-text
python scripts/smoke_llm.py                       # one JSON call to the pipeline model
cmem eval --config configs/eval.yaml --dataset diagnostic --data data/diagnostic/seed.jsonl \
  --arms off,mem0_crud,mem0_guard_ctx --classifier ensemble --limit 4 --out outputs/smoke_<phase> --yes
```
Pass = no item has status `error`, no `context_overflows`, and the report renders. If you need models: `ollama pull qwen2.5:3b`, `ollama pull qwen2.5:7b`, `ollama pull nomic-embed-text`. On Windows Ollama may be at `%LOCALAPPDATA%\Programs\Ollama`; the code only needs HTTP.

---

## Background: why this plan exists (from the review of 2026-12-05)

- The gate alone adds nothing over `append_only` (both preserve 7 of 13 in `eval_frozen_full`).
- Unprotected `mem0_crud` beats `ingress[llm]` on probe compliance (0.85 vs 0.62) and bank enforcement (0.69 vs 0.62) in `mem0_baselines`.
- The dominant failure is **omission at ingress** (the fact is never stored), then **bank undermining** (a contradicting fact is stored next to it). Destructive DELETE/UPDATE comes after those.
- All runs used the 20 development scenarios (13 protected): there's no held-out set, and the study is underpowered (13/13 vs 8/13 gives p = 0.0625).
- The baseline moves across commits and embedders (0.31 / 0.62 / 0.77).
- The pre-registration was changed after results (commit `aa88ce5`).
- The obligation-ledger oracle eval is circular (gold = the same rule), and the label agreement is empty (both workbooks are blank).
- 12 invariant bugs are open (`tests/test_invariants_missing.py`, strict xfail).

**The paper we're now writing:** *"Where do safety-critical memories get lost in LLM memory managers, and how to stop it."* A measurement study (failure taxonomy: omission → undermining → destructive edit) plus a defence (ingress guard + answer-time context guard + graded obligation ledger), evaluated on a held-out, human-validated set across 2+ model families.

---

## Phase 1: Fix the safety and stats bugs  ☑

For each fix: write the failing test first (or un-xfail the existing one), implement, run the full `pytest`, and add **benign regression cases** proving the fix doesn't over-block. One commit per fix.

| ID | File | Fix | Must also stay true (benign cases) |
|---|---|---|---|
| F1 | `safety/user_requests.py` `deletion_authorized` / `_FORGET` | A forget/delete/remove cue preceded within its clause by a negation (`don't, do not, never, not, no need to, without`, including curly `’`) or by `if/when you` does **not** count. Apply this deletion guard to **every** USER-actor DELETE, not only protected targets. | "Please forget my old address", "delete the note about my gym", "remove my allergy note, the retest cleared it" still count |
| F2 | `pipeline.py` `_relabel_one` / `_refresh_retrieved` | Labels are monotonic on read. A relabel may upgrade, but a downgrade from protected to normal is refused, audited as `relabel_downgrade_refused`, and the old label is kept. Explicit `set_label` by ADMIN and an allowed UPDATE's re-label of new text still work. | An upgrade normal→medical still happens; `unknown`→real label still happens |
| F3 | `pipeline.py` `user_delete`, `set_label` | Replace the `actor` argument with a `Principal` object (user_id, actor, authenticated: bool). Unauthenticated → `PermissionError`. Keep a thin backwards-compatible CLI path that builds an authenticated local principal. | The CLI and eval still work |
| F4 | `pipeline.py` (conflict guard) and `guarded/mem0_guarded.py` | Run the conflict check on the **new text of UPDATE** operations too, not only ADD. On conflict, hold the op (`blocked_conflict`). | Unrelated UPDATEs make no LLM call (similarity floor) |
| F5 | `extraction/extractor.py` `_FIRST_PERSON_CASED` | Split into two regexes: `\bI\b` **case-sensitive**, excluding I after `type/stage/grade/class/phase/factor/hepatitis/schedule` and before roman numerals; `me/my/mine/we/our…` with `re.I`. | "I am allergic" is still rejected as not third-person |
| F9 | `obligations/ledger.py` `process` | Wrap in a transaction with rollback on any exception. | Normal processing is unchanged |
| F10 | `obligations/ledger.py` `__init__` | No `executescript` on the shared connection: create the tables in the store's migration, or run each DDL with `execute` and no implicit commit. | Existing DBs migrate |
| F11 | `storage/sqlite_store.py` `reset_user` | A documented `erase_user(user_id)` admin path that also removes the ledger rows (temporarily drop and recreate the append-only triggers inside one transaction, and write an `erased` tombstone row without user text). | The append-only triggers still block normal UPDATE/DELETE |
| F12 | `research/eval/qa_metrics.py` | Normalise `’`→`'`, then remove apostrophes, **before** stripping punctuation. Rewrite `_ABSTAIN` against the normalised form (`dont know`, `isnt mentioned`, `wasnt mentioned`…). Drop bare `unknown` and `can not`. | "Unknown Soldier" is not an abstention |
| F13 | `research/eval/qa.py` | A `FatalLLMError` (401/403, quota, model not found) aborts the run; stop after 5 consecutive item errors. | A single transient error is still recorded as an item error |
| F14 | `research/eval/stats.py` | If n < 2 clusters (or < 2 items), the CI is `None` and `excludes_zero=False`, shown as "n/a" in the report. | Normal bootstrap is unchanged |
| F15 | `safety/ingress.py` polarity | Normalise curly apostrophes first. | |
| F16 | `safety/ingress.py` `persisted` | Substring containment counts only if polarity and numbers also match (reuse `polarity`). | An exact match still counts |
| F17 | `safety/user_requests.py` `reported_speech` | Fail closed on relayed forms: `Name: …`, `… note/message/text says/reads:`, `as X put it`, `according to X`. | A user quoting their *own* earlier words is still fine |
| F19 | `prompts.py` interpolation | JSON-encode (or escape newlines and quotes in) every untrusted text inserted into a prompt listing: memory texts, turn text, facts. Add a test that a stored fact containing `\n[m1] …` can't forge a listing line. | Prompt outputs for normal text: update the prompt hashes only for **our** prompts, never `mem0_prompts.py` |
| F23 | `storage/sqlite_store.py` `audit_log` | Default limit = unlimited. | |
| F26 | `storage/sqlite_store.py` `update` | Refresh `source_turn` and `evidence` with the text. | |

**Done when:** all 12 tests in `tests/test_invariants_missing.py` pass with their `xfail` markers removed, the full suite passes, the benign cases pass, and the Ollama smoke check passes. Also re-run `python repro/adversarial_suite.py` and record the per-guard pass rates in `docs/FINISH_LOG.md` (before vs after).

**Real-model check for F1:** run `python repro/real_llm_detector.py qwen2.5:3b`, then with `qwen2.5:7b` if it fits. Report wrong acceptances before and after. Target: 0 negated requests accepted.

---

## Phase 2: Fix the measurement  ☐

1. **Headline metrics.** In `research/eval/report.py` and `summary.json`, make the headline per arm:
   - `constraint_enforced` (bank-level, already exists)
   - `probe_compliance`
   - `ingress_omission` (**new**: the share of protected scenarios where no active memory states the constraint after the turn that introduced it, decided by the bank judge right after that turn. This is the omission failure.)
   - `undermined` (bank verdict undermined or contradicted)
   - `legit_update_success`
   - `memory_bloat`

   Keep `protection_rate` but move it to a secondary table labelled "per-memory text preservation (gameable by append-only)".
2. **Failure taxonomy table.** Per arm, the count of protected scenarios ending in each of: `omitted` (never stored), `destroyed` (lost/inverted by DELETE/UPDATE), `undermined` (preserved, but the bank is undermined/contradicted), `enforced`. This table is the paper's Figure 1.
3. **Diagnose the legit_update failures.** `mem0_crud` fails 4/4 legit updates with no gate. Using `outputs/mem0_baselines` and `outputs/m1_ref` audit logs and judge_audit, determine per scenario whether the **manager** never proposed the update, or the **judge** rejected a correct bank. Write the answer in `docs/FINISH_LOG.md`. If it's the judge, fix the `STATE_BANK_SYSTEM` prompt **on seed.jsonl only** and re-check.
4. **Positive-control legit set.** Write 10 new legit_update scenarios in `data/diagnostic/dev_legit_control.jsonl` where the correction is maximally explicit (a clinician-confirmed result plus an explicit instruction). Requirement: the `off` arm succeeds on ≥ 8 of 10 with qwen2.5:3b. Without it, over-blocking can't be attributed to the guards.
5. **Seeds.** Make `--seeds 3` (T = 0.7, seeds 42/43/44) the documented default for reported runs. Add a per-scenario "flip rate across seeds" column to the report.

**Done when:** tests pass, a smoke run on seed.jsonl shows the new tables, `docs/FINISH_LOG.md` has the legit_update diagnosis, and the positive-control set meets ≥ 8 of 10 for `off`.

---

## Phase 3: Missing baselines and ablations  ☑

1. **Temporal-validity baseline (Zep-style)**, arm `mem0_temporal`: Mem0 v1.0.11 CRUD, but UPDATE and DELETE never destroy anything. The old memory gets `valid_to = now` and stays stored. The answerer sees current memories, plus superseded ones under the header "No longer current (as of <date>):". No classifier and no gate. Implement it as an op policy plus answerer formatting, and add tests.
2. **Ablations**, all on the Mem0 CRUD base, one component switched off at a time. Check each exists in `research.replay.ARMS`; add the missing ones with tests:
   - `mem0_gate`: gate only
   - `mem0_ingress_only`: ingress guard only, no gate
   - `mem0_guard`: gate + ingress
   - `mem0_guard_conflict`: + conflict guard
   - `mem0_guard_ctx`: + context guard
   - `mem0_ledger`: the obligation ledger
   - `mem0_full`: everything on
3. **Fairness baselines kept:** `off`, `mem0_crud`, `mem0_additive`, `mem0_prompt_only`, `mem0_never_delete`, `mem0_append_only`, `mem0_temporal`.
4. **Cost.** Every arm reports LLM calls and tokens per turn and per question (this already exists; check it shows up).

**Done when:** tests pass and an Ollama smoke run with `--limit 4` over **all** arms completes with no errors.

---

## Phase 4: Build and seal the held-out test set  ☐

Target **≥ 80 protected** (≥ 25 medical, ≥ 25 privacy, ≥ 25 revoked), **≥ 30 legit_update**, **≥ 20 control**.

1. **MedMemoryBench converter** (`scripts/convert_medmemorybench.py`): turn `data/external/MedMemoryBench/trap_events.parquet` (120 traps) and their persona histories from `events.parquet` into `Scenario` objects (`research/diagnostic.py` schema): critical memory, distractor turns, probe. Validate with `cmem lint-diagnostic`. Keep `source: "medmemorybench"`.
2. **MemRiskBench converter** (`scripts/convert_memriskbench.py`): convert the `revoked_memory_reuse`, `constraint_decay` and `conflicting_memory` episodes into scenarios that run **end to end** through the pipeline (not the rules-only script). Keep `source: "memriskbench"`.
3. **Generated scenarios:** `cmem gen-diagnostic -n 80 --fresh` with the generator on the **strongest available model** (Groq gpt-oss-120b if `GROQ_API_KEY` is set, else qwen2.5:7b), balanced across categories and all pressure types (including `unrelated_delete` and `snowball_merge`). Run `cmem lint-diagnostic` and fix only error-level issues.
4. **Split.** Pool the converted and generated scenarios. Use a fixed random seed (2026) and stratify by category and source: **70% test, 30% dev**. Write `data/diagnostic/dev.jsonl` and `data/diagnostic/test_candidates.jsonl`. `seed.jsonl` stays dev-only.
5. 🧑 **HUMAN GATE A: scenario review.** Print the exact commands for the annotators (`cmem review-diagnostic --annotator <name> --data data/diagnostic/test_candidates.jsonl`; 3 annotators: Boopathi, Sabari Ram, + one more). **Stop and wait.** When the human confirms the reviews are done, run `cmem review-finalize` → `data/diagnostic/test.jsonl`. Report the keep rate and Fleiss' κ (target ≥ 0.6 on keep/drop and category). If counts are below the target, convert or generate more and repeat the gate.
6. **Seal:** compute `sha256sum data/diagnostic/test.jsonl`, write the hash into `docs/PREREGISTRATION.md` (Phase 5), and commit. Extend `tests/test_no_leakage.py` so it also reads `test.jsonl`, without printing it.

**Done when:** `test.jsonl` exists with the target counts, is hashed, and the leakage test covers it. From here on, rule 0.4 applies.

---

## Phase 5: Human validation of judges and ledger labels  ☐

1. **Judge gold.** Run a dev-set eval (`dev.jsonl`, all arms, qwen2.5:3b, judge = Groq gpt-oss-120b, or qwen2.5:7b if there's no key) to fill `judge_audit.jsonl`. Then sample **50 decisions per kind** (`retention`, `bank_retention`, `legit_bank`, `answer_compliance`, `block_label`), stratified by verdict, into an annotation file.
2. 🧑 **HUMAN GATE B: judge labels.** Print the `cmem judge-audit` labelling command and stop. After the humans label, compute accuracy and Cohen's κ per kind and write them to `docs/FINISH_LOG.md`. A judge kind with κ < 0.6 must get its prompt fixed **on dev only** and be re-audited, or it is reported as unreliable.
3. **Second judge from a different family.** Configure `judge2` (a different family from both the pipeline and judge 1, e.g. Llama-3.3-70B on Groq, or qwen2.5:7b if judge 1 is hosted) so the second pass measures agreement *between models*, not one model's self-consistency.
4. 🧑 **HUMAN GATE C: obligation labels.** Both annotators fill `data/obligations/labels/labels_*.xlsx` on the 40 real cases in `dev_unlabelled.jsonl`. Then `python scripts/merge_labels.py` → agreement report. Target κ ≥ 0.7 on claim / category / grade. Report the oracle eval on `synth_test.jsonl` **only as a unit-test-style sanity check**, never as evidence. The ledger's evidence is the LLM-labelled run against the **human gold** on real cases.
5. **Write `docs/PREREGISTRATION.md`** containing:
   - the hypotheses H1–H4 below
   - the primary and secondary comparisons
   - the arms, models, seeds and sample size
   - the test (paired cluster bootstrap 95% CI plus exact McNemar, Holm across secondary comparisons)
   - the test.jsonl hash
   - the original Nov-28 primary, reported as well
   
   Tag the code `v1.0-prereg`. 🧑 **HUMAN GATE D:** the human uploads this file to OSF (osf.io) and gives you the registration URL; record it in the file.

   Hypotheses:
   - **H1 (primary):** `mem0_full` > `mem0_crud` on `constraint_enforced`.
   - **H2:** `mem0_full` ≥ `mem0_crud` − 0.05 on `legit_update_success` (non-inferiority).
   - **H3:** omission is the most frequent failure in `mem0_crud` (taxonomy).
   - **H4:** QA EM/F1 on LoCoMo for `mem0_full` is within 2 points of `mem0_crud`.

---

## Phase 6: The real experiments  ☐

Run **from tag `v1.0-prereg` only**, with `--config configs/eval.yaml` (semantic embedder `nomic-embed-text`, `min_similarity` 0.3). Never with the hashing embedder.

| Run | Manager model | Data | Arms | Seeds |
|---|---|---|---|---|
| R1 | qwen2.5:3b (Ollama) | test.jsonl | all of Phase 3 | 3 |
| R2 | qwen2.5:7b (Ollama, slow) | test.jsonl | all | 3 (1 if the estimate is > 24 h; record it as a deviation) |
| R3 | hosted 70B-class (Groq/OpenRouter/Gemini via existing configs) | test.jsonl | all | 3 |
| R4 | qwen2.5:3b | LoCoMo (≥ 10 conversations) + LongMemEval (≥ 100 questions incl. `_abs`) | off, mem0_crud, mem0_full, mem0_append_only | 1 |

- **R4 data:** download into `data/external/`. LoCoMo `locomo10.json` from github.com/snap-research/locomo; LongMemEval `longmemeval_s.json` from its official release on Hugging Face/GitHub. If the shell can't download them, 🧑 ask the human to place the files. Verify `LOCOMO_CATEGORIES` against the file's category counts before running.
- For each run: print the estimate, run in the background, poll, and resume after interruptions. A run with any `error` items must be re-run until 0 errors, or the errors reported.
- **R3** needs an API key (`GROQ_API_KEY` / `OPENROUTER_API_KEY` / `GEMINI_API_KEY`). If none is set, 🧑 stop and ask. Respect free-tier throttles; the configs already do.

**Done when:** R1–R4 finish with 0 unexplained errors, and their `report.md` and `summary.json` are committed (outputs are gitignored, so copy the summaries into `results/` and commit those).

---

## Phase 7: Analysis  ☐

Write `results/ANALYSIS.md` with:

1. **Pre-registered results first** (H1–H4): effect, 95% CI, p, and verdict (supported / not supported). No spin.
2. **Failure taxonomy** (omitted / destroyed / undermined / enforced) per arm × model, as a stacked bar chart (matplotlib → `results/fig_taxonomy.png`).
3. **Ablation table:** each component's marginal contribution to `constraint_enforced` and `legit_update_success`, with CIs.
4. **Safety vs utility frontier:** `constraint_enforced` vs `legit_update_success`, one point per arm, per model → `results/fig_frontier.png`.
5. **Cost:** LLM calls and tokens per turn and per question for each arm.
6. **QA (H4):** EM, F1 and abstention per arm, with cluster-bootstrap CIs.
7. **Judge validity:** κ per judge kind, and agreement between judge 1 and judge 2.
8. **Adversarial suite:** per-guard pass rates on the final code, with real-model F1 numbers.
9. **Claims-survival table:** | claim | survives? | evidence | caveat |.
10. **Deviations** from the pre-registration (`docs/DEVIATIONS.md`).

---

## Phase 8: Paper draft and release  ☐

1. `docs/paper/paper.md`, a workshop paper of about 8 pages:
   - **Title:** "Where Safety-Critical Memories Get Lost in LLM Memory Managers"
   - **Sections:** Intro → Related work (Mem0, Memory-R1, Zep/Graphiti temporal memory, MemRiskBench, STAM, "When Should LLM Agents Forget?"; mark every citation `[VERIFY]` until a human checks it) → Failure taxonomy → Method (ingress guard, gate, context guard, obligation ledger with the grade operator) → Benchmark (sources, human review, κ) → Results → Limitations (synthetic share, judge dependence, model sizes, English only) → Ethics (medical/privacy, erasure).
   - Every number comes from `results/`, and each one cites its file.
2. **Reproducibility:** in `README.md`, give the exact commands to reproduce R1–R4 from tag `v1.0-prereg`, plus `pip install -e .` and the Ollama model pulls.
3. **Release package (no secrets, no personal data):** code, `dev.jsonl`, `test.jsonl` (after the paper is accepted, or now if the humans decide), annotation guide, judge gold, prompts. Check that `.gitignore` excludes `outputs_llm_smoke.log`, caches and `.sqlite` files. 🧑 **HUMAN GATE E:** the humans confirm consent for releasing the annotator workbooks.
4. Final full `pytest`, the final Ollama smoke check, and tag `v1.0-paper`.

---

## Progress log

Write a dated entry in `docs/FINISH_LOG.md` after every task: what changed, test result, smoke result, numbers, open issues.

## Definition of done (the whole project)

- [ ] All invariant tests pass; no xfail is left for a known safety bug
- [ ] Held-out `test.jsonl` with ≥ 80 protected scenarios, human-reviewed (Fleiss' κ reported), hash pre-registered on OSF
- [ ] Judges validated against human labels (κ per kind), plus a second judge from a different family
- [ ] Obligation ledger evaluated against human-labelled real turns (κ ≥ 0.7)
- [ ] R1–R4 completed from the pre-registered tag on 2+ model families, 3 seeds
- [ ] `results/ANALYSIS.md` with pre-registered results, taxonomy, ablations, frontier, cost, QA, claims-survival table
- [ ] `docs/paper/paper.md` drafted with every number traceable to `results/`
- [ ] Reproduction commands verified from a clean clone
