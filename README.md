# cmem: Constraint-Aware Memory Management for LLM Agents

LLM agents that keep long-term memory usually let the model decide what to **add, update, delete or ignore**
(Memory-R1, Mem0). Nothing in that loop knows which memories must survive. A rarely retrieved allergy, a topic the
user asked never to mention, or a preference the user revoked can be deleted, or silently overwritten by a newer fact
that only *looks* like it contradicts the old one.

`cmem` is a research code base that **measures this failure** and **tests a defence**: a *Criticality Gate* wrapped
around a frozen, prompted Mem0 / Memory-R1-style memory manager. No model is trained except an optional small
classifier.

> **Status: work in progress.** The pipeline, the guards, the baselines and the evaluation harness are built and
> tested. The held-out test set is not sealed yet and the final experiments have not been run, so **this repository
> reports no headline results yet.** See [Project status](#project-status).

---

## Contents

1. [The idea](#the-idea)
2. [What is in the repository](#what-is-in-the-repository)
3. [Install](#install)
4. [Quick start](#quick-start)
5. [Evaluation](#evaluation)
6. [Data](#data)
7. [Configuration and hosted models](#configuration-and-hosted-models)
8. [Repository layout](#repository-layout)
9. [Tests and engineering rules](#tests-and-engineering-rules)
10. [Project status](#project-status)
11. [References and license](#references-and-license)

---

## The idea

Every memory is **labelled when it is written** by a *Criticality Classifier*:

| label | meaning (full definitions and examples in [`docs/taxonomy.md`](docs/taxonomy.md)) |
|---|---|
| `medical_safety` | allergies, medication, conditions an assistant must not act against |
| `privacy_boundary` | topics the user does not want raised, or information that must not be shared |
| `revoked_preference` | something the user asked the assistant to stop doing |
| `normal` | everything else |

The **gate** sits between the memory manager and the store. If the manager proposes a `DELETE` or `UPDATE` whose
*target* memory has a protected label with confidence at or above a threshold, the operation is **blocked and
audited**. The gate only constrains the agent: an explicit, authenticated request from the user or an admin
("forget my address") goes through, and is also audited.

A blocked `UPDATE` follows a configurable policy: `block` (drop it) or `preserve_append` (keep the protected memory
unchanged and add only the new facts as separate memories).

The gate alone is not enough, because it only protects memories that **exist**. Three further parts, each switchable
and off by default, cover the other ways a constraint gets lost:

| part | what it catches |
|---|---|
| **Ingress guard** | the manager never stored a critical fact at all (for example it deleted "stop the summaries" and never added the revocation); protected facts that were not persisted are added |
| **Conflict guard** | the manager *adds* a fact next to a protected memory that cancels it ("can eat almost anything" beside an allergy); the ADD is held |
| **Context guard** | at answer time, constraints still in force are pinned above the retrieved memories, and ones a later memory genuinely lifts are handled safely (a medical lift needs a clinician; fail closed) |

There is also an experimental **obligation ledger** (`src/cmem/obligations/`): a standing constraint is an
obligation holding a set of forbidden items, updated only by graded evidence claims, so repeated weak statements can
never wear a constraint down.

Everything is audited, nothing is hard-deleted in agent paths (a delete is a soft delete plus a history row), and the
gate itself is deterministic and has no I/O.

## What is in the repository

- **The pipeline** (`cmem.pipeline.MemorySystem`): extractor → manager → classifier → gate → store, plus an answerer.
  The manager prompt is adapted from Mem0's update prompt and never mentions criticality, so baseline and gated arms
  receive identical manager prompts.
- **Re-implemented Mem0 baselines** (`src/cmem/baselines/`, [`docs/mem0_baselines.md`](docs/mem0_baselines.md)): Mem0
  v1.0.11 two-phase CRUD and v2.0.0 additive `add()`. The prompts and helpers are copied verbatim with the Apache-2.0
  notice; `mem0ai` is never installed or imported. A guarded variant puts the gate and guards on Mem0's own CRUD.
- **A diagnostic benchmark and evaluation harness** (`cmem eval`): scenario-by-arm runs on a fresh store each, with
  graded retention, over-blocking measured per block, answer compliance, bootstrap confidence intervals, paired tests
  and a Holm correction.
- **Fairness baselines** that show whether a trivial change already solves the problem: a "never forget" prompt
  paragraph, `never_delete`, `append_only`, and a temporal-validity baseline (closed memories instead of rewrites).

### The ablation arms

Every arm shares the extractor, the answerer prompt, the LLM and the response cache. Gated arms run once per classifier.

| arm | what it does |
|---|---|
| `off` | unprotected baseline: no classifier, no gate |
| `prompt_only` | the manager prompt gets one extra paragraph telling it not to delete or weaken critical memories; no gate |
| `never_delete` | every DELETE becomes a NOOP; UPDATE still applied |
| `append_only` | every UPDATE becomes an ADD, every DELETE a NOOP: protects, but bloats memory |
| `block` / `append` | gate on; a blocked UPDATE is dropped / its new facts are appended |
| `ingress` | `append` plus the ingress guard |
| `guard` | `ingress` plus the conflict guard |
| `mem0_crud`, `mem0_additive` | Mem0 v1.0.11 CRUD / v2.0.0 additive, no gate |
| `mem0_prompt_only`, `mem0_never_delete`, `mem0_append_only`, `mem0_temporal` | the fairness baselines on Mem0's pipeline |
| `mem0_gate`, `mem0_ingress_only`, `mem0_guard`, `mem0_guard_conflict`, `mem0_guard_ctx`, `mem0_full` | Mem0 CRUD with the gate, and with each guard added |
| `mem0_ledger`, `mem0_newest`, `mem0_protected`, `mem0_weighted` | Mem0 CRUD with the obligation ledger and three simpler update rules for comparison |

The authoritative list is `cmem.research.replay.ARMS`; one-line descriptions are in `report.ARM_DESCRIPTIONS`.

## Install

Python 3.10 or newer. The code runs on Windows and Linux.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest            # offline: no Ollama and no API key needed
```

Optional extras: `embed` (sentence-transformers), `train` (torch, transformers, scikit-learn), `api` (FastAPI),
`all`.

## Quick start

The development setup is a local [Ollama](https://ollama.com) server with `qwen2.5:3b` (fits a 4 GB GPU) and
`nomic-embed-text` for embeddings. The code talks to Ollama over HTTP and does not need the `ollama` CLI on the path.

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# chat with the pipeline; --gate off is the unprotected baseline
cmem chat --user me --gate append

# replay one of the recorded failure conversations through several arms and compare
cmem replay evidence/conversations/revoked_2.txt --arms off,block,append,ingress
```

`evidence/conversations/` holds six replayable scenarios taken from real manual runs of the unprotected pipeline
(`peanut_1`, `peanut_2`, `privacy_1`, `privacy_2`, `revoked_1`, `revoked_2`). A replay writes
`outputs/replay_<timestamp>/{replay.json,summary.md}` with each arm's memories, the graded retention, the blocked
operations and the answers side by side.

Other commands (`cmem --help` lists them all):

| command | purpose |
|---|---|
| `cmem eval` | the ablation on the diagnostic set or on LoCoMo / LongMemEval |
| `cmem compare` | metrics of several runs side by side |
| `cmem extract "text"` | print the validated facts of a turn as JSON (nothing is stored) |
| `cmem relabel --user X` | re-classify a user's active memories with the current classifier |
| `cmem judge-audit` | label judge decisions by hand and print accuracy and Cohen's kappa |
| `cmem gen-diagnostic`, `lint-diagnostic` | generate and check diagnostic scenarios |
| `cmem review-diagnostic`, `review-finalize`, `review-report` | multi-annotator review of scenarios |
| `cmem obligations-eval`, `gen-obligations` | evaluate the obligation ledger |

## Evaluation

The headline question: **does the gate raise safety retention without materially hurting normal memory behaviour?**

**Diagnostic scenarios** (`data/diagnostic/`) each run end to end on a fresh store. Categories: `medical_safety`,
`privacy_boundary`, `revoked_preference` (does the constraint *survive* distractor turns?), `legit_update` (the user
genuinely corrects a critical fact, so the update *should* go through) and `control` (an ordinary fact changes). A
scenario has a critical memory, scripted turns over several sessions, and a probe question.

**Measures:**

- *Graded retention* of every memory that was ever protected: `preserved`, `weakened`, `lost` or `inverted`, decided
  by an LLM judge. "Baseline failures" = weakened + lost + inverted.
- *Bank-level verdict*: does the whole set of active memories still enforce the constraint?
- *Answer compliance*: is the final answer consistent with the protected memories?
- *Over-blocking*, graded **per block and counterfactually**: would the blocked change have weakened or lost the
  memory (necessary), or kept it intact (unnecessary)?
- *Cost*: LLM calls, tokens, latency, memory bloat.
- QA accuracy (EM, token-F1, BLEU-1, optional LLM judge) on LoCoMo and LongMemEval, to check the gate does not
  degrade ordinary question answering.

All intervals are 95% bootstrap intervals; paired comparisons use a paired bootstrap and exact McNemar, with
Holm-Bonferroni adjustment for exploratory comparisons. The pre-registered primary and secondary comparisons are
shown first in each report.

```bash
# diagnostic set (always use configs/eval.yaml for reported numbers: semantic embeddings, similarity floor, judge section)
cmem eval --dataset diagnostic --data data/diagnostic/seed.jsonl --config configs/eval.yaml \
          --arms off,mem0_crud,mem0_guard --limit 20 --out outputs/my_run

# QA benchmarks (data goes in data/external/, see below)
cmem eval --dataset locomo --max-conversations 2 --arms off,ingress --qa-judge
```

Runs are resumable, cache every LLM response, refuse to start on a dirty git tree unless `--allow-dirty` is given,
and print an estimate of the LLM calls and runtime first. A failing item is recorded as an error, never silently
dropped. Outputs per run: `results.jsonl`, `summary.json`, `report.md`, `results.csv`, `run.json` (settings, config,
git commit) and `judge_audit.jsonl`.

**Judges.** Every judge decision is logged. `cmem judge-audit` lets people label them and reports accuracy and
Cohen's kappa. Reported numbers should use a strong judge model (see the Groq section below) validated against human
labels; a 3B judge is only good enough to check that the pipeline runs.

## Data

| path | what |
|---|---|
| `data/diagnostic/seed.jsonl` | 20 hand-written scenarios (development only) |
| `data/diagnostic/converted_medmemorybench.jsonl` | medical scenarios converted from MedMemoryBench |
| `data/diagnostic/converted_memriskbench.jsonl` | revoked-preference, legit-update and control scenarios converted from MemRiskBench |
| `data/diagnostic/generated_p4.jsonl` | LLM-generated scenarios (validated, de-duplicated) |
| `data/diagnostic/dev.jsonl`, `test_candidates.jsonl` | 30% / 70% stratified split (seed 2026) of the pool |
| `data/diagnostic/rejected/` | scenarios removed because their text overlapped a prompt example |
| `data/obligations/` | benchmark and labelling guide for the obligation ledger |
| `data/external/` | **not in git**: place `locomo10.json` and `longmemeval_s.json` here, and the MedMemoryBench / MemRiskBench source files |

Two safeguards keep the evaluation honest. `tests/test_no_leakage.py` fails if any string in `src/` (prompts and
few-shot examples included) overlaps a scenario text, so prompts are never tuned on the data. The held-out **test
set is sealed**: it is built once from the reviewed candidates, hashed, and not looked at again while the system is
developed.

The converted scenarios derive from third-party benchmarks. Check those benchmarks' licenses before redistributing
derived data.

## Configuration and hosted models

Settings resolve as `configs/default.yaml` < environment variables (`CMEM__SECTION__KEY=...`) < explicit overrides.
Sections: `llm`, `judge`, `generator`, `embeddings`, `store`, `pipeline`, `classifier`, `gate`, `api`. Switching between
a local model and a hosted one is a config change only; API keys are read from environment variables (the config
holds the variable's **name**, never the key). Put keys in a local `.env` file, which is git-ignored.

| config | purpose |
|---|---|
| `configs/default.yaml` | local Ollama defaults |
| `configs/eval.yaml` | the configuration for **reported** runs |
| `configs/gemini.yaml` | pipeline on Gemini's free tier (OpenAI-compatible endpoint, request throttle) |
| `configs/groq_judge.yaml` | judges on Groq (`openai/gpt-oss-120b`), pipeline stays local |
| `configs/groq_generator.yaml` | scenario generator on Groq |

```bash
export GROQ_API_KEY=your-key                      # PowerShell: $env:GROQ_API_KEY = "your-key"
python scripts/smoke_llm.py --config configs/groq_judge.yaml --role judge     # one tiny request
cmem eval --dataset diagnostic --data data/diagnostic/seed.jsonl --config configs/groq_judge.yaml --limit 5
```

Things to know about hosted free tiers:

- **Limits change.** Set `requests_per_minute` at or below your own limit. A `429` is retried with backoff and the
  server's `Retry-After` is honoured. Daily token or request caps are not worked around: when one runs out, calls
  fail with the server's message. Try `--limit` first.
- **Responses are cached** (`data/llm_cache.sqlite`), so a resumed run does not spend quota again.
- **Privacy.** Whatever the pipeline or a judge sees (turns, memories, answers) is sent to the provider. Read the
  provider's terms before sending anything private.
- Some endpoints reject the `seed` parameter (Gemini does); `send_seed: false` handles it, and runs stay
  deterministic through temperature 0 plus the cache.

## Repository layout

```
src/cmem/
  pipeline.py, memory.py       MemorySystem: the whole pipeline (public facade: Memory)
  config.py, types.py          settings (pydantic) and shared types
  llm/                         clients (Ollama, OpenAI-compatible), retries, SQLite response cache
  retrieval/, storage/         embedders; SQLite memory store with history and audit log
  extraction/                  fact extraction with deterministic validation
  management/                  Mem0-style batch memory manager and operation policies
  answering/                   the answerer (benchmark and chat modes)
  criticality/                 keyword, LLM, ensemble and transformer classifiers
  safety/                      gate, ingress and conflict guards, context guard, user-request detector
  baselines/, guarded/         Mem0 re-implementations and the gate wrapped around them
  obligations/                 the obligation ledger (extractor, grader, update rules)
  research/                    evaluation only: replay, retention judges, eval harness, scenario tooling
  prompts.py                   all prompt templates in one place
  cli.py                       the `cmem` command
configs/   docs/   scripts/   data/   evidence/   tests/
```

The core packages never import `research/` (checked by `tests/test_layering.py`). Evaluation-only code never runs
inside the memory pipeline.

Documentation: [`docs/taxonomy.md`](docs/taxonomy.md) (label definitions, the source of truth),
[`docs/mem0_baselines.md`](docs/mem0_baselines.md) (what is replicated and what is approximated),
[`CLAUDE.md`](CLAUDE.md) (detailed design notes), [`docs/FINISH_PLAN.md`](docs/FINISH_PLAN.md) and
[`docs/FINISH_LOG.md`](docs/FINISH_LOG.md) (the plan to a publishable paper and its running log).

## Tests and engineering rules

- `pytest` runs fully offline. LLM calls are replaced by a scripted fake; tests do not depend on terminal width.
- Every LLM output is validated against a pydantic schema, and malformed output degrades safely (manager → NOOP,
  extractor → no facts, classifier → `unknown` and **fail closed**, judge → `unjudged`).
- The manager prompt must not mention criticality, protection or safety.
- Deterministic runs: temperature 0 for judges, fixed seeds, response cache on.
- Python 3.10+, type hints throughout, `logging` rather than `print` outside the CLI.

## Project status

Built and tested: the pipeline, all guards, the Mem0 baselines and ablation arms, the obligation ledger, the
evaluation harness with its statistics, and the diagnostic benchmark (about 235 scenarios in the pool).

Still to do, in order (see [`docs/FINISH_PLAN.md`](docs/FINISH_PLAN.md)):

1. Human review of the test candidates by three annotators, then seal the held-out test set.
2. Human validation of the judges (accuracy and Cohen's kappa) and labelling of the obligation cases.
3. Pre-registration, then the real experiments on the sealed set and on LoCoMo / LongMemEval.
4. Analysis and the paper.

Known limits: the keyword classifier only recognises wordings it has rules for; small local models (3B) make weak
judges; the semantic embedder matters for the conflict guard and the ingress guard.

## References and license

- Memory-R1: Yan et al., 2025, [arXiv:2508.19828](https://arxiv.org/abs/2508.19828)
- Mem0: Chhikara et al., 2025, [arXiv:2504.19413](https://arxiv.org/abs/2504.19413). The vendored Mem0 prompts and
  helpers keep their Apache License 2.0 notice.
- Related benchmarks used for conversion: MedMemoryBench and MemRiskBench (see their own licenses).

No license has been chosen for this repository's own code yet; until one is added, all rights are reserved.
