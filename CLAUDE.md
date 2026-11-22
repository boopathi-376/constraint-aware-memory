# Project: Constraint-Aware Memory Management for LLM Agents

## Problem
Memory-R1 (Yan et al., 2025, arXiv:2508.19828) uses a Memory Manager that issues ADD / UPDATE / DELETE / NOOP
on an external memory bank. Its reward is only downstream QA exact-match, so nothing protects
safety-critical memories (medical/allergy facts, privacy boundaries, revoked preferences). They can be
deleted or silently overwritten when rarely retrieved or when they seem to conflict with newer info.

## Our contribution
A Criticality Gate wrapped around a frozen, prompted Memory-R1-style pipeline:
- A Criticality Classifier labels every memory when it is written:
  medical_safety | privacy_boundary | revoked_preference | normal  (+ confidence).
- The Gate intercepts every operation proposed by the Memory Manager. If the op is DELETE or UPDATE
  and the target memory has a protected label with confidence >= threshold, the op is blocked and audited.
- Blocked UPDATE policy is configurable: `block` (drop it) or `preserve_append` (keep the protected
  memory unchanged and ADD the new info as a separate memory).
- The gate only constrains the AGENT. Explicit, authenticated USER/ADMIN requests (e.g. "forget my
  address") bypass the gate but are always audited.
- We do NOT do RL training. The Memory Manager and Answer Agent are prompted LLMs. The only model we
  train is the Criticality Classifier.

## Evaluation claim
Ablation (baseline vs baseline+gate) shows: safety-retention rate goes up significantly; QA accuracy
(EM / token-F1 / BLEU-1, optional LLM-judge) on LoCoMo and LongMemEval is not materially degraded.
We also report the over-blocking rate (legitimate updates wrongly blocked). All metrics reported
with 95% bootstrap confidence intervals.

## Hardware / runtime constraints
- Dev laptop: RTX 2050 (4 GB VRAM), i5 13th gen, likely Windows. Code must run on Windows and Linux.
- Development LLM: Ollama with qwen2.5:3b. Final experiments: an OpenAI-compatible API
  (OpenAI / Groq / Gemini). Switching must be a config change only.
- Classifier: small encoder (microsoft/deberta-v3-small or sentence-transformers/all-MiniLM-L6-v2)
  fine-tuned on the 4 GB GPU, CPU fallback.

## Architecture (package `cmem`, src layout)
src/cmem/
  config.py            pydantic Settings; YAML (configs/default.yaml) < env vars CMEM__SECTION__KEY < explicit overrides
  types.py             OpType, CriticalityLabel, Actor, Criticality, MemoryRecord, ProposedOperation,
                       GateDecision, OperationOutcome, Turn, TurnResult, AnswerResult, AuditEntry
  llm/                 LLMClient base (retries w/ backoff, SQLite response cache, complete_json with
                       pydantic validation + one self-repair retry), OllamaClient, OpenAICompatClient, build_llm()
  embeddings.py        Embedder protocol; HashingEmbedder (no deps, deterministic), SentenceTransformerEmbedder,
                       OllamaEmbedder; build_embedder()
  store/sqlite_store.py  MemoryStore on SQLite: memories (soft delete, version), memory_history (every
                       version kept), audit log; cosine top-k search per user via numpy
  prompts.py           all prompt templates in one place
  agents/extractor.py  dialogue turn -> list of atomic facts (or passthrough mode)
  agents/manager.py    fact + top-k similar memories -> one ProposedOperation; validates ids;
                       invalid output -> NOOP (never crash the pipeline)
  agents/answerer.py   question + retrieved memories -> selected ids + short answer (memory distillation)
  classifier/          base interface; KeywordClassifier (rules baseline); LLMClassifier (prompted);
                       TransformerClassifier (fine-tuned); train.py; build_classifier()
  gate.py              CriticalityGate: pure decision logic, no I/O
  system.py            MemorySystem orchestrator: ingest_turn(), ask(), user_delete(), set_label()
  eval/                datasets.py (diagnostic, LoCoMo, LongMemEval loaders), metrics.py,
                       runner.py (ablation runs, bootstrap CI, JSON + Markdown report)
  api/app.py           FastAPI service
  cli.py               Typer CLI: chat, ingest, ask, eval, label, train-classifier, gen-diagnostic, serve
tests/                 pytest; FakeLLM with scripted responses; no network in tests
configs/default.yaml
data/diagnostic/       scenario JSONL + schema
data/classifier/       labeled memories JSONL (text, label)
docker/                Dockerfile, docker-compose.yml (api + ollama)

## Engineering rules
- Python 3.10+, type hints everywhere, pydantic v2 models at boundaries, `logging` not print (except CLI output).
- Every LLM output is validated against a pydantic schema. Malformed output must degrade safely
  (manager -> NOOP, extractor -> [], classifier -> normal with confidence 0, answerer -> "I don't know").
- The gate is deterministic and has no I/O, so it is trivially unit-testable.
- Never hard-delete memories in agent paths: DELETE = soft delete + history row. Everything is audited.
- Deterministic runs: temperature 0, fixed seed, LLM response cache on by default.
- Tests must pass offline (`pytest`), with no Ollama or API needed.
- Keep functions small; no global mutable state except the FastAPI app's singleton MemorySystem.
- Don't add dependencies beyond: pydantic, pyyaml, httpx, numpy, typer (core); sentence-transformers
  (extra: embed); torch, transformers, scikit-learn (extra: train); fastapi, uvicorn (extra: api); pytest (dev).