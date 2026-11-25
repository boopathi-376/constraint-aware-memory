# cmem — Constraint-Aware Memory Management for LLM Agents

A Criticality Gate wrapped around a frozen, prompted Memory-R1-style pipeline. Safety-critical memories
(medical/allergy facts, privacy boundaries, revoked preferences) are protected from agent-initiated
DELETE/UPDATE operations; every decision is audited.

See `CLAUDE.md` for the design.

## Install

```
pip install -e ".[dev]"
pytest
```

## Configuration

`configs/default.yaml` < env vars (`CMEM__LLM__MODEL=...`) < explicit overrides.

## Using Gemini (free tier)

Gemini works through its OpenAI-compatible endpoint, so it is a config change only:

```powershell
# 1. create a free key at https://aistudio.google.com/apikey, then:
$env:GEMINI_API_KEY = "your-key"
# 2. check the connection (sends one tiny JSON request):
python scripts/smoke_llm.py --config configs/gemini.yaml
# 3. use it anywhere with --config:
cmem chat --user me --config configs/gemini.yaml --gate append
cmem replay evidence/conversations/revoked_2.txt --config configs/gemini.yaml
```

[`configs/gemini.yaml`](configs/gemini.yaml) sets the endpoint, the key's env-var name and a request throttle
(`llm.requests_per_minute`) so the free tier's per-minute limit is not hit. Things to know:

- **Limits and models change.** Read your own limits at https://aistudio.google.com/rate-limit and set
  `requests_per_minute` at or below your RPM. A `429` is retried with backoff and the server's `Retry-After` is honoured.
  Daily quotas are not handled: when one runs out the call fails with the server's message.
- **Responses are cached** (`data/llm_cache.sqlite`, shared across arms and judges), so re-running a replay does not use
  the quota again.
- **Privacy.** Everything the pipeline sends (conversation turns, memories) goes to Google. Read the Gemini API terms for
  how free-tier data is used before sending anything private.
- **`seed` is not supported** by Gemini's endpoint (it answers 400; JSON mode and the other fields work), so
  `configs/gemini.yaml` sets `send_seed: false`. Runs are still deterministic in the sense that matters here: temperature 0
  plus the response cache. Other optional fields are dropped automatically if a server rejects them.
- To judge or generate with a stronger model than the pipeline, uncomment the `judge:` / `generator:` blocks in the config.

## Judges on Groq (gpt-oss-120b, free tier)

The judges (retention, answer compliance, contradiction, expected-state, QA) can run on a stronger hosted model while the
pipeline stays local. Config only:

```powershell
# 1. create a free key at https://console.groq.com/keys, then:
$env:GROQ_API_KEY = "your-key"
# 2. check the judge connection (one tiny JSON request):
python scripts/smoke_llm.py --config configs/groq_judge.yaml --role judge
# 3. use it with any evaluation command:
$env:CMEM__LLM__MODEL = "qwen2.5:7b"
cmem eval --data data/diagnostic/seed.jsonl --config configs/groq_judge.yaml --limit 5
```

[`configs/groq_judge.yaml`](configs/groq_judge.yaml) sets only the `judge` section (`openai/gpt-oss-120b` on
`https://api.groq.com/openai/v1`), with its own throttle (`judge.requests_per_minute`), `max_tokens: 2048` (a reasoning
model spends output tokens on thinking) and patient retries. Read your limits at https://console.groq.com/settings/limits.
The free tier has daily request / token caps, so try `--limit` first; judgements are cached, so a resumed run does not repeat
them. The run's `judge_model` in `run.json` and the judge audit file name the model that decided.
**Privacy:** the judges see memory texts and answers, which then go to Groq.

*Work in progress.*
