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

*Work in progress.*
