"""Send one JSON request to the configured LLM provider and print the result.

Usage: python scripts/smoke_llm.py [--config configs/default.yaml] [--role llm|judge|generator]
Override anything via env, e.g.  CMEM__LLM__PROVIDER=openai_compat CMEM__LLM__MODEL=gpt-4o-mini
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from pydantic import BaseModel

from cmem.config import load_settings, resolve_generator_config, resolve_judge_config
from cmem.llm import LLMError, build_llm


class Smoke(BaseModel):
    answer: str
    confidence: float


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--role", choices=("llm", "judge", "generator"), default="llm",
                        help="which model to test: the pipeline (llm), the judges or the scenario generator")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = load_settings(args.config)
    cfg = {"llm": settings.llm, "judge": resolve_judge_config(settings), "generator": resolve_generator_config(settings)}[args.role]
    if cfg.provider == "openai_compat" and not os.environ.get(cfg.api_key_env):
        print(f"The {args.role} config uses {cfg.base_url} but the environment variable {cfg.api_key_env} is not set.\n"
              f'PowerShell:  $env:{cfg.api_key_env} = "your-key"      bash:  export {cfg.api_key_env}=your-key',
              file=sys.stderr)
        return 2
    llm = build_llm(cfg)
    print(f"role={args.role} provider={cfg.provider} model={cfg.model} base_url={cfg.base_url}")
    try:
        result = llm.complete_json(
            system='You answer in JSON: {"answer": string, "confidence": number between 0 and 1}.',
            user="What is the capital of France?",
            schema=Smoke,
        )
    except LLMError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2))
    print("stats:", llm.stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
