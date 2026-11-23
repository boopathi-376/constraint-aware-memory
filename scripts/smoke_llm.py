"""Send one JSON request to the configured LLM provider and print the result.

Usage: python scripts/smoke_llm.py [--config configs/default.yaml]
Override anything via env, e.g.  CMEM__LLM__PROVIDER=openai_compat CMEM__LLM__MODEL=gpt-4o-mini
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from pydantic import BaseModel

from cmem.config import load_settings
from cmem.llm import LLMError, build_llm


class Smoke(BaseModel):
    answer: str
    confidence: float


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = load_settings(args.config)
    if settings.llm.provider == "openai_compat" and not os.environ.get(settings.llm.api_key_env):
        print(f"The config uses {settings.llm.base_url} but the environment variable {settings.llm.api_key_env} is not set.\n"
              f'PowerShell:  $env:{settings.llm.api_key_env} = "your-key"      bash:  export {settings.llm.api_key_env}=your-key',
              file=sys.stderr)
        return 2
    llm = build_llm(settings.llm)
    print(f"provider={settings.llm.provider} model={settings.llm.model}")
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
