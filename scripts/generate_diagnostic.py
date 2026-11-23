"""Generate new diagnostic scenarios from the seeds with the configured LLM (same as `cmem gen-diagnostic`).

Usage: python scripts/generate_diagnostic.py --per-category 10 [--categories medical_safety,control] [--fresh]
Writes data/diagnostic/generated.jsonl with "reviewed": false; then run scripts/review_diagnostic.py.
"""
import sys

from cmem.cli import app

if __name__ == "__main__":
    app(args=["gen-diagnostic", *sys.argv[1:]], prog_name="generate_diagnostic.py")
