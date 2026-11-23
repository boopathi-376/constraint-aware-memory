"""Review generated diagnostic scenarios in the terminal: keep / drop / edit (same as `cmem review-diagnostic`).

Usage: python scripts/review_diagnostic.py [--limit 20] [--no-seed]
Reads data/diagnostic/generated.jsonl, writes data/diagnostic/final.jsonl (seeds first, then the kept scenarios) and
data/diagnostic/review_decisions.jsonl, so you can stop and resume. "edit" opens the scenario as JSON in $EDITOR.
"""
import sys

from cmem.cli import app

if __name__ == "__main__":
    app(args=["review-diagnostic", *sys.argv[1:]], prog_name="review_diagnostic.py")
