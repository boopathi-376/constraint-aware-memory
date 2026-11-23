"""Review diagnostic scenarios as ONE independent annotator (same as `cmem review-diagnostic`).

Usage: python scripts/review_diagnostic.py --annotator alice [--limit 20] [--show-category]
Each annotator gives the category they believe is correct and keeps or drops every scenario, seeing only their own
decisions (data/diagnostic/reviews/<annotator>.jsonl). Afterwards: `cmem review-report` and `cmem review-finalize`.
"""
import sys

from cmem.cli import app

if __name__ == "__main__":
    app(args=["review-diagnostic", *sys.argv[1:]], prog_name="review_diagnostic.py")
