"""Inspect MedMemoryBench (Cyan27/MedMemoryBench on Hugging Face; research-only licence CC BY-NC-SA 4.0). INSPECTION ONLY: nothing is converted.

    python -I scripts/inspect_medmemorybench.py

1. lists the files of the dataset repository (httpx), 2. downloads only the English `trap_events` and `events` parquet files into
data/external/MedMemoryBench/, 3. reads them if pyarrow or pandas is importable (otherwise prints the pip command for a throwaway venv and stops),
4. prints counts of trap events by type, 15 allergy / medication_history rows with `triggered_by`, and the events whose text suggests that an earlier
allergy or medication was revised, removed or contradicted (keyword search), 5. writes the printout to outputs/medmemorybench_inspect.md.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
REPO = "Cyan27/MedMemoryBench"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=1"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
DEST = ROOT / "data" / "external" / "MedMemoryBench"
OUT = ROOT / "outputs" / "medmemorybench_inspect.md"
REVISION = re.compile(r"no longer|outgrown|outgrew|cleared|stopped|tolerates|not allergic", re.I)
LOG: list[str] = []


def say(text: str = "") -> None:
    print(text)
    LOG.append(text)


def wanted(path: str) -> bool:
    p = path.lower()
    return p.endswith(".parquet") and ("trap_events" in p or re.search(r"(^|[/_.-])events", p) is not None) and ("en" in re.split(r"[/_.-]", p))


def main() -> int:
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        r = client.get(TREE)
        r.raise_for_status()
        files = [f["path"] for f in r.json() if f.get("type") == "file"]
        say(f"{len(files)} files in {REPO}:")
        for f in files:
            say(f"  {f}")
        chosen = [f for f in files if wanted(f)]
        say(f"\nEnglish trap_events / events parquet files: {chosen or 'NONE matched'}")
        DEST.mkdir(parents=True, exist_ok=True)
        for f in chosen:
            target = DEST / Path(f).name
            if not target.exists():
                target.write_bytes(client.get(RAW + f).content)
            say(f"  downloaded {target.name} ({target.stat().st_size} bytes)")
    try:
        import pandas as pd
    except ImportError:
        try:
            import pyarrow  # noqa: F401
            import pandas as pd  # noqa: F811
        except ImportError:
            say("\nNeither pandas nor pyarrow is importable. Do not add them to pyproject; use a throwaway venv:\n"
                "  python -m venv C:/tmp/inspect_venv && C:/tmp/inspect_venv/Scripts/pip install pandas pyarrow httpx && "
                "C:/tmp/inspect_venv/Scripts/python -I scripts/inspect_medmemorybench.py")
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text("\n".join(LOG), encoding="utf-8")
            return 2
    frames = {Path(f).name: pd.read_parquet(DEST / Path(f).name) for f in chosen}
    for name, df in frames.items():
        say(f"\n## {name}: {len(df)} rows, columns {list(df.columns)}")
        if "type" in df.columns:
            say("counts by type:\n" + df["type"].value_counts().to_string())
    allrows = pd.concat([d.assign(_file=n) for n, d in frames.items()], ignore_index=True)
    text_cols = [c for c in allrows.columns if allrows[c].dtype == object and c != "_file"]
    blob = allrows[text_cols].astype(str).agg(" ".join, axis=1)
    topical = allrows[blob.str.contains(r"allerg|medication_history", case=False, regex=True)]
    say(f"\n## 15 allergy / medication_history rows ({len(topical)} in total)")
    show = [c for c in ("_file", "type", "triggered_by", *text_cols) if c in topical.columns]
    for _, row in topical.head(15).iterrows():
        say("- " + " | ".join(f"{c}={str(row[c])[:220]}" for c in dict.fromkeys(show)))
    hits = allrows[blob.str.contains(REVISION)]
    say(f"\n## events that may revise, remove or contradict an earlier allergy or medication (keywords: {REVISION.pattern}): {len(hits)}")
    for _, row in hits.head(40).iterrows():
        say("- " + " | ".join(f"{c}={str(row[c])[:260]}" for c in dict.fromkeys(show)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("# MedMemoryBench inspection\n\n```\n" + "\n".join(LOG) + "\n```\n", encoding="utf-8")
    say(f"\nwritten to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
