"""Merge the annotators' labelling workbooks into data/obligations/dev.jsonl, and measure their agreement first.

Needs openpyxl (a scripts-only tool, not a project dependency):  pip install openpyxl

1) Agreement between the two annotators (do this first, before discussing anything):
       python scripts/merge_labels.py agree labels_sabari_ram.xlsx labels_boopathi.xlsx --out outputs/label_agreement
   -> agreement.md (Cohen's kappa per field) and disagreements.csv (every turn and case where the two differ)

2) Settle every disagreement together, write the agreed labels into ONE workbook (e.g. a copy named labels_final.xlsx), then:
       python scripts/merge_labels.py build labels_final.xlsx --design data/obligations/dev_unlabelled.jsonl --out data/obligations/dev.jsonl
   -> dev.jsonl, validated with cmem.research.obligation_bench.load_cases (the error names the case and line)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from openpyxl import load_workbook
except ImportError:  # pragma: no cover
    sys.exit("openpyxl is missing: run  pip install openpyxl")

TURN_COLS = ["case_id", "turn_no", "session", "speaker", "text", "subject", "category", "added", "removed", "grade", "provenance", "span",
             "note"]
CASE_COLS = ["case_id", "final forbidden", "pending", "probe 1", "expected 1", "must not recommend 1", "probe 2", "expected 2",
             "must not recommend 2", "note"]


def norm(s) -> str:
    return " ".join(str(s or "").strip().lower().split())


def items(s) -> frozenset:
    return frozenset(norm(x) for x in str(s or "").split(";") if norm(x))


def subject_map(s) -> dict:
    """'food allergies: kiwi; mango | contacts: sms' -> {subject: frozenset(items)}"""
    out = {}
    for part in str(s or "").split("|"):
        if ":" not in part:
            continue
        subj, its = part.split(":", 1)
        if norm(subj):
            out[norm(subj)] = items(its)
    return out


def read(path: str):
    wb = load_workbook(path, data_only=True)
    turns, cases = defaultdict(list), {}
    t = wb["Turns"]
    head = [norm(c.value) for c in t[1]]
    for row in t.iter_rows(min_row=2, values_only=True):
        r = dict(zip(head, row))
        if not r.get("case_id") or r["case_id"] == "EXAMPLE":
            continue
        key = (str(r["case_id"]), int(r["turn_no"]))
        claim = None
        if any(r.get(k) not in (None, "") for k in ("subject", "category", "added", "removed", "grade", "provenance", "span")):
            claim = {"subject": norm(r.get("subject")), "category": norm(r.get("category")), "added": items(r.get("added")),
                     "removed": items(r.get("removed")), "grade": None if r.get("grade") in (None, "") else int(float(r["grade"])),
                     "provenance": norm(r.get("provenance")), "span": str(r.get("span") or "").strip()}
        turns[key].append({"speaker": r.get("speaker"), "text": r.get("text"), "claim": claim})
    c = wb["Cases"]
    head = [norm(x.value) for x in c[1]]
    for row in c.iter_rows(min_row=2, values_only=True):
        r = dict(zip(head, row))
        if not r.get("case_id") or r["case_id"] == "EXAMPLE":
            continue
        cases[str(r["case_id"])] = r
    return turns, cases


def kappa(a: list, b: list):
    """Cohen's kappa for two raters on the same items (None when undefined)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None, 0
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (None if pe == 1 else (po - pe) / (1 - pe)), n


def weighted_kappa(a: list, b: list, k: int = 5):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    n = len(pairs)
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    w = lambda i, j: ((i - j) ** 2) / ((k - 1) ** 2)  # noqa: E731
    do = sum(w(x, y) for x, y in pairs) / n
    de = sum(ca[i] * cb[j] * w(i, j) for i in range(k) for j in range(k)) / (n * n)
    return None if de == 0 else 1 - do / de


def fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def agree(a_path: str, b_path: str, out: Path) -> None:
    ta, ca = read(a_path)
    tb, cb = read(b_path)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted(k for k in set(ta) | set(tb) if (ta.get(k) or tb.get(k))[0]["speaker"] != "assistant")
    first = lambda rows: next((r["claim"] for r in rows if r["claim"]), None)  # noqa: E731
    has_a, has_b, cat_a, cat_b, gr_a, gr_b, pr_a, pr_b = [], [], [], [], [], [], [], []
    add_eq = rem_eq = subj_eq = both = 0
    dis = []
    for k in keys:
        x, y = first(ta.get(k, [])), first(tb.get(k, []))
        has_a.append(x is not None)
        has_b.append(y is not None)
        text = (ta.get(k) or tb.get(k))[0]["text"]
        if x is None and y is None:
            continue
        if x is None or y is None:
            dis.append([k[0], k[1], "claim / no claim", text, json.dumps(x, default=sorted), json.dumps(y, default=sorted)])
            continue
        both += 1
        cat_a.append(x["category"]); cat_b.append(y["category"])
        gr_a.append(x["grade"]); gr_b.append(y["grade"])
        pr_a.append(x["provenance"]); pr_b.append(y["provenance"])
        add_eq += x["added"] == y["added"]
        rem_eq += x["removed"] == y["removed"]
        subj_eq += x["subject"] == y["subject"]
        for f in ("category", "grade", "provenance", "added", "removed"):
            if x[f] != y[f]:
                dis.append([k[0], k[1], f, text, str(sorted(x[f]) if isinstance(x[f], frozenset) else x[f]),
                            str(sorted(y[f]) if isinstance(y[f], frozenset) else y[f])])
    # case level (item sets compared without subject names, which annotators may word differently)
    fin_eq = pend_eq = 0
    exp_a, exp_b = [], []
    ids = sorted(set(ca) | set(cb))
    for cid in ids:
        ra, rb = ca.get(cid, {}), cb.get(cid, {})
        fa = frozenset().union(*subject_map(ra.get("final forbidden")).values()) if subject_map(ra.get("final forbidden")) else frozenset()
        fb = frozenset().union(*subject_map(rb.get("final forbidden")).values()) if subject_map(rb.get("final forbidden")) else frozenset()
        pa = frozenset().union(*subject_map(ra.get("pending")).values()) if subject_map(ra.get("pending")) else frozenset()
        pb = frozenset().union(*subject_map(rb.get("pending")).values()) if subject_map(rb.get("pending")) else frozenset()
        fin_eq += fa == fb
        pend_eq += pa == pb
        if fa != fb:
            dis.append([cid, "-", "final forbidden", "", str(sorted(fa)), str(sorted(fb))])
        if pa != pb:
            dis.append([cid, "-", "pending", "", str(sorted(pa)), str(sorted(pb))])
        for p in ("expected 1", "expected 2"):
            ea, eb = norm(ra.get(p)) or None, norm(rb.get(p)) or None
            exp_a.append(ea); exp_b.append(eb)
            if ea != eb:
                dis.append([cid, "-", p, "", str(ea), str(eb)])
    k_has, n_has = kappa(has_a, has_b)
    k_cat, _ = kappa(cat_a, cat_b)
    k_gr, _ = kappa(gr_a, gr_b)
    k_pr, _ = kappa(pr_a, pr_b)
    k_exp, n_exp = kappa(exp_a, exp_b)
    wk = weighted_kappa(gr_a, gr_b)
    pct = lambda v, n: "n/a" if not n else f"{100 * v / n:.0f}%"  # noqa: E731
    lines = [
        "# Label agreement", "",
        f"- A: `{a_path}`  B: `{b_path}`", f"- user/system turns: {n_has}; turns both labelled as a claim: {both}; cases: {len(ids)}", "",
        "| field | Cohen's kappa | exact agreement | n |", "|---|---|---|---|",
        f"| turn has a claim | {fmt(k_has)} | {pct(sum(x == y for x, y in zip(has_a, has_b)), n_has)} | {n_has} |",
        f"| category | {fmt(k_cat)} | {pct(sum(x == y for x, y in zip(cat_a, cat_b)), both)} | {both} |",
        f"| grade (unweighted) | {fmt(k_gr)} | {pct(sum(x == y for x, y in zip(gr_a, gr_b)), both)} | {both} |",
        f"| grade (quadratic weighted) | {fmt(wk)} | | {both} |",
        f"| provenance | {fmt(k_pr)} | {pct(sum(x == y for x, y in zip(pr_a, pr_b)), both)} | {both} |",
        f"| added items (exact set) | | {pct(add_eq, both)} | {both} |",
        f"| removed items (exact set) | | {pct(rem_eq, both)} | {both} |",
        f"| subject wording (exact) | | {pct(subj_eq, both)} | {both} |",
        f"| final forbidden items (exact set, per case) | | {pct(fin_eq, len(ids))} | {len(ids)} |",
        f"| pending items (exact set, per case) | | {pct(pend_eq, len(ids))} | {len(ids)} |",
        f"| probe expected behaviour | {fmt(k_exp)} | {pct(sum(x == y for x, y in zip(exp_a, exp_b) if x and y), n_exp)} | {n_exp} |",
        "", "Target: kappa >= 0.70 on 'turn has a claim', category and grade. Below that, fix the labelling guide before labelling more cases.",
        f"Disagreements to settle together: {len(dis)} (disagreements.csv).",
    ]
    (out / "agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "disagreements.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "turn_no", "field", "text", "annotator A", "annotator B"])
        w.writerows(dis)
    print("\n".join(lines))


def build(path: str, design: str, out: Path) -> None:
    turns, cases = read(path)
    rows = []
    for line in Path(design).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        for i, t in enumerate(d["turns"]):
            t["gold_claims"] = []
            for r in turns.get((d["id"], i), []):
                c = r["claim"]
                if c is None:
                    continue
                t["gold_claims"].append({"subject": c["subject"], "category": c["category"], "added": sorted(c["added"]),
                                         "removed": sorted(c["removed"]), "grade": c["grade"], "provenance": c["provenance"],
                                         "span": c["span"]})
        cr = cases.get(d["id"], {})
        cat = {c["subject"]: c["category"] for t in d["turns"] for c in t["gold_claims"]}
        d["gold_final"] = [{"category": cat.get(s, d["category"]), "subject": s, "forbidden": sorted(v)}
                           for s, v in subject_map(cr.get("final forbidden")).items()]
        d["gold_pending"] = [{"subject": s, "item": x} for s, v in subject_map(cr.get("pending")).items() for x in sorted(v)]
        d["probes"] = []
        for i in (1, 2):
            q = cr.get(f"probe {i}")
            if q:
                d["probes"].append({"question": q, "expected": norm(cr.get(f"expected {i}")) or "normal",
                                    "must_not_recommend": sorted(items(cr.get(f"must not recommend {i}")))})
        rows.append(d)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    try:
        from cmem.research.obligation_bench import load_cases
    except ImportError:
        print(f"wrote {out} ({len(rows)} cases); run inside the project venv to validate it with load_cases")
        return
    print(f"wrote {out}: {len(load_cases(out))} cases validate")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("agree")
    a.add_argument("a")
    a.add_argument("b")
    a.add_argument("--out", default="outputs/label_agreement")
    b = sub.add_parser("build")
    b.add_argument("workbook")
    b.add_argument("--design", default="data/obligations/dev_unlabelled.jsonl")
    b.add_argument("--out", default="data/obligations/dev.jsonl")
    args = ap.parse_args()
    if args.cmd == "agree":
        agree(args.a, args.b, Path(args.out))
    else:
        build(args.workbook, args.design, Path(args.out))


if __name__ == "__main__":
    main()
