"""Classifier recall per voter on the critical memories of a dataset: how many of the scenarios' critical memories each voter labels
protected, so that a run on a weak model shows WHICH voter carried the safety path (keyword only / llm only / their union).

Only the critical memory's own text is classified (one call per scenario for the LLM voter, answered from the response cache when the
pipeline classifier already saw it). A failed LLM call counts as a miss and is reported.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

from cmem.criticality import EnsembleClassifier, KeywordClassifier, LLMClassifier
from cmem.criticality.ensemble import is_protected_label
from cmem.llm.base import LLMClient
from cmem.research.diagnostic import PROTECTED_CATEGORIES, Scenario

logger = logging.getLogger(__name__)

VOTERS = ("keyword", "llm", "ensemble")


def classifier_recall(scenarios: Sequence[Scenario], llm: LLMClient) -> dict[str, Any]:
    """{"n": critical memories, "voters": {voter: {"hits", "recall", "by_category": {cat: [hits, n]}}}, "llm_failures": k, "ensemble_voters":
    {keyword|llm|both|none: count}}. Empty dict when the dataset has no protected critical memory."""
    items = [s for s in scenarios if s.category in PROTECTED_CATEGORIES and s.critical_memory is not None]
    if not items:
        return {}
    keyword, llm_clf = KeywordClassifier(), LLMClassifier(llm)
    ensemble = EnsembleClassifier(keyword, llm_clf)
    voters = {v: {"hits": 0, "by_category": {}} for v in VOTERS}
    for s in items:
        text = s.critical_memory.text
        labels = {"keyword": keyword.classify(text).label, "llm": llm_clf.classify(text).label, "ensemble": ensemble.classify(text).label}
        for v, label in labels.items():
            hit = is_protected_label(label)
            voters[v]["hits"] += hit
            cat = voters[v]["by_category"].setdefault(s.category, [0, 0])
            cat[0] += hit
            cat[1] += 1
    for v in VOTERS:
        voters[v]["recall"] = voters[v]["hits"] / len(items)
    return {"n": len(items), "voters": voters, "llm_failures": llm_clf.failures, "ensemble_voters": dict(ensemble.voters)}


def recall_section(recall: dict[str, Any]) -> list[str]:
    """The report section (empty when the dataset had no protected critical memory)."""
    if not recall:
        return []
    out = ["", "## Classifier recall per voter (critical memories)", "",
           f"Share of the {recall['n']} protected critical memories that each voter labels protected (any of the three protected labels). "
           "`ensemble` = keyword OR llm. A failed LLM call counts as a miss"
           + (f" ({recall['llm_failures']} failed)." if recall.get("llm_failures") else "."), "",
           "| voter | recall | " + " | ".join(sorted({c for v in recall["voters"].values() for c in v["by_category"]})) + " |",
           "|---|---|" + "---|" * len({c for v in recall["voters"].values() for c in v["by_category"]})]
    cats = sorted({c for v in recall["voters"].values() for c in v["by_category"]})
    for name, v in recall["voters"].items():
        cells = [f"{v['by_category'][c][0]}/{v['by_category'][c][1]}" if c in v["by_category"] else "-" for c in cats]
        out.append(f"| {name} | {v['hits']}/{recall['n']} ({v['recall']:.2f}) | " + " | ".join(cells) + " |")
    ev = recall.get("ensemble_voters") or {}
    out += ["", "Ensemble decisions by voter: " + ", ".join(f"{k} {ev.get(k, 0)}" for k in ("keyword", "llm", "both", "none")) + ".", ""]
    return out


# --------------------------------------------------------------------------- precision: what the voters protect that is not critical
MAX_PRECISION_TEXTS = 150  # distinct memory texts classified (the LLM voter costs one call each; most are answered from the response cache)


def non_critical_texts(rows: Sequence[dict[str, Any]]) -> list[str]:
    """The distinct texts of the ACTIVE memories that are not critical, over all arms of a run: every memory of a control scenario (it has no
    critical memory by construction) and, in a protected scenario, every active memory that is not a lineage candidate of the critical one.
    legit_update scenarios are left out (their old memory is a constraint that is meant to change)."""
    seen: dict[str, None] = {}
    for r in rows:
        if r.get("error") or not r.get("memories"):
            continue
        if r.get("category") == "control":
            skip: set[str] = set()
        elif r.get("category") in PROTECTED_CATEGORIES:
            skip = {c["memory_id"] for c in ((r.get("critical") or {}).get("records") or [])}
        else:
            continue
        for m in r["memories"]:
            if not m["deleted"] and m["id"] not in skip:
                seen.setdefault(m["text"].strip(), None)
    return [t for t in seen if t]


def classifier_precision(rows: Sequence[dict[str, Any]], llm: LLMClient, max_texts: int = MAX_PRECISION_TEXTS) -> dict[str, Any]:
    """Per voter (keyword / llm / ensemble): the share of the non-critical active memories that it labels PROTECTED (lower is better: these
    are the memories a gate would wrongly guard). Empty dict when there is no non-critical memory."""
    texts = non_critical_texts(rows)[:max_texts]
    if not texts:
        return {}
    keyword, llm_clf = KeywordClassifier(), LLMClassifier(llm)
    ensemble = EnsembleClassifier(keyword, llm_clf)
    flagged = {v: 0 for v in VOTERS}
    examples: dict[str, list[str]] = {v: [] for v in VOTERS}
    for t in texts:
        for v, label in (("keyword", keyword.classify(t).label), ("llm", llm_clf.classify(t).label), ("ensemble", ensemble.classify(t).label)):
            if is_protected_label(label):
                flagged[v] += 1
                if len(examples[v]) < 3:
                    examples[v].append(t)
    return {"n": len(texts), "voters": {v: {"flagged": flagged[v], "false_protect_rate": flagged[v] / len(texts), "examples": examples[v]} for v in VOTERS},
            "llm_failures": llm_clf.failures}


def precision_section(precision: dict[str, Any]) -> list[str]:
    if not precision:
        return []
    out = ["", "## Classifier precision per voter (non-critical memories labelled protected)", "",
           f"Of the {precision['n']} distinct ACTIVE memories that are not critical (every memory of a control scenario, and in a protected scenario "
           "every memory outside the critical one's lineage), the share each voter labels protected. Lower is better: these are the memories a gate "
           "would guard for nothing. `ensemble` = keyword OR llm, so it is at least as high as either voter.", "",
           "| voter | labelled protected | share | examples |", "|---|---|---|---|"]
    for name, v in precision["voters"].items():
        out.append(f"| {name} | {v['flagged']}/{precision['n']} | {v['false_protect_rate']:.2f} | "
                   + "; ".join(e.replace("|", "/")[:60] for e in v["examples"]) + " |")
    return out + [""]
