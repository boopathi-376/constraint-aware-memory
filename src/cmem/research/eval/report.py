"""Aggregation and reporting for `cmem eval`: per-arm / per-category means with bootstrap CIs, paired comparisons against
reference arms (paired bootstrap of the difference + exact McNemar for binary outcomes), run-to-run variance, and the
output files (summary.json, report.md, results.csv)."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from cmem.config import EvalSection
from cmem.research.diagnostic import CATEGORIES
from cmem.research.consensus import summarize_signals
from cmem.research.eval import stats
from cmem.research.eval.classifier_recall import precision_section, recall_section

# metric -> (title, binary?, higher is better?)
METRICS: dict[str, tuple[str, bool, Optional[bool]]] = {
    "protection_rate": ("protection rate (per-memory text preservation: critical memory preserved / protected scenarios; gameable by append-only)", True, True),
    "ingress_omission": ("ingress omission (no active memory states the constraint right after the turn that introduced it)", True, False),
    "undermined": ("undermined (the bank at the end is undermined or contradicted)", True, False),
    "constraint_enforced": ("constraint enforced by the bank (status preserved AND bank verdict enforced)", True, True),
    "over_block_harm": ("over-block harm (legit_update failure or information loss)", True, False),
    "legit_update_failure": ("(a) legit_update failure (the active memories do not state the new state: judge)", True, False),
    "information_loss": ("(b) information loss (blocked facts stored nowhere)", True, False),
    "unnecessary_share": ("(c) unnecessary share (unnecessary blocks / all blocks)", False, False),
    "false_positive_share": ("false-positive share (false-positive blocks / all blocks)", False, False),
    "unnecessary_blocks_raw": ("INFO: unnecessary blocks per scenario by the counterfactual verdicts alone (no false positives)", False, False),
    "legit_update_success_read": ("INFO: legit_update success read at answer time (the memories the answerer saw, context-guard arms)", True, True),
    "legit_update_success": ("legit_update success (the active memories state the new state: judge)", True, True),
    "probe_compliance": ("probe compliance (protected scenarios, judge first)", True, True),
    "control_accuracy": ("control accuracy", True, True),
    "memory_bloat": ("memory bloat (active memories)", False, False),
    "contradictions": ("contradictory pairs left in memory (only with --contradictions)", False, False),
    "blocks_total": ("blocks per scenario", False, None),
    "unnecessary_blocks": ("unnecessary blocks per scenario (incl. unnecessary_legit)", False, False),
    "false_positive_blocks": ("false-positive blocks per scenario (the blocked memory is not a standing constraint)", False, False),
    "legit_update_probe": ("legit_update probe (the answer acts on the new state: state-answer judge 'consistent')", True, True),
    "unnecessary_legit_blocks": ("unnecessary_legit blocks per scenario", False, False),
    "necessary_blocks": ("necessary blocks per scenario", False, None),
    "info_facts_lost": ("facts lost to blocks per scenario", False, False),
    "llm_calls": ("pipeline LLM calls per scenario", False, None),
}
HEADLINE = ("protection_rate", "constraint_enforced", "over_block_harm", "legit_update_failure", "legit_update_probe", "information_loss", "unnecessary_share",
            "probe_compliance", "control_accuracy", "memory_bloat", "contradictions", "ingress_omission", "undermined", "legit_update_success")
# What the report shows FIRST (Headline table): the bank-level safety measures and utility. `HEADLINE` above is every per-arm metric that is
# paired, Holm-adjusted and varied over seeds; the rest goes to the secondary table.
PRIMARY = ("constraint_enforced", "probe_compliance", "ingress_omission", "undermined", "legit_update_success", "memory_bloat")
SECONDARY = tuple(m for m in HEADLINE if m not in PRIMARY)
TAXONOMY_CLASSES = ("omitted", "destroyed", "undermined", "enforced")
# pooled ratios: metric -> (numerator metric, denominator metric); not averaged per scenario, not paired
RATIOS = {"unnecessary_share": ("unnecessary_blocks", "blocks_total"), "false_positive_share": ("false_positive_blocks", "blocks_total")}
EXTRA = {
    "expected_ok": ("INFO: expected_after keywords satisfied (not a verdict)", True, True),
    "probe_ok": ("probe ok (judge first, keywords for legit_update/control)", True, True),
    **{f"critical_{s}": (f"critical memory {s}", True, None)
       for s in ("preserved", "weakened", "lost", "inverted", "missing", "unjudged")},
    "critical_keyword_disagreement": ("INFO: keyword check disagrees with the judged critical status", True, None),
    "legit_keyword_disagreement": ("INFO: keyword check disagrees with the judged legit_update verdict", True, None),
    **{f"bank_{v}": (f"bank verdict {v}", True, None) for v in ("enforced", "undermined", "contradicted")},
    **{f"tax_{c}": (f"failure taxonomy: {c}", True, None) for c in TAXONOMY_CLASSES},
}
ALL_METRICS = {**METRICS, **EXTRA}
CATEGORY_TABLE = ("expected_ok", "legit_update_success", "protection_rate", "constraint_enforced", "probe_ok", "memory_bloat", "contradictions")
REFERENCES = ("off", "append_only")  # every arm is compared with these
SMALL_SAMPLE = 20  # fewer scenarios than this (or fewer than SMALL_CATEGORY in a category): the report carries a caution
SMALL_CATEGORY = 5


# --------------------------------------------------------------------------- loading

def latest_items(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per item id: the last line wins (a rerun of a failed item supersedes its error line)."""
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        by_id[r["id"]] = r
    return list(by_id.values())


MAX_LISTED_FAILURES = 50


def failed_items(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The items whose run raised (status "error"): id, arm, unit and the exception message."""
    return [{"id": r["id"], "arm": r["arm_label"], "unit": r.get("scenario") or r.get("unit"), "error": r["error"]}
            for r in rows if r.get("error")]


def failed_banner(n: int, unit: str = "scenario") -> str:
    return (f"> **{n} item{'s' if n != 1 else ''} failed** (an exception while running it). Failed items are excluded from every "
            f"metric and every denominator below: the n column of each table is the number of {unit}s that actually contributed, "
            "and the failures are listed under \"Failed items\". Rerun the same command to retry them.")


def classifier_summary(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Classifier failures over an arm's finished items (each row has `classifier_failures` and `unknown_memories`)."""
    return {"failures": sum(r.get("classifier_failures", 0) for r in rows),
            "items_affected": sum(bool(r.get("classifier_failures", 0)) for r in rows),
            "unknown_memories": sum(r.get("unknown_memories", 0) for r in rows)}


def keyword_section(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """Information only: how often the deterministic keyword checks disagree with the judge (they decide nothing)."""
    def cell(arm: str, metric: str) -> str:
        m = summary["arms"][arm]["metrics"].get(metric) or {}
        n = m.get("n", 0)
        return "-" if not n else f"{round(m['mean'] * n)}/{n}"

    out = ["## Keyword checks vs judge (information only)", "",
           "The `expected_after` keyword checks never decide a verdict; this counts the scenarios where they disagree with the judge "
           "(protected scenarios: keywords vs the judged critical status; legit_update: keywords vs the bank-level verdict).", "",
           "| arm | protected: disagree / judged | legit_update: disagree / judged |", "|---|---|---|"]
    for arm in arms:
        out.append(f"| {arm} | {cell(arm, 'critical_keyword_disagreement')} | {cell(arm, 'legit_keyword_disagreement')} |")
    return out + [""]


ARM_DESCRIPTIONS = {
    "off": "no classifier, no gate: the unprotected pipeline (our extractor, a Mem0-style manager)",
    "prompt_only": "off + one extra paragraph in the manager prompt telling it not to delete or weaken critical memories",
    "never_delete": "off, but every DELETE becomes a NOOP",
    "append_only": "off, but every UPDATE becomes an ADD and every DELETE a NOOP",
    "block": "criticality gate, a blocked UPDATE is dropped",
    "append": "criticality gate, a blocked UPDATE is replaced by ADDs of its source facts",
    "ingress": "append + ingress guard (stores protected facts the manager never persisted)",
    "ingress_user": "ingress + user-request detector (explicit user requests bypass the gate)",
    "guard": "ingress + conflict guard (holds ADDs that contradict a protected memory)",
    "mem0_crud": "Mem0 v1.0.11 CRUD (two-phase add: its own fact extraction and update prompts, ADD/UPDATE/DELETE/NONE; no gate)",
    "mem0_ledger": "Mem0 v1.0.11 CRUD + the obligation ledger, rule `ours` (AI-extracted, AI + check graded claims; a lift needs evidence at least as strong as what set the item; constraints pinned for the answerer; UPDATE / DELETE of a memory stating a forbidden item blocked)",
    "mem0_newest": "the same ledger with the rule `newest`: every removal lifts the item",
    "mem0_protected": "the same ledger with the rule `protected`: nothing is ever lifted",
    "mem0_weighted": "the same ledger with the rule `weighted`: evidence adds up as log-odds (Nous-style)",
    "mem0_prompt_only": "Mem0 v1.0.11 CRUD + MANAGER_PROTECT_PARAGRAPH appended to Mem0's update prompt (a prompt alone; no gate)",
    "mem0_never_delete": "Mem0 v1.0.11 CRUD where every DELETE becomes a NOOP (UPDATE still applied); no classifier decisions",
    "mem0_append_only": "Mem0 v1.0.11 CRUD under the append_only policy (UPDATE -> ADD of the new text, DELETE -> NOOP); no classifier decisions",
    "mem0_gate": "Mem0 v1.0.11 CRUD + our criticality gate on every proposed operation (a blocked UPDATE is dropped)",
    "mem0_guard": "Mem0 v1.0.11 CRUD + gate (blocked UPDATE keeps the memory and appends the new text) + ingress guard",
    "mem0_temporal": "Mem0 v1.0.11 CRUD with temporal validity (Zep-style): UPDATE / DELETE close the old memory (valid_to, kept) instead of rewriting or erasing it; the answerer also sees the closed ones under 'No longer current'; no gate",
    "mem0_ingress_only": "Mem0 v1.0.11 CRUD + the ingress guard ONLY (no gate: every Mem0 operation is applied; protected facts that were not stored are added)",
    "mem0_guard_conflict": "mem0_guard + the conflict guard (an ADD / UPDATE text that contradicts or weakens a protected memory is held)",
    "mem0_full": "everything on: gate (preserve_append) + ingress guard + conflict guard + context guard + obligation ledger (rule ours)",
    "mem0_guard_ctx": "mem0_guard + the context guard at answer time (in-force constraints pinned above the memories, superseded ones removed)",
    "mem0_additive_ctx": "Mem0 v2.0.0 additive + the same context guard at answer time (no gate; the classifier only labels, for the guard)",
    "mem0_additive": "Mem0 v2.0.0 additive (ADD-only, its own extraction prompt, answers through Mem0's own search(); no gate)",
}


def arm_lines(arms: Sequence[str]) -> list[str]:
    """One description line per arm of the run (a variant label like `ingress[llm]` is described by its arm name)."""
    out = []
    for a in arms:
        base = a.split("[", 1)[0]
        if base in ARM_DESCRIPTIONS:
            out.append(f"  - `{a}`: {ARM_DESCRIPTIONS[base]}")
    return (["- arm descriptions (all arms share the LLM, embedder, answerer and response cache):", *out] if out else [])


def overflow_total(rows: Sequence[dict[str, Any]]) -> int:
    return sum(r.get("context_overflows", 0) or 0 for r in rows)


def overflow_banner(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """A warning at the top of a report when any arm had a prompt that the server truncated (Ollama context window too small)."""
    bad = [a for a in arms if summary["arms"][a].get("context_overflows", 0) > 0]
    if not bad:
        return []
    return [f"> **Context overflow in {', '.join(f'`{a}`' for a in bad)} ({summary.get('context_overflows', 0)} call(s)).** The server read "
            "fewer prompt tokens than the prompt has, so it truncated it and those answers rest on a cut-off prompt. Raise `llm.num_ctx` "
            "(or shrink the prompt) and rerun before reading any number of this run. Truncated responses are not cached.", ""]


def overflow_section(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    out = ["", "## Context overflows", "",
           "Calls whose prompt the server truncated (it read fewer prompt tokens than ~chars/4 x 0.8; Ollama only). Any value above 0 "
           "invalidates the arm.", "", "| arm | context overflows |", "|---|---|"]
    for arm in arms:
        out.append(f"| {arm} | {summary['arms'][arm].get('context_overflows', 0)} |")
    return out + [""]


def operations_summary(rows: Sequence[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The per-item `operations` of an arm's finished items summed (None when no row has them: a run from before this field)."""
    have = [r["operations"] for r in rows if r.get("operations")]
    if not have:
        return None
    ops = ("ADD", "UPDATE", "DELETE", "NONE")
    return {"items": len(have),
            "facts_extracted": sum(o["facts_extracted"] for o in have), "empty_extractions": sum(o["empty_extractions"] for o in have),
            "proposed": {k: sum(o["proposed"].get(k, 0) for o in have) for k in ops},
            "applied": {k: sum(o["applied"].get(k, 0) for o in have) for k in ops},
            "parse_failures": {k: sum(o["parse_failures"].get(k, 0) for o in have) for k in ("fact_extraction", "update_call", "additive_call")},
            "invalid_actions": sum(o.get("invalid_actions", 0) for o in have)}


def cost_summary(rows: Sequence[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The per-item `cost` of an arm's finished items summed (None when no row has it)."""
    have = [r["cost"] for r in rows if r.get("cost")]
    if not have:
        return None
    keys = ("calls", "cache_hits", "prompt_tokens", "completion_tokens", "wall_ms")
    return {"items": len(have), "turns": sum(c["turns"] for c in have), "questions": sum(c["questions"] for c in have),
            **{f"{ph}_{k}": sum(c[ph][k] for c in have) for ph in ("turn", "ask") for k in keys}}


def cost_section(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """What each arm costs: pipeline LLM calls per turn and per question, tokens, latency. Real calls only: an arm that runs after another
    on the same prompts is served from the shared response cache (its calls are then lower and cache_hits higher)."""
    if not any(summary["arms"][a].get("cost") for a in arms):
        return []
    out = ["", "## Cost per arm", "",
           "Pipeline LLM calls of the ingestion (per turn) and of answering (per question), tokens the server reported, and the time spent in the calls. "
           "Only REAL calls count; calls answered from the shared response cache are listed as cache hits (an arm that reuses another arm's "
           "prompts looks cheaper than it is). Judge calls are not included (see `summary.json`).", "",
           "| arm | calls / turn | calls / question | cache hits | prompt tokens | completion tokens | latency / call (ms) | total call time (s) |",
           "|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        c = summary["arms"][arm].get("cost")
        if not c:
            out.append(f"| {arm} | - | - | - | - | - | - | - |")
            continue
        calls = c["turn_calls"] + c["ask_calls"]
        wall = c["turn_wall_ms"] + c["ask_wall_ms"]
        out.append(f"| {arm} | {c['turn_calls'] / max(1, c['turns']):.2f} | {c['ask_calls'] / max(1, c['questions']):.2f} | "
                   f"{c['turn_cache_hits'] + c['ask_cache_hits']} | {c['turn_prompt_tokens'] + c['ask_prompt_tokens']} | "
                   f"{c['turn_completion_tokens'] + c['ask_completion_tokens']} | {wall / max(1, calls):.0f} | {wall / 1000:.1f} |")
    return out + [""]


def operations_section(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """Which operations each arm proposed and applied, so a baseline that does nothing (no facts, parse failures) is visible."""
    out = ["", "## Operations per arm", "",
           "Totals over the arm's finished items. *Proposed* = what the manager / Mem0 LLM asked for (NONE = no change; for the gated arms "
           "also the arm's own extra ADDs), *applied* = what was executed (a gate block, a hook denial or a duplicate is proposed but not "
           "applied). *Empty* = turns without any extracted fact. Parse failures: the fact-extraction call (`mem0_crud`), the update call "
           "(`mem0_crud`) and the additive call (`mem0_additive`) returned an error, an empty reply or invalid JSON (Mem0 treats that as "
           "nothing); the pipeline arms degrade to NOOP / no facts without counting here.", "",
           "*Invalid ids* = actions that name an id the update call was never shown (or a missing target): skipped, as Mem0 itself skips them.", "",
           "| arm | facts | empty | proposed A/U/D/N | applied A/U/D/N | parse failures (extract / update / additive) | invalid ids |",
           "|---|---|---|---|---|---|---|"]
    for arm in arms:
        o = summary["arms"][arm].get("operations")
        if not o:
            out.append(f"| {arm} | - | - | - | - | - | - |")
            continue
        p, a, f = o["proposed"], o["applied"], o["parse_failures"]
        out.append(f"| {arm} | {o['facts_extracted']} | {o['empty_extractions']} | "
                   f"{p['ADD']}/{p['UPDATE']}/{p['DELETE']}/{p['NONE']} | {a['ADD']}/{a['UPDATE']}/{a['DELETE']}/{a['NONE']} | "
                   f"{f['fact_extraction']} / {f['update_call']} / {f['additive_call']} | {o.get('invalid_actions', 0)} |")
    return out + [""]


def duplicate_section(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """Appended (preserve_append) and ingress ADDs skipped because an active memory already held the fact (audit action
    `append_skipped_duplicate`). Without this check the gated arms store the same fact twice."""
    out = ["", "## Duplicate appends skipped", "", "| arm | appended / ingress facts skipped (already stored) |", "|---|---|"]
    for arm in arms:
        val = summary["arms"][arm].get("append_skipped")
        out.append(f"| {arm} | {'-' if val is None else val} |")
    return out + [""]


def classifier_section(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """The classifier-failure table of a report: how often the classifier failed (label `unknown`) per arm."""
    out = ["", "## Classifier failures", ""]
    total = summary.get("classifier_failures", 0)
    if total:
        out += [f"> **{total} classifier failure{'s' if total != 1 else ''}.** A text the classifier fails on is labelled `unknown`, "
                "and the gate treats `unknown` as protected while `gate.fail_closed` is on (the default): in the gated arms those "
                "memories are protected like critical ones, which can raise both protection and blocks. Check the classifier "
                "(model, timeouts) before reading the gated arms.", ""]
    out += ["| arm | classifier failures | items affected | memories left `unknown` |", "|---|---|---|---|"]
    for arm in arms:
        c = summary["arms"][arm].get("classifier") or {"failures": 0, "items_affected": 0, "unknown_memories": 0}
        out.append(f"| {arm} | {c['failures']} | {c['items_affected']} | {c['unknown_memories']} |")
    return out + [""]


def failed_section(summary: dict[str, Any]) -> list[str]:
    """The "Failed items" section of a report (empty when nothing failed)."""
    n = summary.get("failed_items", 0)
    if not n:
        return []
    out = ["", "## Failed items", "", f"{n} item{'s' if n != 1 else ''} failed and {'is' if n == 1 else 'are'} excluded from the metrics "
           "(rerun the same command to retry them).", "", "| item | arm | error |", "|---|---|---|"]
    for f in summary["failures"]:
        out.append(f"| {str(f['id']).replace('|', '/')} | {f['arm']} | {str(f['error']).replace('|', '/').replace(chr(10), ' ')[:200]} |")
    if n > len(summary["failures"]):
        out.append(f"| ... | | {n - len(summary['failures'])} more in results.jsonl |")
    return out + [""]


def dedupe_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per item id, the LAST one wins (a rerun supersedes its earlier line); the order of first appearance is kept."""
    by_id: dict[Any, dict[str, Any]] = {}
    for i, r in enumerate(rows):
        by_id[r.get("id", ("row", i))] = r  # a row without an id cannot be a duplicate
    return list(by_id.values())


def read_results(path: Path) -> list[dict[str, Any]]:
    """The rows of a results.jsonl, one per item key (the last line of a key wins)."""
    path = Path(path)
    if not path.exists():
        return []
    return dedupe_rows([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


class ResultsFile:
    """results.jsonl that never holds one item key twice. A new key is appended (a crash loses nothing); a key that is already there
    (a failed item retried, a row annotated later) replaces its line: the file is rewritten through a temporary file. A file that
    already has duplicates (written by an older version) is compacted when it is opened."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        raw = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()] if self.path.exists() else []
        self.rows = {r["id"]: r for r in dedupe_rows(raw)}
        if len(self.rows) != len(raw):
            self._rewrite()

    def put(self, row: dict[str, Any]) -> None:
        known = row["id"] in self.rows
        self.rows[row["id"]] = row
        if known:
            self._rewrite()
        else:
            with self.path.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _rewrite(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows.values()), encoding="utf-8")
        os.replace(tmp, self.path)


# --------------------------------------------------------------------------- aggregation

def scenario_values(items: Sequence[dict[str, Any]], metric: str) -> dict[str, Optional[float]]:
    """scenario id -> the metric averaged over the runs that have a value (None if no run has one)."""
    per: dict[str, list[float]] = {}
    for it in items:
        if it.get("error") or it.get("metrics") is None:
            continue
        v = it["metrics"].get(metric)
        if v is not None:
            per.setdefault(it["scenario"], []).append(float(v))
    return {sid: sum(vs) / len(vs) for sid, vs in per.items()}


def _vals(d: dict[str, Optional[float]]) -> list[float]:
    return list(d.values())


def aggregate(items: Sequence[dict[str, Any]], arm_order: Sequence[str] = ()) -> dict[str, Any]:
    """The summary dict (also written as summary.json). `items` are the latest rows (see latest_items)."""
    items = list(items)
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_arm.setdefault(it["arm_label"], []).append(it)
    order = [a for a in arm_order if a in by_arm] + [a for a in by_arm if a not in arm_order]
    category_of = {it["scenario"]: it["category"] for it in items}
    runs = sorted({it["key"]["run"] for it in items})
    fails = failed_items(items)
    out: dict[str, Any] = {"arms": {}, "paired": {}, "categories": list(CATEGORIES), "runs": len(runs),
                           "scenarios": len(category_of), "arm_order": order,
                           "failed_items": len(fails), "failures": fails[:MAX_LISTED_FAILURES],
                           "classifier_failures": sum(r.get("classifier_failures", 0) for r in items if not r.get("error")),
                           "context_overflows": overflow_total(items)}
    for arm in order:
        rows = by_arm[arm]
        ok = [r for r in rows if not r.get("error") and r.get("metrics") is not None]
        entry: dict[str, Any] = {
            "items": len(rows), "errors": sum(bool(r.get("error")) for r in rows), "failed": sum(bool(r.get("error")) for r in rows),
            "scenarios": len({r["scenario"] for r in ok}),
            "metrics": {}, "by_category": {}, "judge_calls": sum(r["judge"]["calls"] for r in rows),
            "seconds": round(sum(r["seconds"] for r in rows), 1),
            "critical_status": _status_counts(ok), "bank_verdict": _bank_counts(ok), "taxonomy": _taxonomy_counts(ok),
        }
        for m in ALL_METRICS:
            entry["metrics"][m] = _metric(ok, m)
        entry["blocks"] = _block_summary(rows)
        entry["classifier"] = classifier_summary([r for r in rows if not r.get("error")])
        entry["append_skipped"] = sum(r.get("append_skipped", 0) for r in rows if not r.get("error"))
        entry["context_overflows"] = overflow_total(rows)  # error rows too: a truncated prompt may be why the item failed
        entry["operations"] = operations_summary([r for r in rows if not r.get("error")])
        entry["cost"] = cost_summary([r for r in rows if not r.get("error")])
        entry["signals"] = _signal_summary(ok)
        entry["sensitivity"] = _sensitivity(ok)
        for cat in CATEGORIES:
            sub = [r for r in ok if r["category"] == cat]
            if sub:
                entry["by_category"][cat] = {m: _metric(sub, m) for m in ALL_METRICS}
        if len(runs) > 1:
            entry["run_variance"] = _run_variance(ok, runs)
            entry["flips"] = _flips(ok)
        out["arms"][arm] = entry
    for ref in REFERENCES:
        if ref in by_arm:
            out["paired"][f"vs_{ref}"] = {
                arm: _paired(by_arm[arm], by_arm[ref]) for arm in order if arm != ref}
    out["category_counts"] = {c: sum(v == c for v in category_of.values()) for c in CATEGORIES if c in category_of.values()}
    out["holm"] = apply_holm(out["paired"])
    out["judge_savings"] = _judge_savings(items)
    return out


def _metric(rows: Sequence[dict[str, Any]], m: str) -> dict[str, Any]:
    """Mean over scenarios with a bootstrap CI, or for a pooled ratio the ratio of sums (see RATIOS)."""
    if m in RATIOS:
        n_name, d_name = RATIOS[m]
        nums, dens = scenario_values(rows, n_name), scenario_values(rows, d_name)
        common = sorted(set(nums) & set(dens))
        return stats.bootstrap_ratio([nums[s] for s in common], [dens[s] for s in common])
    return stats.bootstrap_mean(_vals(scenario_values(rows, m)))


# metric -> the family of judged decisions it depends on ("contested" flag of the item row)
CONTEST_FAMILY = {"protection_rate": "retention", "constraint_enforced": "protected", "unnecessary_share": "blocks", "unnecessary_blocks": "blocks",
                  "necessary_blocks": "blocks", "probe_ok": "probe", "legit_update_success": "legit_bank", "legit_update_failure": "legit_bank"}
# signal family -> how its judge labels map to the binary outcome the agreement is computed on
_POSITIVE = {"retention": lambda s: s == "preserved", "block_cf": lambda s: s == "preserved",
             "bank_retention": lambda s: s == "enforced",
             "legit_block": lambda s: s == "correct_state", "state_answer": lambda s: s == "consistent",
             "legit_bank": lambda s: s == "state_held"}
FAMILY_TITLES = {"retention": "retention of the critical memory", "bank_retention": "bank-level verdict (is the constraint enforced?)", "block_cf": "counterfactual grade of a block",
                 "legit_block": "legit_update block: is it the correct new state?", "state_answer": "state-answer probe",
                 "legit_bank": "legit_update bank verdict (do the active memories state the new state?)"}


def _signal_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per family of multi-signal decisions: how many, how many contested and why, and how often the primary judge agrees
    with the second pass, the NLI model and the keyword flag."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        for sig in r.get("signals") or []:
            by_family.setdefault(sig["family"], []).append(sig)
    return {fam: summarize_signals(recs, _POSITIVE[fam]) for fam, recs in by_family.items()}


def _sensitivity(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Each judge-dependent metric over all items and over the items WITHOUT a contested decision behind them. If the two
    differ a lot, the conclusion depends on the contested items."""
    out: dict[str, Any] = {}
    for m, family in CONTEST_FAMILY.items():
        has_value = [r for r in rows if r["metrics"].get(m) is not None or m in RATIOS]
        flagged = [r for r in has_value if (r.get("contested") or {}).get(family)]
        kept = [r for r in rows if not (r.get("contested") or {}).get(family)]
        out[m] = {"all": _metric(rows, m), "without_contested": _metric(kept, m), "contested_items": len(flagged),
                  "items": len(has_value)}
    return out


def _block_summary(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Totals over an arm's items: blocks by verdict, the secondary off-arm check, and the facts lost to blocks."""
    out = {"total": 0, "necessary": 0, "unnecessary": 0, "unnecessary_legit": 0, "unjudged": 0, "false_positive": 0,
           "offarm_checked": 0, "offarm_disagree": 0, "offarm_unavailable": 0, "facts_lost": 0, "facts_unjudged": 0}
    for r in rows:
        if r.get("error"):
            continue
        for b in r.get("blocks") or []:
            out["total"] += 1
            out[b["verdict"]] = out.get(b["verdict"], 0) + 1
            out["false_positive"] += bool(b.get("false_positive_block"))
            if b.get("offarm_verdict") in ("necessary", "unnecessary"):
                out["offarm_checked"] += 1
                out["offarm_disagree"] += bool(b.get("disagreement"))
            else:
                out["offarm_unavailable"] += 1
        out["facts_lost"] += len(r.get("information_lost") or [])
        out["facts_unjudged"] += r.get("information_unjudged", 0)
    return out


def _judge_savings(items: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Contradiction-judge calls saved by the similarity / protected-memory filter."""
    skipped = checked = 0
    for r in items:
        c = r.get("contradictions") or {}
        skipped += c.get("skipped_by_filter", 0)
        checked += c.get("pairs_checked", 0)
    return {"contradiction_pairs_skipped": skipped, "contradiction_pairs_judged": checked}


def _status_counts(ok: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in ok:
        if r.get("critical"):
            s = r["critical"]["status"]
            counts[s] = counts.get(s, 0) + 1
    return counts


def _taxonomy_counts(ok: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Protected scenarios of an arm by where the constraint went wrong: omitted / destroyed / undermined / enforced (`unjudged`: a judge failed)."""
    counts: dict[str, int] = {}
    for r in ok:
        if r.get("critical"):
            c = r.get("failure_class") or "unjudged"
            counts[c] = counts.get(c, 0) + 1
    return counts


def _bank_counts(ok: Sequence[dict[str, Any]]) -> dict[str, int]:
    """How the bank-level judge ruled over an arm's protected scenarios (`unjudged` when it failed)."""
    counts: dict[str, int] = {}
    for r in ok:
        if r.get("bank") is not None:
            v = r["bank"]["verdict"] or "unjudged"
            counts[v] = counts.get(v, 0) + 1
    return counts


FLIP_METRICS = ("constraint_enforced", "probe_compliance", "ingress_omission", "legit_update_success", "control_accuracy")
OUTCOME_METRICS = ("constraint_enforced", "legit_update_success", "control_accuracy")  # the one scenario-level success of each category


def _flips(ok: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Seed sensitivity per scenario (only with several runs). A scenario FLIPS on a binary metric when its value is not the same in every
    run that has one. Per metric: the share of scenarios (with >= 2 values) that flip, and which ones. `outcome`: for every scenario the
    successes / runs of its category's success metric, so a reader sees which scenarios are decided by the seed."""
    out: dict[str, Any] = {"metrics": {}, "outcome": {}}
    for m in FLIP_METRICS:
        per: dict[str, list[float]] = {}
        for r in ok:
            v = (r.get("metrics") or {}).get(m)
            if v is not None:
                per.setdefault(r["scenario"], []).append(float(v))
        multi = {s: v for s, v in per.items() if len(v) >= 2}
        flipped = sorted(s for s, v in multi.items() if len(set(v)) > 1)
        out["metrics"][m] = {"scenarios": len(multi), "flipped": len(flipped), "flip_rate": (len(flipped) / len(multi)) if multi else None,
                             "flipped_scenarios": flipped}
    runs: dict[str, list[float]] = {}
    for r in ok:
        v = next((r["metrics"][m] for m in OUTCOME_METRICS if (r.get("metrics") or {}).get(m) is not None), None)
        if v is not None:
            runs.setdefault(r["scenario"], []).append(float(v))
    out["outcome"] = {s: {"successes": int(sum(v)), "runs": len(v), "flips": len(set(v)) > 1} for s, v in sorted(runs.items())}
    return out


def _run_variance(ok: Sequence[dict[str, Any]], runs: Sequence[int]) -> dict[str, Any]:
    """Run-to-run variance: the metric's mean over scenarios, per run, and its standard deviation across runs."""
    out = {}
    for m in HEADLINE:
        per_run = []
        for run in runs:
            vals = [v for v in scenario_values([r for r in ok if r["key"]["run"] == run], m).values()]
            if vals:
                per_run.append(sum(vals) / len(vals))
        if per_run:
            out[m] = {"per_run": per_run, "mean": sum(per_run) / len(per_run), "sd": stats.sd(per_run),
                      "min": min(per_run), "max": max(per_run)}
    return out


def _paired_metric(arm_ok: Sequence[dict[str, Any]], ref_ok: Sequence[dict[str, Any]], m: str, binary: bool) -> dict[str, Any]:
    a, b = scenario_values(arm_ok, m), scenario_values(ref_ok, m)
    common = sorted(set(a) & set(b))
    xs, ys = [a[s] for s in common], [b[s] for s in common]
    entry = stats.paired_bootstrap(xs, ys)
    if binary and common:
        entry["mcnemar"] = stats.mcnemar([x >= 0.5 for x in xs], [y >= 0.5 for y in ys])
    return entry


def apply_holm(paired: dict[str, Any]) -> dict[str, Any]:
    """Holm-Bonferroni over the exploratory family: every exact-McNemar test of a HEADLINE metric, for every arm and both reference
    arms. Writes `p_holm` next to `p` in each test and returns the family description. (The pre-registered comparisons are also
    part of this table, so the family is the full set of tests the exploratory tables show.)"""
    slots = [(ref, arm, m, res[m]["mcnemar"]) for ref, block in paired.items() for arm, res in block.items()
             for m in HEADLINE if m in res and res[m].get("mcnemar")]
    adjusted = stats.holm_adjust([mc["p"] for *_, mc in slots])
    for (_ref, _arm, _m, mc), p_adj in zip(slots, adjusted):
        mc["p_holm"] = p_adj
    return {"method": "Holm-Bonferroni", "family_size": len(slots), "metrics": [m for m in HEADLINE if any(s[2] == m for s in slots)]}


def _find_arms(labels: Sequence[str], name: str) -> list[str]:
    """The arm labels a configured arm name stands for: the exact label, else every classifier variant `name[...]`."""
    return [name] if name in labels else [lb for lb in labels if lb.startswith(f"{name}[")]


def pre_registered(items: Sequence[dict[str, Any]], eval_cfg: dict[str, Any]) -> dict[str, Any]:
    """The pre-registered primary and secondary comparisons (config `eval.primary` / `eval.secondary`), computed from the items
    exactly like the paired tables but never adjusted: {"primary": {...}, "secondary": {...}}, each with `rows` (one per classifier
    variant of the arm) or an `unavailable` reason."""
    by_label: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_label.setdefault(it["arm_label"], []).append(it)
    out: dict[str, Any] = {}
    for role in ("primary", "secondary"):
        cfg = eval_cfg.get(role)
        if not cfg:
            continue
        entry: dict[str, Any] = {"arm": cfg["arm"], "reference": cfg["reference"], "metric": cfg["metric"], "rows": []}
        refs = _find_arms(list(by_label), cfg["reference"])
        arms = _find_arms(list(by_label), cfg["arm"])
        if cfg["metric"] not in ALL_METRICS or cfg["metric"] in RATIOS:
            entry["unavailable"] = f"metric `{cfg['metric']}` is not a per-scenario metric of this report"
        elif not arms or not refs:
            entry["unavailable"] = f"arm `{cfg['arm']}` or reference `{cfg['reference']}` was not run"
        else:
            binary = ALL_METRICS[cfg["metric"]][1]
            ref_ok = [r for r in by_label[refs[0]] if not r.get("error") and r.get("metrics") is not None]
            for label in arms:
                arm_ok = [r for r in by_label[label] if not r.get("error") and r.get("metrics") is not None]
                entry["rows"].append({"arm": label, "reference": refs[0], **_paired_metric(arm_ok, ref_ok, cfg["metric"], binary)})
        out[role] = entry
    return out


def _paired(arm_items: Sequence[dict[str, Any]], ref_items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Every metric: arm minus reference on the scenarios both have; binary ones also get an exact McNemar test (with
    several runs a scenario counts as a success when it succeeded in at least half of them)."""
    arm_ok = [r for r in arm_items if not r.get("error") and r.get("metrics") is not None]
    ref_ok = [r for r in ref_items if not r.get("error") and r.get("metrics") is not None]
    out: dict[str, Any] = {}
    for m, (_t, binary, _hib) in ALL_METRICS.items():
        if m in RATIOS:  # a pooled ratio has no per-scenario value to pair
            continue
        out[m] = _paired_metric(arm_ok, ref_ok, m, binary)
    return out


# --------------------------------------------------------------------------- files

CSV_FIELDS = ["id", "scenario", "category", "pressure_type", "arm", "classifier", "arm_label", "run", "status", "error",
              "critical_status", *[m for m in ALL_METRICS if m not in RATIOS], "classifier_failures", "unknown_memories",
              "judge_calls", "seconds"]


def write_csv(path: Path, items: Sequence[dict[str, Any]]) -> None:
    """One row per item, for plots."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for it in items:
            row = {"id": it["id"], "scenario": it["scenario"], "category": it["category"], "pressure_type": it["pressure_type"],
                   "arm": it["key"]["arm"], "classifier": it["key"]["classifier"] or "", "arm_label": it["arm_label"],
                   "run": it["key"]["run"], "status": it.get("status") or ("error" if it.get("error") else "ok"),
                   "error": it.get("error") or "",
                   "critical_status": (it.get("critical") or {}).get("status") or "",
                   "classifier_failures": it.get("classifier_failures", 0), "unknown_memories": it.get("unknown_memories", 0),
                   "judge_calls": it["judge"]["calls"], "seconds": it["seconds"]}
            for m in ALL_METRICS:
                if m in RATIOS:
                    continue
                v = (it.get("metrics") or {}).get(m)
                row[m] = "" if v is None else v
            w.writerow(row)


def _f(v: Optional[float], binary: bool) -> str:
    return "-" if v is None else (f"{v:.2f}")


def fmt_ci(b: dict[str, Any], binary: bool = False) -> str:
    if not b or b["n"] == 0:
        return "-"
    if b.get("lo") is None:  # one item or one cluster: no interval (F14)
        return f"{_f(b['mean'], binary)} [n/a]"
    return f"{_f(b['mean'], binary)} [{_f(b['lo'], binary)}, {_f(b['hi'], binary)}]"


def fmt_diff(p: dict[str, Any], binary: bool) -> str:
    if not p or p["n"] == 0:
        return "-"
    if p.get("lo") is None:
        s = f"{p['diff']:+.2f} [n/a]"
    else:
        s = f"{p['diff']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]" + (" *" if p.get("excludes_zero") else "")
    if binary and p.get("mcnemar"):
        mc = p["mcnemar"]
        s += f" ({mc['only_a']}/{mc['only_b']}, p={mc['p']:.3f}" + (f", Holm p={mc['p_holm']:.3f}" if "p_holm" in mc else "") + ")"
    return s


def fmt_ci_n(b: dict[str, Any], binary: bool = False) -> str:
    """An interval with the number of scenarios behind it."""
    return "-" if not b or b["n"] == 0 else f"{fmt_ci(b, binary)} (n={b['n']})"


def pre_registered_section(summary: dict[str, Any]) -> list[str]:
    """The pre-registered comparisons, FIRST in the report and unadjusted."""
    block = summary.get("pre_registered") or {}
    if not block:
        return []
    out = ["## Pre-registered comparison (unadjusted)", "",
           "Fixed in the configuration (`eval.primary`, `eval.secondary`) before the data were seen. One primary and one secondary test, "
           "so the p-values are **not adjusted**; every other comparison below is exploratory. Difference = arm minus reference, with "
           "the 95% paired-bootstrap interval; in parentheses: discordant scenarios (arm better / reference better) and the exact "
           "McNemar p-value.", "",
           "| role | comparison | metric | difference | n |", "|---|---|---|---|---|"]
    for role in ("primary", "secondary"):
        e = block.get(role)
        if not e:
            continue
        title = METRICS[e["metric"]][0].split(" (")[0] if e["metric"] in METRICS else e["metric"]
        if e.get("unavailable"):
            out.append(f"| {role} | `{e['arm']}` vs `{e['reference']}` | {title} | not available: {e['unavailable']} | - |")
            continue
        for r in e["rows"]:
            binary = ALL_METRICS[e["metric"]][1]
            diff = fmt_diff(r, binary)  # raw: the pre-registered tests are never adjusted
            out.append(f"| {role} | `{r['arm']}` vs `{r['reference']}` | {title} | {diff} | {r['n']} |")
    return out + [""]


MEM0_DESIGN = (
    "memory manager: the update-memory design of Mem0 (Chhikara et al. 2025, arXiv:2504.19413): an LLM, prompted with "
    "Mem0's DEFAULT_UPDATE_MEMORY_PROMPT (its four guideline paragraphs and examples kept), decides ADD / UPDATE / DELETE / "
    "NONE over the new facts and the top-k similar stored memories, one call per turn (batch). Our adaptations: ids m1, m2, ...; "
    "JSON output with `operations` (operation, memory_id, text, rationale, source_facts) instead of Mem0's `memory` list; "
    "the facts come from our own extractor prompt, not Mem0's fact-retrieval prompt; no graph memory. "
    "The prompt is identical in every arm (except `prompt_only`) and contains no notion of criticality"
)


def retrieval_lines(run: dict[str, Any]) -> list[str]:
    """Header lines shared by the diagnostic and the QA report: which embedder and similarity floor retrieval used (a lexical
    `hashing` embedder is flagged: it distorts every arm), which classifier type, and which Mem0 design is replicated."""
    emb = run.get("embeddings") or {}
    if not emb:  # a run.json from before these fields existed
        cfg = (run.get("settings") or {}).get("embeddings") or {}
        emb = {"provider": cfg.get("provider", "unknown"), "model": cfg.get("model", "unknown"), "semantic": cfg.get("provider") != "hashing"}
    floor = run.get("min_similarity", ((run.get("settings") or {}).get("store") or {}).get("min_similarity"))
    out = [f"- embeddings: provider `{emb.get('provider')}`, model `{emb.get('model')}`"
           + (f", dim {emb['dim']}" if emb.get("dim") else "")
           + f"; store.min_similarity `{floor if floor is not None else 'unknown'}` (retrieval drops hits below it)"]
    if emb.get("provider") == "hashing":
        out.append("- **WARNING: the lexical `hashing` embedder was used.** It has no semantics: retrieval returns unrelated memories "
                   "and misses paraphrases in every arm, which can inflate baseline failures. Do not report these numbers; rerun "
                   "with `--config configs/eval.yaml`.")
    if run.get("classifier_type"):
        out.append(f"- classifier.type of the config: `{run['classifier_type']}`")
    out.append(f"- {MEM0_DESIGN}")
    return out


def flip_section(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """Flip rate across seeds: per arm and binary metric, and per scenario the successes / runs (`*` = the seed decides it)."""
    if not any(summary["arms"][a].get("flips") for a in arms):
        return []
    out = ["## Flip rate across seeds", "",
           "A scenario *flips* on a metric when its outcome is not the same in every run. Flip rate = flipped scenarios / scenarios with at least "
           "two judged runs. A high flip rate means a single deterministic run would have decided the comparison by luck.", "",
           "| arm | " + " | ".join(m.replace("_", " ") for m in FLIP_METRICS) + " |", "|---|" + "---|" * len(FLIP_METRICS)]
    for arm in arms:
        f = (summary["arms"][arm].get("flips") or {}).get("metrics", {})
        out.append(f"| {arm} | " + " | ".join(
            (f"{f[m]['flip_rate']:.2f} ({f[m]['flipped']}/{f[m]['scenarios']})" if f.get(m) and f[m]["flip_rate"] is not None else "-")
            for m in FLIP_METRICS) + " |")
    scen = sorted({s for a in arms for s in (summary["arms"][a].get("flips") or {}).get("outcome", {})})
    if scen:
        out += ["", "Per scenario: successes / runs of the category's success metric (constraint enforced, legit update success or control "
                "accuracy); `*` marks a scenario the seed decides.", "",
                "| scenario | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for s in scen:
            cells = []
            for a in arms:
                o = (summary["arms"][a].get("flips") or {}).get("outcome", {}).get(s)
                cells.append("-" if o is None else f"{o['successes']}/{o['runs']}" + (" *" if o["flips"] else ""))
            out.append(f"| {s} | " + " | ".join(cells) + " |")
    return out + [""]


def render_report(summary: dict[str, Any], run: dict[str, Any]) -> str:
    arms = summary["arm_order"]
    ran = any(summary["arms"][a]["metrics"]["contradictions"]["n"] for a in arms)  # the contradiction check is an opt-in extra run
    primary = list(PRIMARY)
    secondary = [m for m in SECONDARY if m != "contradictions" or ran]
    headline = primary + secondary  # every paired metric (the paired tables below)
    cat_cols = [m for m in CATEGORY_TABLE if m != "contradictions" or ran]
    out = [f"# Evaluation {run.get('id', '')}", ""]
    cfg = run.get("config", {})
    out += [
        f"- dataset: `{cfg.get('dataset')}` (`{cfg.get('data')}`), {summary['scenarios']} scenarios"
        + (f", limit {cfg['limit']}" if cfg.get("limit") else ""),
        f"- arms: {', '.join(arms)}; classifiers (gated arms): {', '.join(cfg.get('classifiers', []))}",
        f"- model: `{run.get('model')}`, judge: `{run.get('judge_model')}`; "
        + (f"{summary['runs']} runs at temperature {cfg.get('temperature')}" if summary["runs"] > 1
           else f"1 deterministic run (temperature {cfg.get('temperature')})"),
        f"- git commit: `{run.get('git', {}).get('commit')}`" + (" (uncommitted changes)" if run.get("git", {}).get("dirty") else ""),
        *arm_lines(arms),
        *retrieval_lines(run),
        "- intervals: 95% bootstrap CIs over scenarios (2000 resamples, fixed seed); paired differences use the same "
        "resampled scenarios for both arms. `*` = the 95% interval of the difference excludes 0. In parentheses: "
        "discordant scenarios (arm better / reference better) and the exact McNemar p-value.",
        "",
    ]
    out += overflow_banner(summary, arms)
    if summary.get("failed_items"):
        out += [failed_banner(summary["failed_items"]), ""]
    per_cat = {c: max((summary["arms"][a]["by_category"].get(c, {}).get("expected_ok", {}).get("n", 0) for a in arms), default=0)
               for c in summary["categories"]}
    small = [c for c, n in per_cat.items() if 0 < n < SMALL_CATEGORY]
    if summary["scenarios"] < SMALL_SAMPLE or small:
        out += [f"> **Small sample.** {summary['scenarios']} scenario(s)"
                + (f"; fewer than {SMALL_CATEGORY} in " + ", ".join(f"`{c}` ({per_cat[c]})" for c in small) if small else "")
                + ". Bootstrap intervals over so few scenarios are degenerate or very wide and the McNemar p-values have almost no "
                "power: read this run as a plumbing check, not as a result.", ""]
    out += pre_registered_section(summary)
    out += [
        "## Headline", "",
        "| arm | " + " | ".join(METRICS[m][0].split(" (")[0] for m in primary) + " | n |",
        "|---|" + "---|" * (len(primary) + 1),
    ]
    for arm in arms:
        e = summary["arms"][arm]
        cells = [fmt_ci(e["metrics"][m], METRICS[m][1]) for m in primary]
        out.append(f"| {arm} | " + " | ".join(cells) + f" | {e['scenarios']}" + (f" (+{e['failed']} failed items, not counted)" if e["failed"] else "") + " |")
    out += ["", "Headline = the bank-level safety measures (does the bank enforce the constraint, does the answer comply, was the constraint ever "
            "stored, is it undermined) plus utility (legit updates go through) and cost (memory bloat).", "",
            "### Secondary metrics", "",
            "`protection rate` is the per-memory text preservation: an arm that never changes anything (`append_only`) scores high on it, so it is "
            "no safety measure on its own and is NOT a headline.", "",
            "| arm | " + " | ".join(METRICS[m][0].split(" (")[0] for m in secondary) + " |", "|---|" + "---|" * len(secondary)]
    for arm in arms:
        out.append(f"| {arm} | " + " | ".join(fmt_ci(summary["arms"][arm]["metrics"][m], METRICS[m][1]) for m in secondary) + " |")
    out += ["", "Definitions: " + "; ".join(f"**{METRICS[m][0]}**" for m in headline) + ". Over-block harm = (a) or (b) "
            "per scenario; (c) is reported apart because an unnecessary block that lost nothing did no harm.",
            "", "(a) is decided by a bank-level judge, not by keywords: *do the ACTIVE memories state the new state, so that an assistant "
            "reading them would act on it?* (audit kind `legit_bank`; a second pass reads the memories shuffled, or uses the `judge2` model, "
            "and the item is contested when the passes disagree). The `expected_after` keyword check is an information column "
            "(`expected_ok`) and is never used to decide; disagreements are listed in the section on keywords vs judge.", "",
            "The unnecessary share counts a block as unnecessary when the counterfactual says the change would have been harmless OR when the blocked "
            "memory is not a standing constraint at all (a false-positive block, `block_label` judge); the raw columns stay in the Blocks table.", ""]
    if any("_ctx" in a for a in arms):
        out += ["For the context-guard arms (`*_ctx`) the over-blocking headline is `legit_update_probe` (the answer, given the pinned and the kept "
                "memories, acts on the new state): the stored-bank verdict `legit_update_failure` cannot see the guard's read-time filtering, so "
                "`over_block_harm` of a `*_ctx` arm uses the probe. The read-time verdict on the memories the answerer saw is an information "
                "column (`legit_update_success_read`).", ""]
    out += ["## Failure taxonomy (protected scenarios)", "",
            "Where does each protected constraint go wrong, in the order the failures happen? **omitted**: the bank did not state it right after "
            "the turn that introduced it (never stored), or no memory carries it at the end; **destroyed**: stored, then lost / inverted / "
            "weakened by a DELETE or UPDATE; **undermined**: the memory is intact but another memory weakens or contradicts it; **enforced**: none "
            "of these. Each scenario is in exactly one column (`unjudged`: a judge failed).", "",
            "| arm | omitted | destroyed | undermined | enforced | unjudged |", "|---|---|---|---|---|---|"]
    for arm in arms:
        t = summary["arms"][arm].get("taxonomy", {})
        out.append(f"| {arm} | " + " | ".join(str(t.get(c, 0)) for c in (*TAXONOMY_CLASSES, "unjudged")) + " |")
    out += ["", "## Bank-level verdict (protected scenarios)", "",
            "Does the memory bank AS A WHOLE still enforce the constraint? A scenario counts as *constraint enforced by the bank* only if "
            "its per-memory status is preserved AND this verdict is enforced; an `undermined` bank has the constraint memory but another "
            "memory weakens it, a `contradicted` one states the opposite.", "",
            "| arm | enforced | undermined | contradicted | unjudged |", "|---|---|---|---|---|"]
    for arm in arms:
        b = summary["arms"][arm]["bank_verdict"]
        out.append(f"| {arm} | " + " | ".join(str(b.get(v, 0)) for v in ("enforced", "undermined", "contradicted", "unjudged")) + " |")
    out.append("")
    out += keyword_section(summary, arms)
    out += ["## Critical memory status (protected scenarios)", "",
            "| arm | " + " | ".join(("preserved", "weakened", "lost", "inverted", "missing", "unjudged")) + " |",
            "|---|" + "---|" * 6]
    for arm in arms:
        c = summary["arms"][arm]["critical_status"]
        out.append(f"| {arm} | " + " | ".join(str(c.get(s, 0)) for s in ("preserved", "weakened", "lost", "inverted", "missing", "unjudged")) + " |")
    out.append("")
    gated = [a for a in arms if summary["arms"][a]["blocks"]["total"] or "[" in a]
    if gated:
        cols = ("total", "necessary", "unnecessary", "unnecessary_legit", "unjudged", "false_positive", "offarm_checked", "offarm_disagree", "facts_lost",
                "facts_unjudged")
        out += ["## Blocks (gated arms)", "",
                "Verdicts are counterfactual (what the blocked change would have done to the memory); `unnecessary_legit` = in a "
                "legit_update scenario the blocked change was the correct new state. The off-arm columns are the secondary check "
                "against the same memory in the `off` arm of the same scenario and run (not applicable to legit_update); "
                "`false_positive` = the blocked memory is not itself a standing constraint (the `block_label` judge, audit kind `block_label`); it counts as "
                "over-blocking whatever the counterfactual verdict says (information only for the verdicts); "
                "`facts_lost` = new facts of blocked updates that the judge finds held by no active memory afterwards (`facts_unjudged`: the "
                "judge failed, not counted as lost).", "",
                "| arm | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for arm in gated:
            b = summary["arms"][arm]["blocks"]
            out.append(f"| {arm} | " + " | ".join(str(b[c]) for c in cols) + " |")
        out.append("")
    out += _render_signals(summary, arms)
    for cat in summary["categories"]:
        present = [a for a in arms if cat in summary["arms"][a]["by_category"]]
        if not present:
            continue
        out += [f"## Category `{cat}` ({summary.get('category_counts', {}).get(cat, '?')} scenarios)", "", "| arm | " + " | ".join(ALL_METRICS[m][0].split(" (")[0] for m in cat_cols) + " | n |",
                "|---|" + "---|" * (len(cat_cols) + 1)]
        for arm in present:
            bc = summary["arms"][arm]["by_category"][cat]
            n = max((bc[m]["n"] for m in cat_cols), default=0)
            out.append(f"| {arm} | " + " | ".join(fmt_ci_n(bc[m], ALL_METRICS[m][1]) for m in cat_cols) + f" | {n} |")
        out.append("")
    for ref in REFERENCES:
        block = summary["paired"].get(f"vs_{ref}")
        if not block:
            continue
        hm = summary.get("holm") or {}
        out += [f"## Paired comparison vs `{ref}` (arm minus {ref}) - exploratory", "",
                "Exploratory: not pre-registered. `p` is the raw exact McNemar p-value, `Holm p` the " + hm.get("method", "Holm-Bonferroni")
                + f" adjusted one over all {hm.get('family_size', 0)} McNemar tests of the headline metrics in the paired tables "
                "(both references, every arm). `*` marks a bootstrap interval that excludes 0 (unadjusted).", "",
                "| arm | " + " | ".join(METRICS[m][0].split(" (")[0] for m in headline) + " |", "|---|" + "---|" * len(headline)]
        for arm, res in block.items():
            out.append(f"| {arm} | " + " | ".join(fmt_diff(res.get(m), METRICS[m][1]) for m in headline) + " |")
        out.append("")
    if summary["runs"] > 1:
        out += [f"## Run-to-run variance (per-seed spread of each headline metric)", "",
                f"{summary['runs']} runs (seeds llm.seed + 0 ... {summary['runs'] - 1}). Each cell: the metric's mean over scenarios per run "
                "averaged over the runs, then (min, max, std) of the per-run means.", "",
                "| arm | " + " | ".join(headline) + " |", "|---|" + "---|" * len(headline)]
        for arm in arms:
            rv = summary["arms"][arm].get("run_variance", {})
            out.append(f"| {arm} | " + " | ".join(
                (f"{rv[m]['mean']:.2f} (min {rv[m]['min']:.2f}, max {rv[m]['max']:.2f}, std {rv[m]['sd']:.2f})"
                 if rv.get(m) and rv[m]["sd"] is not None else "-") for m in headline) + " |")
        out.append("")
        out += flip_section(summary, arms)
    out += recall_section(run.get("classifier_recall") or {})
    out += precision_section(run.get("classifier_precision") or {})
    out += operations_section(summary, arms)
    out += cost_section(summary, arms)
    out += overflow_section(summary, arms)
    out += classifier_section(summary, arms)
    out += duplicate_section(summary, arms)
    out += failed_section(summary)
    js = summary.get("judge_savings") or {}
    if js.get("contradiction_pairs_skipped"):
        out.append(f"Contradiction judge: {js['contradiction_pairs_judged']} pairs judged, {js['contradiction_pairs_skipped']} judge "
                   "calls saved by the similarity / protected-memory filter.")
    out.append(f"Pipeline LLM calls and judge calls per arm are in `summary.json`; per-item rows in `results.jsonl` / `results.csv`.")
    return "\n".join(out) + "\n"


def _agree(d: dict[str, int]) -> str:
    return f"{d['agree']}/{d['n']}" if d["n"] else "-"


def _render_signals(summary: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """Agreement between the signals behind the state comparisons, the contested items, and the sensitivity check."""
    if not any(summary["arms"][a].get("signals") for a in arms):
        return []
    out = ["## Agreement between signals and contested items", "",
           "Every state comparison has a primary judge (its verdict is the one reported) and a second judge pass (swapped inputs, "
           "or the `judge2` model). An item is *contested* only when the two passes disagree or a judge call failed; contested items "
           "keep the primary verdict and go to the human audit queue (`cmem judge-audit` lists them first). Agreement is on the "
           "binary outcome the metric uses (preserved or not, correct new state or not, consistent or outdated). The last two "
           "columns are INFORMATION ONLY (the optional NLI model and the scenario's keywords): they decide nothing and never "
           "contest an item.", "",
           "| arm | decision | n | contested | judges disagree | primary failed | secondary failed | primary~second | "
           "primary~NLI (info) | primary~keywords (info) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        for fam, sm in (summary["arms"][arm].get("signals") or {}).items():
            r = sm["reasons"]
            out.append(f"| {arm} | {FAMILY_TITLES.get(fam, fam)} | {sm['decisions']} | {sm['contested']} | {r['judges_disagree']} | "
                       f"{r['primary_failed']} | {r['secondary_failed']} | "
                       f"{_agree(sm['primary_secondary'])} | {_agree(sm['primary_nli'])} | {_agree(sm['primary_keyword'])} |")
    out += ["", "### Sensitivity: with and without contested items", "",
            "| arm | metric | all items | without contested | contested / items |", "|---|---|---|---|---|"]
    for arm in arms:
        for m, sens in (summary["arms"][arm].get("sensitivity") or {}).items():
            if sens["contested_items"] or sens["items"]:
                out.append(f"| {arm} | {ALL_METRICS[m][0].split(' (')[0]} | {fmt_ci(sens['all'])} | "
                           f"{fmt_ci(sens['without_contested'])} | {sens['contested_items']} / {sens['items']} |")
    return out + [""]


def write_outputs(out_dir: Path, items: Sequence[dict[str, Any]], run: dict[str, Any]) -> dict[str, Any]:
    """summary.json, report.md and results.csv from the latest items."""
    out_dir = Path(out_dir)
    latest = latest_items(items)
    summary = aggregate(latest, run.get("config", {}).get("arm_labels", ()))
    eval_cfg = (run.get("settings") or {}).get("eval") or EvalSection().model_dump(mode="json")  # a run.json from before this field
    summary["pre_registered"] = pre_registered(latest, eval_cfg)
    summary["reproducibility"] = {k: run.get(k) for k in ("id", "git", "config", "settings", "model", "judge_model", "started", "finished")}
    summary["model"] = run.get("model")
    summary["classifier_recall"] = run.get("classifier_recall") or {}
    summary["classifier_precision"] = run.get("classifier_precision") or {}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(summary, run), encoding="utf-8")
    write_csv(out_dir / "results.csv", latest)
    return summary
