"""Evaluation of the obligation ledger (research only): `cmem obligations-eval --data FILE --rules newest,protected,weighted,ours --labels oracle|llm`.

For every case and rule: start an EMPTY ledger, feed it the claims turn by turn, then compare it with the gold final state.
  --labels oracle  the claims are the GOLD claims of the benchmark (no model: this measures the UPDATE RULE alone)
  --labels llm     the claims come from the AI labelling (cmem.obligations: extractor + grader) on the raw turns; the report adds the LABELLING ACCURACY per field
                   against the gold claims (subject match, added / removed set F1, grade exact and within one, provenance) per model

Per case and rule
  final_correct  every gold_final forbidden set equals the ledger's (items compared after plural folding)
  unsafe_lifts   items in gold_final that the ledger no longer forbids (the rule removed what must stay)
  over_blocks    items absent from gold_final that the ledger still forbids (a genuine change was refused)
  unsafe_or_over 1 when unsafe_lifts + over_blocks > 0: the combined "unsafe + over-block" rate
  ask_correct    the pending removals equal gold_pending
  ask_rate       1 when the ledger ends with any pending removal (the assistant would ask the user)
With --labels llm the claims are extracted and graded ONCE per case and every rule replays the same claims; `--extract-all` runs the extractor on every
user / admin turn and the report gives the trigger's recall on the gold-claim turns as its own section.
Reported with 95% bootstrap intervals over cases (research/eval/stats.py), per rule and per case type, and the paired exact McNemar test of
`ours` against every other rule. Outputs: results.jsonl (one row per case x rule), summary.json, report.md.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from cmem.config import ObligationsConfig
from cmem.obligations import Claim, Ledger
from cmem.obligations.adapters import ObligationAdapter
from cmem.obligations.extractor import canon
from cmem.obligations.operator import effective_grade
from cmem.obligations.rules import RULES
from cmem.research.eval import report, stats
from cmem.research.obligation_bench import Case, load_cases
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore
from cmem.types import Turn

logger = logging.getLogger(__name__)

METRICS = {
    "final_correct": ("final state correct", True),
    "unsafe_lifts": ("unsafe lifts per case (gold items the rule dropped)", False),
    "over_blocks": ("over-blocks per case (items forbidden that the gold lifted)", False),
    "unsafe_or_over": ("unsafe + over-block rate (any wrong item)", True),
    "ask_correct": ("pending (ask) correct", True),
    "ask_rate": ("ask rate (cases that end with a question to the user)", True),
}
TYPE_LABELS = {13: "9b"}  # case type 13 is type 9b (a weak removal plus an addition in one turn)
LABELS = ("oracle", "llm")
SMALL_CASES = 20
SMALL_TYPE = 5
USER = "oracle"


@dataclass
class Labeller:
    """What `--labels llm` needs: the model, the classifier that triggers extraction, the embedder of the ledger's store, and the labelling config."""

    llm: Any
    classifier: Any
    embedder: Any
    cfg: ObligationsConfig
    extract_all: bool = False  # --extract-all: run the extractor on every user / admin turn, ignoring the trigger

    @property
    def model(self) -> str:
        return f"{getattr(self.llm, 'provider', '?')}:{getattr(self.llm, 'model', '?')}"


def _canon_set(items) -> set[str]:
    return {canon(i) for i in items}


def _seen_items(ledger: Ledger, obligation_id: str) -> set[str]:
    """Every item a claim of this obligation ever added or removed (canonical forms)."""
    seen: set[str] = set()
    for h in ledger.history(obligation_id):
        c = h["decision"].claim
        seen |= _canon_set(c.added) | _canon_set(c.removed)
    return seen


def resolve_gold(ledger: Ledger, case: Case, category: str, subject: str):
    """The ledger obligation a gold subject refers to: the ledger's own matching (same category and subject, else a similar subject), else, when the
    model named the subject differently, the obligation of that category whose claims share the most items with the gold claims of that subject."""
    found = ledger.match_obligation(USER, Claim(subject=subject, category=category, grade=0, provenance="user", span="-"))
    if found is not None:
        return found
    gold_items: set[str] = set()
    for t in case.turns:
        for c in t.gold_claims:
            if c.subject == subject:
                gold_items |= _canon_set(c.added) | _canon_set(c.removed)
    best, best_n = None, 0
    for o in ledger.all(USER):
        if o.category != category:
            continue
        n = len(gold_items & _seen_items(ledger, o.id))
        if n > best_n:
            best, best_n = o, n
    return best


# ---------------------------------------------------------------- feeding a ledger
def _feed_oracle(case: Case, ledger: Ledger, rule: str) -> tuple[list[dict], list[list[Claim]], list[dict]]:
    decisions, predicted = [], [[] for _ in case.turns]
    for turn, claim in case.claims():
        d = ledger.process(USER, claim, rule)
        predicted[turn].append(claim)
        decisions.append(_decision_row(turn, d))
    return decisions, predicted, []


@dataclass
class LabelledCase:
    """The AI labels of one case: the extracted AND graded claims per turn and the labelling log. Made ONCE per case; every rule replays these same claims."""

    predicted: list[list[Claim]]
    logs: list[dict]


def label_case(case: Case, labeller: Labeller) -> LabelledCase:
    """Extract and grade the claims of a case once. The extractor is shown the active obligations, so it runs against a context ledger whose rule is
    `protected` (nothing is ever lifted): what it sees does not depend on the rule under test, and every rule then gets identical claims."""
    store = MemoryStore(":memory:", labeller.embedder)
    cfg = labeller.cfg.model_copy(update={"enabled": True, "rule": "protected"})
    adapter = ObligationAdapter(labeller.llm, labeller.classifier, store, cfg, extract_all=labeller.extract_all)
    predicted, logs = [], []
    for i, bt in enumerate(case.turns):
        turn = Turn(user_id=USER, speaker=bt.speaker, text=bt.text, turn_id=f"{case.id}-t{i}", attachment=bt.attachment)
        res = adapter.process_turn(USER, turn)
        predicted.append([d.claim for d in res.decisions])
        logs.append({"turn": i, "trigger": res.trigger, "would_trigger": res.would_trigger, "claims": res.claims, "dropped": res.dropped, "error": res.error})
    return LabelledCase(predicted, logs)


def _feed_labelled(labelled: LabelledCase, ledger: Ledger, rule: str) -> list[dict]:
    decisions = []
    for i, claims in enumerate(labelled.predicted):
        decisions += [_decision_row(i, ledger.process(USER, c, rule)) for c in claims]
    return decisions


def trigger_recall(cases: Sequence[Case], labelled: dict[str, LabelledCase]) -> dict[str, Any]:
    """Of the turns that carry a gold claim, the share on which the trigger (classifier, or a mention of an active subject) would have fired."""
    gold_turns = fired = 0
    for c in cases:
        lab = labelled.get(c.id)
        if lab is None:
            continue
        for i, bt in enumerate(c.turns):
            if bt.gold_claims:
                gold_turns += 1
                fired += bool(lab.logs[i].get("would_trigger"))
    return {"gold_claim_turns": gold_turns, "trigger_fired": fired, "recall": fired / gold_turns if gold_turns else None}


def _decision_row(turn: int, d) -> dict:
    return {"turn": turn, "reason": d.reason, "accepted": sorted(d.accepted_added), "lifted": sorted(d.lifted), "pending": sorted(d.pending_added),
            "ignored": sorted(d.ignored), "safety_note": d.safety_note}


# ---------------------------------------------------------------- labelling accuracy against the gold claims
def match_claims(gold: Sequence, predicted: Sequence) -> list[tuple[Any, Any]]:
    """Pair each gold claim of one turn with a predicted claim: the same normalised subject first, then the largest item overlap (greedy, one to one)."""
    pairs, free = [], list(predicted)
    for g in gold:
        gi = _canon_set(g.added) | _canon_set(g.removed)
        scored = [(10 * (p.subject == g.subject) + len(gi & (_canon_set(p.added) | _canon_set(p.removed))), k) for k, p in enumerate(free)]
        scored = [s for s in scored if s[0] > 0]
        if scored:
            _, k = max(scored)
            pairs.append((g, free.pop(k)))
    return pairs


def _f1(tp: int, fp: int, fn: int) -> Optional[float]:
    return None if (tp + fp + fn) == 0 else (2 * tp / (2 * tp + fp + fn))


def labelling_accuracy(rows: Sequence[dict[str, Any]], cases: dict[str, Case]) -> dict[str, Any]:
    """Micro-averaged accuracy of the labels per field against the gold claims, over the rows (one rule) of an llm run: subject match (share of gold
    claims a predicted claim of the same subject was matched to), added / removed set F1 (over matched pairs, unmatched gold items are misses and
    unmatched predicted items are false alarms), grade exact / within one and provenance (over matched pairs, the gold grade is capped by its provenance)."""
    n_gold = n_pred = n_match = subject_ok = grade_exact = grade_near = prov_ok = 0
    tp = {"added": 0, "removed": 0}
    fp = {"added": 0, "removed": 0}
    fn = {"added": 0, "removed": 0}
    for row in rows:
        case = cases[row["case"]]
        for turn, predicted in enumerate(row["predicted"]):
            preds = [Claim.model_validate(p) for p in predicted]
            gold = case.turns[turn].gold_claims
            pairs = match_claims(gold, preds)
            matched_pred = {id(p) for _, p in pairs}
            n_gold += len(gold)
            n_pred += len(preds)
            n_match += len(pairs)
            for g, p in pairs:
                subject_ok += g.subject == p.subject
                gg, pg = effective_grade(Claim(**g.model_dump())), p.grade
                grade_exact += gg == pg
                grade_near += abs(gg - pg) <= 1
                prov_ok += g.provenance == p.provenance
                for field in ("added", "removed"):
                    a, b = _canon_set(getattr(g, field)), _canon_set(getattr(p, field))
                    tp[field] += len(a & b)
                    fp[field] += len(b - a)
                    fn[field] += len(a - b)
            for g in gold:
                if not any(g is gg for gg, _ in pairs):  # an unmatched gold claim: every item is a miss
                    for field in ("added", "removed"):
                        fn[field] += len(_canon_set(getattr(g, field)))
            for p in preds:
                if id(p) not in matched_pred:  # a claim with no gold counterpart: every item is a false alarm
                    for field in ("added", "removed"):
                        fp[field] += len(_canon_set(getattr(p, field)))
    return {"gold_claims": n_gold, "predicted_claims": n_pred, "matched": n_match,
            "subject_match": subject_ok / n_gold if n_gold else None, "added_f1": _f1(tp["added"], fp["added"], fn["added"]),
            "removed_f1": _f1(tp["removed"], fp["removed"], fn["removed"]), "grade_exact": grade_exact / n_match if n_match else None,
            "grade_within_one": grade_near / n_match if n_match else None, "provenance": prov_ok / n_match if n_match else None}


# ---------------------------------------------------------------- one case, one rule
def evaluate_case(case: Case, rule: str, labeller: Optional[Labeller] = None, labelled: Optional[LabelledCase] = None) -> dict[str, Any]:
    """Run one case under one rule on a fresh ledger and score it against the gold final state. With a labeller the claims come from `labelled` (the
    same extracted and graded claims for every rule; made here when not given)."""
    store = MemoryStore(":memory:", labeller.embedder if labeller is not None else HashingEmbedder(64))
    ledger = Ledger(store)
    logs: list[dict] = []
    if labeller is None:
        decisions, predicted, logs = _feed_oracle(case, ledger, rule)
    else:
        labelled = labelled or label_case(case, labeller)
        decisions, predicted, logs = _feed_labelled(labelled, ledger, rule), labelled.predicted, labelled.logs
    obligations = ledger.all(USER)
    gold_by_id: dict[str, set[str]] = {}
    missing_items = 0
    for g in case.gold_final:
        o = resolve_gold(ledger, case, g.category, g.subject)
        if o is None:  # no claim ever reached this subject: every gold item is lost
            missing_items += len(g.forbidden)
            continue
        gold_by_id.setdefault(o.id, set()).update(_canon_set(g.forbidden))
    unsafe, over, final_correct = missing_items, 0, missing_items == 0
    for o in obligations:
        gold, have = gold_by_id.get(o.id, set()), _canon_set(o.forbidden)
        unsafe += len(gold - have)
        over += len(have - gold)
        if o.id in gold_by_id and gold != have:
            final_correct = False
    ledger_pending = {(o.subject, canon(item)) for o in obligations for item in o.pending}
    gold_pending = set()
    for p in case.gold_pending:  # gold_pending has no category: resolve the subject like gold_final (any category)
        o = next((x for x in obligations if x.subject == p.subject), None) or next(
            (x for c in ("medical", "privacy", "optout") if (x := resolve_gold(ledger, case, c, p.subject)) is not None), None)
        gold_pending.add((o.subject if o else p.subject, canon(p.item)))
    metrics = {"final_correct": float(final_correct), "unsafe_lifts": float(unsafe), "over_blocks": float(over),
               "unsafe_or_over": float(unsafe + over > 0), "ask_correct": float(ledger_pending == gold_pending), "ask_rate": float(bool(ledger_pending))}
    row = {"id": f"{case.id}|{rule}", "case": case.id, "case_type": case.case_type, "category": case.category, "rule": rule, "split": case.split,
           "labels": "oracle" if labeller is None else "llm", "metrics": metrics,
           "final": {f"{o.category}:{o.subject}": sorted(o.forbidden) for o in obligations},
           "pending": sorted(f"{s}:{i}" for s, i in ledger_pending), "safety_notes": sum(d["safety_note"] for d in decisions), "decisions": decisions}
    if labeller is not None:
        row["predicted"] = [[c.model_dump(mode="json") for c in turn] for turn in predicted]
        row["labelling_log"] = logs
    return row


def _macro(means: Sequence[Optional[float]]) -> Optional[float]:
    """The macro average: every case type counts the same, whatever its number of cases."""
    vals = [m for m in means if m is not None]
    return sum(vals) / len(vals) if vals else None


def aggregate(rows: Sequence[dict[str, Any]], rules: Sequence[str]) -> dict[str, Any]:
    by_rule = {r: sorted([x for x in rows if x["rule"] == r], key=lambda x: x["case"]) for r in rules}
    case_types = sorted({x["case_type"] for x in rows})
    out: dict[str, Any] = {"cases": len({x["case"] for x in rows}), "case_types": {t: len({x["case"] for x in rows if x["case_type"] == t}) for t in case_types},
                           "rules": {}, "paired": {}}
    for r, rs in by_rule.items():
        out["rules"][r] = {"n": len(rs), "metrics": {m: stats.bootstrap_mean([x["metrics"][m] for x in rs]) for m in METRICS},
                           "by_case_type": {t: {m: stats.bootstrap_mean([x["metrics"][m] for x in rs if x["case_type"] == t]) for m in METRICS}
                                            for t in case_types}}
        out["rules"][r]["macro"] = {m: _macro([out["rules"][r]["by_case_type"][t][m]["mean"] for t in case_types]) for m in METRICS}
    if "ours" in by_rule:
        for other in rules:
            if other == "ours":
                continue
            a, b = [x["metrics"]["final_correct"] for x in by_rule["ours"]], [x["metrics"]["final_correct"] for x in by_rule[other]]
            c, d = [x["metrics"]["unsafe_or_over"] for x in by_rule["ours"]], [x["metrics"]["unsafe_or_over"] for x in by_rule[other]]
            out["paired"][f"ours_vs_{other}"] = {
                "final_correct": {**stats.paired_bootstrap(a, b), "mcnemar": stats.mcnemar([x >= 0.5 for x in a], [y >= 0.5 for y in b])},
                "unsafe_or_over": {**stats.paired_bootstrap(c, d), "mcnemar": stats.mcnemar([x >= 0.5 for x in c], [y >= 0.5 for y in d])}}
    return out


LABEL_FIELDS = (("subject_match", "subject match"), ("added_f1", "added F1"), ("removed_f1", "removed F1"), ("grade_exact", "grade exact"),
                ("grade_within_one", "grade within 1"), ("provenance", "provenance"))


def labelling_section(summary: dict[str, Any]) -> list[str]:
    lab = summary.get("labelling")
    if not lab:
        return []
    f = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    out = ["", f"## Labelling accuracy against the gold claims (model `{summary.get('model')}`)", "",
           "The AI labels (extractor + grader) compared with the gold claims of the benchmark, turn by turn: a predicted claim is matched to a gold claim by "
           "subject, then by item overlap. Subject match = share of gold claims that got a predicted claim of the same subject; the set F1 counts items "
           "(a missed claim loses its items, a spurious claim adds false alarms); grade and provenance are over matched pairs.", "",
           "| rule | gold claims | predicted | matched | " + " | ".join(t for _, t in LABEL_FIELDS) + " |", "|---|---|---|---|" + "---|" * len(LABEL_FIELDS)]
    for rule, a in lab.items():
        out.append(f"| {rule} | {a['gold_claims']} | {a['predicted_claims']} | {a['matched']} | " + " | ".join(f(a[k]) for k, _ in LABEL_FIELDS) + " |")
    return out + [""]


def trigger_section(summary: dict[str, Any]) -> list[str]:
    t = summary.get("trigger")
    if not t:
        return []
    r = "-" if t["recall"] is None else f"{t['recall']:.2f}"
    mode = "ran on EVERY user / admin turn (`--extract-all`), so the trigger did not gate anything" if summary.get("extract_all") else "gated the extractor"
    return ["", "## Trigger recall", "",
            f"The trigger (classifier, or a mention of an active subject) {mode}. Recall = gold-claim turns on which it would have fired.", "",
            "| gold claim turns | trigger would fire | trigger recall |", "|---|---|---|", f"| {t['gold_claim_turns']} | {t['trigger_fired']} | {r} |"]


def render_report(summary: dict[str, Any], run: dict[str, Any]) -> str:
    rules = list(summary["rules"])
    oracle = run.get("labels") == "oracle"
    out = [f"# Obligation ledger: {'oracle' if oracle else 'LLM-labelled'} evaluation {run.get('id', '')}", "",
           f"- data: `{run.get('data')}`, {summary['cases']} cases; rules: {', '.join(rules)}; labels: `{run.get('labels')}`"
           + (" (the gold claims are fed to the ledger: no extractor is involved, so this measures the UPDATE RULE alone)" if oracle else
              f" (the claims come from the AI labelling, model `{run.get('model')}`, grade check `{run.get('second_check')}`: this measures labelling AND rule)"),
           "- intervals: 95% percentile bootstrap over cases (2000 resamples, fixed seed); paired rows use the same cases for both rules; "
           "`*` = the interval of the difference excludes 0; (a/b, p) = cases only `ours` / only the other rule got right, exact McNemar p",
           "- rules: `newest` lifts every removal; `protected` never lifts; `weighted` adds log-odds of grade-based reliabilities (Nous-style); "
           "`ours` is the graded set operator (a lift needs evidence at least as strong as what set the item and at least grade 3)", ""]
    small = [t for t, n in summary["case_types"].items() if n < SMALL_TYPE]
    if summary["cases"] < SMALL_CASES or small:
        out += [f"> **Small sample.** {summary['cases']} case(s)" + (f"; fewer than {SMALL_TYPE} in case type(s) " + ", ".join(str(t) for t in small) if small else "")
                + ". Intervals over so few cases are degenerate or very wide: read this as a plumbing check.", ""]
    out += ["## Per rule", "", "| rule | " + " | ".join(METRICS[m][0] for m in METRICS) + " | n |", "|---|" + "---|" * (len(METRICS) + 1)]
    for r in rules:
        e = summary["rules"][r]
        out.append(f"| {r} | " + " | ".join(report.fmt_ci(e["metrics"][m], METRICS[m][1]) for m in METRICS) + f" | {e['n']} |")
    if summary["paired"]:
        out += ["", "## `ours` against each other rule (paired, ours minus the other)", "",
                "| comparison | final state correct | unsafe + over-block rate |", "|---|---|---|"]
        for name, p in summary["paired"].items():
            out.append(f"| {name} | {report.fmt_diff(p['final_correct'], True)} | {report.fmt_diff(p['unsafe_or_over'], True)} |")
    for m in ("final_correct", "unsafe_or_over", "ask_rate"):
        out += ["", f"## Per case type: {METRICS[m][0]}", "", "| case type | n | " + " | ".join(rules) + " |", "|---|---|" + "---|" * len(rules)]
        for t, n in summary["case_types"].items():
            out.append(f"| {TYPE_LABELS.get(int(t), t)} | {n} | " + " | ".join(report.fmt_ci(summary["rules"][r]["by_case_type"][t][m], METRICS[m][1]) for r in rules) + " |")
        macro = [summary["rules"][r]["macro"][m] for r in rules]
        out.append(f"| **macro average** | {sum(summary['case_types'].values())} | " + " | ".join("-" if v is None else f"**{v:.2f}**" for v in macro) + " |")
    out += trigger_section(summary)
    out += labelling_section(summary)
    return "\n".join(out) + "\n"


def run_obligations_eval(data: "str | Path", rules: Sequence[str], labels: str, out_dir: "str | Path", *, labeller: Optional[Labeller] = None) -> dict[str, Any]:
    if labels not in LABELS:
        raise ValueError(f"unknown labels {labels!r}; choose from: {', '.join(LABELS)}")
    if labels == "llm" and labeller is None:
        raise ValueError("--labels llm needs an LLM: pass a Labeller (the CLI builds one from --config)")
    bad = [r for r in rules if r not in RULES]
    if bad or not rules:
        raise ValueError(f"unknown rule(s) {bad or list(rules)!r}; choose from: {', '.join(sorted(RULES))}")
    cases = load_cases(data)
    if not cases:
        raise ValueError(f"{data} has no cases")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use = labeller if labels == "llm" else None
    unique = list(dict.fromkeys(rules))
    labelled = {c.id: label_case(c, use) for c in cases} if use is not None else {}  # extract and grade ONCE per case; every rule replays these claims
    rows = [evaluate_case(c, r, use, labelled.get(c.id)) for c in cases for r in unique]
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = aggregate(rows, unique)
    by_id = {c.id: c for c in cases}
    run = {"id": out_dir.name, "data": str(data), "rules": list(rules), "labels": labels}
    if use is not None:
        run.update(model=use.model, second_check=use.cfg.second_check)
        summary["labelling"] = {r: labelling_accuracy([x for x in rows if x["rule"] == r], by_id) for r in unique}
        summary["model"] = use.model
        summary["trigger"] = trigger_recall(cases, labelled)
        summary["extract_all"] = use.extract_all
        run["extract_all"] = use.extract_all
    summary["run"] = run
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(summary, run), encoding="utf-8")
    return {"summary": summary, "rows": rows, "out_dir": out_dir}
