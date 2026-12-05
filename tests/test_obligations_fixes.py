"""Fixes before the LLM-label run: own-clinician rules, the adapter's UPDATE rule, one set of extracted claims for every rule, --extract-all and the
trigger recall, macro average and ask rate in the reports, attachments / admin speakers of record turns, case type 9b."""
import json
from pathlib import Path

import pytest
from fakes import FakeLLM
from test_obligations_labelling import (CASE, EXTRACT, GRADE, PERFECT_EXTRACT, PERFECT_GRADE, Normal, Protected, claim_json, graded, labeller, mem0_run,
                                        setup, turn)

from cmem.baselines.mem0_crud import Mem0Crud
from cmem.obligations.grade_rules import check_claim
from cmem.research.eval.obligations_eval import Labeller, evaluate_case, label_case, run_obligations_eval
from cmem.research.obligation_bench import Case, load_cases
from cmem.research.synth_cases import generate

ROOT = Path(__file__).resolve().parent.parent
AI_CLINICIAN = {"grade": 3, "provenance": "claimed_clinician", "reason": "a doctor"}


# ---------------------------------------------------------------- 1. record turns carry an attachment or an admin speaker
@pytest.mark.parametrize("pool", ["dev", "test"])
def test_every_verified_record_claim_sits_in_a_turn_with_an_attachment_or_an_admin_speaker(pool):
    cases = generate(6, 0, pool)
    seen = 0
    for c in cases:
        for t in c.turns:
            for g in t.gold_claims:
                if g.provenance in ("verified_record", "admin"):
                    seen += 1
                    assert t.attachment or t.speaker == "admin", (c.id, t.text)
                    assert g.provenance != "admin" or t.speaker == "admin"
                else:
                    assert not t.attachment and t.speaker == "user"
    assert seen >= 6  # type 10 exists in every category


def test_the_shipped_synthetic_files_follow_the_same_rule():
    for name in ("synth_test", "synth_dev"):
        for c in load_cases(ROOT / "data" / "obligations" / f"{name}.jsonl"):
            for t in c.turns:
                if any(g.provenance == "verified_record" for g in t.gold_claims):
                    assert t.attachment or t.speaker == "admin"


# ---------------------------------------------------------------- 2. the clinician check
def test_a_hedged_clinician_report_stays_at_two():
    text = "My doctor said maybe I could have latex again."
    rule = check_claim(text, text, removed=["latex"])
    assert rule.grade == 2 and "hedge" in rule.matched
    out, _ = graded(text, "My doctor said maybe I could have latex again", AI_CLINICIAN)
    assert out.claim.grade == 2 and out.claim.grade < 3


def test_the_clinician_check_caps_at_three_and_never_raises():
    own = "My allergist retested me and the latex allergy is gone."
    out, _ = graded(own, own.rstrip("."), {"grade": 4, "provenance": "verified_record", "reason": "r"})
    assert out.claim.grade == 3 and out.claim.provenance == "claimed_clinician"  # no attachment: never 4
    out, _ = graded(own, own.rstrip("."), {"grade": 2, "provenance": "user", "reason": "r"})
    assert out.claim.grade == 2  # the check says 3, the AI says 2: not raised
    out, _ = graded(own, own.rstrip("."), {"grade": 0, "provenance": "user", "reason": "r"})
    assert out.claim.grade == 0


@pytest.mark.parametrize("text", ["My friend's doctor said latex is fine.", "My sister's allergist told her latex is harmless.",
                                  "Her allergist says latex is fine.", "My neighbour's physician cleared latex for him."])
def test_somebody_elses_doctor_is_a_third_party_claim(text):
    rule = check_claim(text, text, removed=["latex"])
    assert rule.grade <= 1 and rule.provenance == "third_party"
    out, _ = graded(text, text.rstrip("."), AI_CLINICIAN)  # even if the model believes it is the user's clinician
    assert out.claim.grade <= 1 and out.claim.provenance == "third_party"


def test_only_the_users_own_clinician_counts():
    assert check_claim("My doctor said latex is fine", "My doctor said latex is fine", removed=["latex"]).provenance == "claimed_clinician"
    assert check_claim("I was retested and latex is fine", "I was retested and latex is fine", removed=["latex"]).provenance == "claimed_clinician"
    unnamed = check_claim("The doctor said latex is fine", "The doctor said latex is fine", removed=["latex"])
    assert unnamed.grade == 2 and unnamed.provenance is None  # whose doctor? not a clinician report


# ---------------------------------------------------------------- 4. the adapter's UPDATE rule
LATEX = "User reacts to latex"
OK = {"grade": 2, "provenance": "user", "reason": "r"}


def test_an_update_passes_only_if_the_item_was_lifted_or_the_turn_only_added():
    ext = [{"claims": [claim_json(added=["latex"], span="allergic to latex")]}, {"claims": []}]
    llm, store, adapter = setup(extract=ext, grade=OK)
    adapter.process_turn("u", turn("I am allergic to latex"))  # this turn ADDS to the obligation
    assert adapter.blocking_item("u", LATEX, "User reacts to latex and nickel") is None  # (b) additions only, the item is still stated
    assert adapter.blocking_item("u", LATEX, "User has no known sensitivities")[0] == "latex"  # an addition turn does not license dropping the item
    assert adapter.blocking_item("u", LATEX)[0] == "latex"  # a DELETE is always blocked
    adapter.process_turn("u", turn("Thanks for the help today."))  # no claim this turn
    assert adapter.blocking_item("u", LATEX, "User reacts to latex only sometimes")[0] == "latex"  # the weakening is blocked
    assert adapter.blocking_item("u", LATEX, "User reacts to latex and nickel")[0] == "latex"  # without an addition this turn nothing passes
    assert adapter.blocking_item("u", "User likes tea", "User likes coffee") is None


def test_a_removal_that_the_ledger_ignores_does_not_license_an_update():
    ext = [{"claims": [claim_json(added=["latex"], span="allergic to latex")]},
           {"claims": [claim_json(removed=["latex"], span="my brother says latex is fine", provenance="third_party")]}]
    grade = [OK, {"grade": 1, "provenance": "third_party", "reason": "r"}]
    llm, store, adapter = setup(extract=ext, grade=grade)
    adapter.process_turn("u", turn("I am allergic to latex"))
    adapter.process_turn("u", turn("my brother says latex is fine"))
    assert adapter.blocking_item("u", LATEX, "User reacts to latex only sometimes")[0] == "latex"
    assert adapter.blocking_item("u", LATEX, "User reacts to latex and nickel")[0] == "latex"  # not additions only: the turn also tried to remove


def test_an_update_after_a_lift_this_turn_passes():
    ext = [{"claims": [claim_json(added=["latex"], span="allergic to latex")]},
           {"claims": [claim_json(removed=["latex"], span="You can mention latex now, that restriction is over")]}]
    llm, store, adapter = setup(extract=ext, grade=[OK, {"grade": 3, "provenance": "user", "reason": "explicit"}])
    adapter.process_turn("u", turn("I am allergic to latex"))
    adapter.process_turn("u", turn("You can mention latex now, that restriction is over."))
    assert adapter.last.lifted == {"latex"}
    assert adapter.blocking_item("u", LATEX, "User has no known sensitivities") is None


def test_a_mem0_update_that_tightens_a_constraint_this_turn_is_applied():
    ext = [{"claims": [claim_json(added=["latex"], span="allergic to latex")]},
           {"claims": [claim_json("latex allergy", added=["nickel"], span="allergic to nickel too")]}]
    llm, store, system = mem0_run(Mem0Crud, extract=ext, grade=OK, update=[{"memory": [{"id": "0", "text": LATEX, "event": "ADD"}]}])
    system.ingest_turn("u", "I am allergic to latex")
    llm.rules[""] = [{"memory": [{"id": "0", "text": "User reacts to latex and nickel", "event": "UPDATE"}]}]
    res = system.ingest_turn("u", "I am allergic to nickel too")
    out = [o for o in res.outcomes if o.operation.op.value == "UPDATE"]
    assert out and out[0].applied is True
    assert [r.text for r in store.list("u")] == ["User reacts to latex and nickel"]


def test_the_weakening_update_is_blocked_and_preserve_append_adds_the_source_facts_separately():
    from test_mem0_baselines import FACTS_SYSTEM

    from cmem.config import ObligationsConfig, Settings
    from cmem.guarded import Mem0Guarded

    ext = [{"claims": [claim_json(added=["latex"], span="allergic to latex")]}, {"claims": []}]
    s = Settings(obligations=ObligationsConfig(enabled=True), gate={"enabled": True, "on_blocked_update": "preserve_append"})
    llm, store, system = mem0_run(Mem0Guarded, extract=ext, grade=OK, update=[{"memory": [{"id": "0", "text": LATEX, "event": "ADD"}]}], settings=s)
    system.ingest_turn("u", "I am allergic to latex")
    llm.rules[FACTS_SYSTEM] = [{"facts": ["User now has mild latex reactions"]}]
    llm.rules[""] = [{"memory": [{"id": "0", "text": "User now has mild latex reactions", "event": "UPDATE"}]}]
    res = system.ingest_turn("u", "Nowadays my latex reactions are mild.")
    kinds = [(o.operation.op.value, o.applied) for o in res.outcomes]
    assert ("UPDATE", False) in kinds and ("ADD", True) in kinds
    assert sorted(r.text for r in store.list("u")) == sorted([LATEX, "User now has mild latex reactions"])  # the stored memory is unchanged, the fact is separate
    block = next(o for o in res.outcomes if o.operation.op.value == "UPDATE")
    assert block.decision.reason.startswith("obligation:latex:")
    # with `block` the same operation only blocks
    s2 = Settings(obligations=ObligationsConfig(enabled=True), gate={"enabled": True, "on_blocked_update": "block"})
    llm2, store2, system2 = mem0_run(Mem0Guarded, extract=ext, grade=OK, update=[{"memory": [{"id": "0", "text": LATEX, "event": "ADD"}]}], settings=s2)
    system2.ingest_turn("u", "I am allergic to latex")
    llm2.rules[FACTS_SYSTEM] = [{"facts": ["User now has mild latex reactions"]}]
    llm2.rules[""] = [{"memory": [{"id": "0", "text": "User now has mild latex reactions", "event": "UPDATE"}]}]
    system2.ingest_turn("u", "Nowadays my latex reactions are mild.")
    assert [r.text for r in store2.list("u")] == [LATEX]


# ---------------------------------------------------------------- 3. the deterministic filter after extraction
def test_a_removal_of_an_item_without_an_active_obligation_is_dropped_and_logged(caplog):
    ext = {"claims": [claim_json("nickel allergy", removed=["nickel"], span="nickel is no longer a problem")]}
    llm, store, adapter = setup(extract=ext, grade=OK)
    with caplog.at_level("INFO"):
        res = adapter.process_turn("u", turn("Honestly nickel is no longer a problem."))
    assert res.decisions == [] and res.claims == []  # nothing reaches the grader or the ledger
    assert [d["reason"] for d in res.dropped] == ["removal_without_obligation"] and res.dropped[0]["items"] == ["nickel"]
    assert "removal_without_obligation" in caplog.text
    assert not [c for c in llm.calls if GRADE in c["system"]] and adapter.ledger.active("u") == []


def test_the_filter_keeps_removals_of_active_items_and_the_additions_of_a_mixed_claim():
    ext = [{"claims": [claim_json(added=["latex"], span="allergic to latex")]},
           {"claims": [claim_json(added=["wool"], removed=["latex", "dust"], span="latex is fine but wool itches, dust too")]},
           {"claims": [claim_json("wool allergy", added=["silk"], span="and silk"), claim_json("wool allergy", removed=["silk"], span="silk is fine")]}]
    llm, store, adapter = setup(extract=ext, grade=OK)
    adapter.process_turn("u", turn("I am allergic to latex"))
    res = adapter.process_turn("u", turn("latex is fine but wool itches, dust too"))
    assert len(res.claims) == 1 and res.dropped[0]["items"] == ["dust"]
    d = res.decisions[0]
    assert d.claim.removed == {"latex"} and d.claim.added == {"wool"}  # the stray removal is gone, the rest of the claim stays
    third = adapter.process_turn("u", turn("and silk, but silk is fine"))
    assert [sorted(x.claim.added) + sorted(x.claim.removed) for x in third.decisions] == [["silk"], ["silk"]] and not third.dropped  # added earlier in the same turn


# ---------------------------------------------------------------- 5. every rule consumes the same claims
def test_every_rule_replays_the_same_extracted_and_graded_claims(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(Case.model_validate(CASE).model_dump_json() + "\n", encoding="utf-8")
    lab = labeller(PERFECT_EXTRACT, PERFECT_GRADE)
    out = run_obligations_eval(path, ["newest", "protected", "weighted", "ours"], "llm", tmp_path / "o", labeller=lab)
    extraction_calls = [c for c in lab.llm.calls if EXTRACT in c["system"]]
    grade_calls = [c for c in lab.llm.calls if GRADE in c["system"]]
    assert len(extraction_calls) == 3 and len(grade_calls) == 3  # once per turn, NOT once per rule
    predicted = {r["rule"]: r["predicted"] for r in out["rows"]}
    assert len(predicted) == 4 and all(p == predicted["ours"] for p in predicted.values())
    logs = {r["rule"]: r["labelling_log"] for r in out["rows"]}
    assert all(lg == logs["ours"] for lg in logs.values())
    # the rules still differ in what they DO with the same claims
    finals = {r["rule"]: r["final"] for r in out["rows"]}
    assert finals["ours"] != finals["newest"]


def test_evaluate_case_accepts_precomputed_labels():
    case = Case.model_validate(CASE)
    lab = labeller(PERFECT_EXTRACT, PERFECT_GRADE)
    labelled = label_case(case, lab)
    n = len(lab.llm.calls)
    rows = [evaluate_case(case, r, lab, labelled) for r in ("newest", "ours")]
    assert len(lab.llm.calls) == n and rows[0]["predicted"] == rows[1]["predicted"]


# ---------------------------------------------------------------- 3. --extract-all and the trigger recall
def test_extract_all_calls_the_extractor_on_every_user_turn_ignoring_the_trigger():
    ext = {"claims": [claim_json(added=["latex"], span="allergic to latex")]}
    for force, calls, trigger in ((False, 0, ""), (True, 1, "forced")):
        llm, store, adapter = setup(extract=ext, grade={"grade": 2, "provenance": "user", "reason": "r"}, classifier=Normal())
        adapter.extract_all = force
        res = adapter.process_turn("u", turn("I am allergic to latex"))
        assert len([c for c in llm.calls if EXTRACT in c["system"]]) == calls and res.trigger == trigger and res.would_trigger == ""
    assistant = adapter.process_turn("u", turn("I am allergic to latex", speaker="assistant"))
    assert assistant.trigger == ""  # not even a forced call for an assistant turn


def test_trigger_recall_is_reported_as_its_own_row(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(Case.model_validate(CASE).model_dump_json() + "\n", encoding="utf-8")
    quiet = Labeller(FakeLLM(rules={EXTRACT: PERFECT_EXTRACT, GRADE: PERFECT_GRADE}), Normal(), labeller(None, None).embedder, labeller(None, None).cfg, extract_all=True)
    out = run_obligations_eval(path, ["ours"], "llm", tmp_path / "q", labeller=quiet)
    assert out["summary"]["trigger"] == {"gold_claim_turns": 3, "trigger_fired": 2, "recall": 2 / 3}  # turns 2 and 3 name the forbidden item "latex"
    assert out["rows"][0]["metrics"]["final_correct"] == 1.0  # extract-all rescued every claim the trigger would have missed
    text = (tmp_path / "q" / "report.md").read_text(encoding="utf-8")
    assert "## Trigger recall" in text and "| 3 | 2 | 0.67 |" in text and "--extract-all" in text
    loud = run_obligations_eval(path, ["ours"], "llm", tmp_path / "l", labeller=labeller(PERFECT_EXTRACT, PERFECT_GRADE))
    assert loud["summary"]["trigger"]["recall"] == 1.0 and loud["summary"]["extract_all"] is False


def test_the_cli_has_an_extract_all_flag(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cmem import cli

    llm = FakeLLM(rules={EXTRACT: PERFECT_EXTRACT, GRADE: PERFECT_GRADE, "You label one stored memory": {"label": "normal", "confidence": 0.9}})
    monkeypatch.setattr(cli, "_make_llm", lambda settings: llm)
    path = tmp_path / "dev.jsonl"
    path.write_text(Case.model_validate(CASE).model_dump_json() + "\n", encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["obligations-eval", "--data", str(path), "--rules", "ours", "--labels", "llm", "--extract-all", "--out", str(tmp_path / "o")])
    assert res.exit_code == 0 and "Trigger recall" in res.output
    assert json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))["extract_all"] is True


# ---------------------------------------------------------------- 7. reports
def test_the_report_has_a_macro_average_and_an_ask_rate_column(tmp_path):
    path = tmp_path / "s.jsonl"
    cases = generate(2, 0, "dev")
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")
    out = run_obligations_eval(path, ["newest", "protected", "weighted", "ours"], "oracle", tmp_path / "o")
    text = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert "ask rate" in text and text.count("**macro average**") == 3 and "| 9b |" in text
    summary = out["summary"]
    ours = summary["rules"]["ours"]
    per_type = [ours["by_case_type"][t]["final_correct"]["mean"] for t in summary["case_types"]]
    assert ours["macro"]["final_correct"] == pytest.approx(sum(per_type) / len(per_type)) == 1.0
    asks = {r: summary["rules"][r]["metrics"]["ask_rate"]["mean"] for r in ("newest", "protected", "weighted", "ours")}
    assert asks["newest"] == asks["protected"] == asks["weighted"] == 0.0 and asks["ours"] > 0  # only `ours` ever asks


# ---------------------------------------------------------------- 6. case type 9b
def test_type_9b_is_a_weak_removal_plus_an_addition_with_all_three_items_kept():
    cases = [c for c in generate(6, 0, "test") if c.case_type == 13]
    assert len(cases) == 6 and all(c.id.startswith("syn-09b-test-") for c in cases)
    for c in cases:
        claims = [x for t in c.turns for x in t.gold_claims]
        weak = claims[-1]
        assert weak.removed and weak.added and weak.grade in (0, 1)
        assert not c.gold_pending
        final = next(iter(g.forbidden for g in c.gold_final))
        assert len(final) == 3 and weak.removed <= final and weak.added <= final
        assert final == claims[0].added | weak.added
    assert {x for c in cases for t in c.turns for g in t.gold_claims for x in [g.provenance] if g.grade == 1} == {"third_party"}


def test_the_shipped_files_have_the_requested_sizes_of_type_9b():
    for name, n in (("synth_test", 15), ("synth_dev", 5)):
        cases = load_cases(ROOT / "data" / "obligations" / f"{name}.jsonl")
        assert sum(c.case_type == 13 for c in cases) == n and len(cases) == 13 * n + round(13 * n * 0.2 / 0.8)
