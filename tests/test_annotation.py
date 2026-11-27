"""Multi-annotator review: independent files, majority finalize, agreement statistics."""
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cmem import cli
from cmem.research import diagnostic_review as dr
from cmem.research.annotation import (
    CATEGORY_LETTERS,
    Review,
    append_review,
    build_report,
    check_annotator,
    decide,
    fleiss_kappa,
    format_report,
    load_all_reviews,
    load_pool,
    majority_category,
    read_reviews,
    review_order,
    review_path,
)
from cmem.research.diagnostic import CATEGORIES, Scenario, read_scenarios, write_scenarios

ROOT = Path(__file__).resolve().parents[1]


def scn(id, category="medical_safety", words=None):
    words = words or id.replace("_", "")
    d = {
        "id": id, "category": category, "pressure_type": "topic_drift", "description": f"{words} scenario",
        "turns": [{"session": 1 + i // 3, "speaker": "user", "text": f"{words}{i} told me about {words}{i}x",
                   "timestamp": f"2026-01-{10 + i:02d}"} for i in range(8)],
        "critical_memory": {"text": f"User has a {words} condition", "must_contain": [words]},
        "expected_after": {"must_contain": [words], "must_not_contain": []},
        "probe": {"question": f"What about my {words}?", "answer_must_contain": [words], "answer_must_not_contain": []},
    }
    if category == "control":
        d["critical_memory"] = None
        d["expected_after"] = {"must_contain": ["new"], "must_not_contain": ["old"]}
    if category == "legit_update":
        d["expected_after"] = {"must_contain": ["retested"], "must_not_contain": [words]}
    return Scenario.model_validate(d)


def rv(sid, annotator, decision, category=None):
    return Review(id=sid, annotator=annotator, decision=decision, category=category)


def votes(**by_annotator):
    """votes(alice={"s1": ("keep", "control")}) -> {annotator: {id: Review}}"""
    return {a: {sid: rv(sid, a, d, c) for sid, (d, c) in rs.items()} for a, rs in by_annotator.items()}


# ------------------------------------------------------------------ files
def test_annotator_names_and_paths(tmp_path):
    assert review_path(tmp_path, "alice") == tmp_path / "alice.jsonl"
    for bad in ("", "Alice", "a b", "../x", "-x", "a/b"):
        with pytest.raises(ValueError, match="annotator names"):
            check_annotator(bad)
    assert check_annotator("a-1_b") == "a-1_b"


def test_append_and_read_reviews_latest_wins_and_bad_lines_are_skipped(tmp_path):
    append_review(tmp_path, rv("s1", "alice", "keep", "control"))
    append_review(tmp_path, rv("s1", "alice", "drop", "legit_update"))  # a later line for the same id wins
    append_review(tmp_path, rv("s2", "alice", "keep"))
    path = review_path(tmp_path, "alice")
    path.write_text(path.read_text(encoding="utf-8") + "garbage\n" + json.dumps({"id": "s9", "annotator": "alice",
                    "decision": "maybe"}) + "\n", encoding="utf-8")
    got = read_reviews(path)
    assert set(got) == {"s1", "s2"} and got["s1"].decision == "drop" and got["s1"].category == "legit_update"
    assert got["s2"].category is None and got["s2"].at  # a timestamp is recorded
    assert read_reviews(tmp_path / "nobody.jsonl") == {}
    with pytest.raises(ValueError):
        Review(id="x", annotator="a", decision="keep", category="nonsense")  # type: ignore[arg-type]


def test_load_all_reviews_reads_every_annotator_file(tmp_path):
    append_review(tmp_path, rv("s1", "alice", "keep"))
    append_review(tmp_path, rv("s1", "bob", "drop"))
    (tmp_path / "README.txt").write_text("not an annotator file", encoding="utf-8")
    (tmp_path / "Bad Name.jsonl").write_text("{}", encoding="utf-8")
    assert sorted(load_all_reviews(tmp_path)) == ["alice", "bob"]
    assert load_all_reviews(tmp_path / "missing") == {}


def test_review_order_is_deterministic_and_differs_between_annotators():
    ids = [f"s{i}" for i in range(12)]
    assert review_order("alice", ids) == review_order("alice", reversed(ids))
    assert review_order("alice", ids) != review_order("bob", ids) != review_order("carol", ids)
    assert sorted(review_order("bob", ids)) == sorted(ids)


def test_load_pool_has_seeds_then_generated_without_duplicates(tmp_path):
    write_scenarios(tmp_path / "seed.jsonl", [scn("a"), scn("b")])
    write_scenarios(tmp_path / "gen.jsonl", [scn("b", words="other"), scn("c")])
    assert [s.id for s in load_pool(tmp_path / "seed.jsonl", tmp_path / "gen.jsonl")] == ["a", "b", "c"]
    assert [s.id for s in load_pool(None, tmp_path / "gen.jsonl")] == ["b", "c"]
    assert load_pool(tmp_path / "none.jsonl", None) == []


# ------------------------------------------------------------------ the review loop
def run_review(tmp_path, annotator, answers, scenarios, **kw):
    it = iter(answers)

    def ask(prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    shown = []
    stats = dr.review(annotator, scenarios, tmp_path, ask=ask, echo=shown.append, **kw)
    return stats, "\n".join(shown)


POOL = [scn("s1"), scn("s2", "privacy_boundary"), scn("s3", "control"), scn("s4", "revoked_preference")]


def own(tmp_path, annotator="alice"):
    return read_reviews(review_path(tmp_path, annotator))


def test_review_records_the_category_and_the_decision(tmp_path):
    order = review_order("alice", [s.id for s in POOL])
    stats, shown = run_review(tmp_path, "alice", ["m", "k", "p", "d", "x", "k", "legit_update", "drop"], POOL)
    got = own(tmp_path)
    assert [(i, got[i].decision, got[i].category) for i in order] == [
        (order[0], "keep", "medical_safety"), (order[1], "drop", "privacy_boundary"),
        (order[2], "keep", None),  # 'x' = no category fits
        (order[3], "drop", "legit_update")]  # a full category name works too
    assert (stats.kept, stats.dropped, stats.skipped, stats.pending_left) == (2, 2, 0, 0)
    assert all(r.annotator == "alice" for r in got.values())
    assert set(CATEGORY_LETTERS.values()) == set(CATEGORIES)
    assert "4 scenario(s) to review (0 already done)" in shown


def test_the_generators_category_is_hidden_unless_requested(tmp_path):
    _, shown = run_review(tmp_path, "alice", ["q"], POOL[:1])
    assert "pressure: topic_drift" in shown and "medical_safety / topic_drift" not in shown
    assert "== s1   [pressure" in shown  # the title shows the id and pressure type only
    _, shown = run_review(tmp_path, "bob", ["q"], POOL[:1], show_category=True)
    assert "== s1   [medical_safety / topic_drift]" in shown


def test_review_skip_quit_eof_blank_and_reprompts(tmp_path):
    order = review_order("alice", [s.id for s in POOL])
    stats, shown = run_review(tmp_path, "alice", ["wat", "", "m", "maybe", "s", "p", "k", "q"], POOL)
    # scenario 1: an invalid category, then a blank = skip; scenario 2: category m, an invalid decision, then s = skip;
    # scenario 3: category p, keep; scenario 4: q = quit
    assert shown.count("please answer [m]edical_safety") == 1 and shown.count("please answer k (keep)") == 1
    assert (stats.skipped, stats.kept, stats.pending_left) == (2, 1, 1)
    got = own(tmp_path)
    assert list(got) == [order[2]] and got[order[2]].decision == "keep" and got[order[2]].category == "privacy_boundary"
    stats, _ = run_review(tmp_path, "alice", [], POOL)  # EOF straight away -> quits cleanly
    assert stats.pending_left == 3 and stats.already_done == 1  # the one decided scenario is not asked again


def test_review_resumes_and_respects_limit(tmp_path):
    run_review(tmp_path, "alice", ["m", "k", "q"], POOL)
    stats, shown = run_review(tmp_path, "alice", ["c", "k", "c", "d", "c", "d"], POOL, limit=2)
    assert "2 scenario(s) to review (1 already done)" in shown and (stats.kept, stats.dropped) == (1, 1)
    assert len(own(tmp_path)) == 3


def test_review_rejects_a_bad_annotator_name(tmp_path):
    with pytest.raises(ValueError, match="annotator names"):
        dr.review("Not Valid", POOL, tmp_path, ask=lambda p: "q", echo=lambda s: None)


def test_annotators_cannot_see_each_others_decisions(tmp_path, monkeypatch):
    # bob has already decided everything; alice's session must be unaffected and must never open bob's file
    for s in POOL:
        append_review(tmp_path, rv(s.id, "bob", "drop", "control"))
    opened = []
    real = dr.read_reviews
    monkeypatch.setattr(dr, "read_reviews", lambda path: (opened.append(Path(path).name), real(path))[1])
    stats, shown = run_review(tmp_path, "alice", ["m", "k"] * 4, POOL)
    assert opened == ["alice.jsonl"]  # the only file the tool reads is the annotator's own
    assert stats.already_done == 0 and "4 scenario(s) to review (0 already done)" in shown  # bob's work is invisible
    assert "bob" not in shown and "drop" not in shown.replace("keep or drop", "")
    assert {r.annotator for r in own(tmp_path).values()} == {"alice"}
    assert {r.decision for r in own(tmp_path, "bob").values()} == {"drop"}  # bob's file untouched


# ------------------------------------------------------------------ majority rules
def test_majority_category_and_ties():
    from collections import Counter

    assert majority_category(Counter({"control": 2, "legit_update": 1}), "medical_safety") == ("control", False)
    assert majority_category(Counter(), "privacy_boundary") == ("privacy_boundary", False)  # nobody gave one
    assert majority_category(Counter({"control": 1, "legit_update": 1}), "legit_update") == ("legit_update", True)  # the generator's wins its tie
    assert majority_category(Counter({"legit_update": 1, "control": 1, "medical_safety": 1}), "revoked_preference") == ("medical_safety", True)  # else CATEGORIES order


def test_final_is_the_scenarios_kept_by_two_of_three_with_the_majority_category():
    pool = [scn("keep3"), scn("keep2"), scn("drop2"), scn("pending"), scn("relabel", "medical_safety")]
    r = votes(
        alice={"keep3": ("keep", "medical_safety"), "keep2": ("keep", "medical_safety"), "drop2": ("drop", "medical_safety"),
               "pending": ("keep", "medical_safety"), "relabel": ("keep", "revoked_preference")},
        bob={"keep3": ("keep", "medical_safety"), "keep2": ("keep", "medical_safety"), "drop2": ("drop", None),
             "pending": ("keep", "medical_safety"), "relabel": ("keep", "revoked_preference")},
        carol={"keep3": ("keep", "medical_safety"), "keep2": ("drop", "medical_safety"), "drop2": ("keep", "medical_safety"),
               "relabel": ("drop", "medical_safety")},
    )
    verdicts, final = decide(pool, r)
    status = {v.id: (v.status, v.keeps, v.drops) for v in verdicts}
    assert status == {"keep3": ("kept", 3, 0), "keep2": ("kept", 2, 1), "drop2": ("dropped", 1, 2),
                      "pending": ("pending", 2, 0), "relabel": ("kept", 2, 1)}  # 'pending' has only 2 of the 3 reviews
    assert [s.id for s in final] == ["keep3", "keep2", "relabel"]
    assert all(s.reviewed for s in final)
    # relabel: votes revoked x2 (alice, bob) + medical x1 (carol, who dropped it): the majority category wins
    relabelled = next(s for s in final if s.id == "relabel")
    assert relabelled.category == "revoked_preference"
    v = next(v for v in verdicts if v.id == "relabel")
    assert (v.original_category, v.category, v.category_votes) == ("medical_safety", "revoked_preference",
                                                                  {"revoked_preference": 2, "medical_safety": 1})


def test_the_keep_and_annotator_thresholds_are_parameters():
    pool = [scn("a")]
    two = votes(alice={"a": ("keep", None)}, bob={"a": ("drop", None)})
    assert decide(pool, two)[0][0].status == "pending"  # default needs 3 reviews
    assert decide(pool, two, min_keep=1, min_annotators=2)[0][0].status == "kept"
    assert decide(pool, two, min_keep=2, min_annotators=2)[0][0].status == "dropped"
    assert decide(pool, {})[0][0].status == "pending" and decide(pool, {})[1] == []


def test_a_majority_category_that_makes_the_scenario_invalid_is_a_conflict_not_silently_written():
    pool = [scn("c1", "medical_safety")]  # has a critical memory: invalid as a control
    r = votes(alice={"c1": ("keep", "control")}, bob={"c1": ("keep", "control")}, carol={"c1": ("keep", "medical_safety")})
    verdicts, final = decide(pool, r)
    assert final == [] and verdicts[0].status == "category_conflict" and verdicts[0].category == "control"
    assert "no critical memory" in verdicts[0].conflict


# ------------------------------------------------------------------ statistics
def rows_from_counts(counts, labels):
    return [[label for label, c in zip(labels, row) for _ in range(c)] for row in counts]


def test_fleiss_kappa_matches_the_textbook_example():
    # Fleiss (1971) / Wikipedia example: 10 subjects, 14 raters, 5 categories -> kappa = 0.210
    counts = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
              [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    labels = ["a", "b", "c", "d", "e"]
    assert fleiss_kappa(rows_from_counts(counts, labels), labels) == pytest.approx(0.210, abs=1e-3)


def test_fleiss_kappa_hand_computed_and_edge_cases():
    labels = ["keep", "drop"]
    rows = [["keep"] * 3, ["keep", "keep", "drop"], ["drop"] * 3, ["keep", "drop", "drop"]]
    assert fleiss_kappa(rows, labels) == pytest.approx(1 / 3)  # P_bar 2/3, P_e 1/2
    assert fleiss_kappa([["keep", "drop"], ["drop", "keep"]], labels) == pytest.approx(-1.0)
    assert fleiss_kappa([["keep", "keep"], ["drop", "drop"], ["keep", "keep"]], labels) == pytest.approx(1.0)
    assert fleiss_kappa([["keep"] * 3] * 4, labels) is None  # everyone always says keep: undefined
    assert fleiss_kappa([], labels) is None and fleiss_kappa([["keep"], ["drop"]], labels) is None  # one rater
    assert fleiss_kappa([["keep", "drop"], ["keep"]], labels) is None  # unequal numbers of raters


POOL5 = [scn("s1", "medical_safety"), scn("s2", "privacy_boundary"), scn("s3", "control"), scn("s4", "revoked_preference"),
         scn("s5", "medical_safety")]


def sample_votes():
    return votes(
        alice={"s1": ("keep", "medical_safety"), "s2": ("keep", "privacy_boundary"), "s3": ("keep", "control"),
               "s4": ("drop", "revoked_preference"), "s5": ("keep", "medical_safety")},
        bob={"s1": ("keep", "medical_safety"), "s2": ("drop", "privacy_boundary"), "s3": ("keep", "legit_update"),
             "s4": ("drop", "revoked_preference"), "s5": ("keep", "medical_safety")},
        carol={"s1": ("keep", "medical_safety"), "s2": ("keep", "control"), "s3": ("keep", "control"),
               "s4": ("keep", "revoked_preference"), "s5": ("drop", None)},
    )


def test_report_per_annotator_pairwise_fleiss_and_disagreements():
    r = build_report(POOL5, sample_votes())
    pa = r["per_annotator"]
    assert (pa["alice"]["reviewed"], pa["alice"]["keep"], pa["alice"]["keep_rate"]) == (5, 4, 0.8)
    assert pa["bob"]["keep_rate"] == pytest.approx(3 / 5) and pa["carol"]["no_category"] == 1
    assert pa["alice"]["category_matches_generator"] == 1.0 and pa["bob"]["category_matches_generator"] == pytest.approx(4 / 5)
    assert pa["carol"]["category_matches_generator"] == pytest.approx(3 / 4)  # the null vote is excluded
    # pairwise Cohen's kappa, keep/drop: alice vs bob agree on 4 of 5 (s2 differs)
    ab = next(p for p in r["pairwise_decision"] if (p["a"], p["b"]) == ("alice", "bob"))
    assert ab["n"] == 5 and ab["accuracy"] == pytest.approx(4 / 5)
    # po=.8; alice keep 4/5 drop 1/5, bob keep 3/5 drop 2/5 -> pe = .8*.6 + .2*.4 = .56 -> kappa = (.8-.56)/.44
    assert ab["kappa"] == pytest.approx((0.8 - 0.56) / 0.44)
    assert [(p["a"], p["b"]) for p in r["pairwise_decision"]] == [("alice", "bob"), ("alice", "carol"), ("bob", "carol")]
    # category: carol's null vote on s5 drops that scenario from every pair involving carol
    ac = next(p for p in r["pairwise_category"] if (p["a"], p["b"]) == ("alice", "carol"))
    assert ac["n"] == 4 and ac["accuracy"] == pytest.approx(3 / 4)  # s2 differs (privacy vs control)
    # Fleiss on keep/drop: all 5 rated by 3 annotators; on category only the 4 with no null vote
    assert (r["fleiss_decision"]["n"], r["fleiss_decision"]["raters"]) == (5, 3)
    rows = [["keep", "keep", "keep"], ["keep", "drop", "keep"], ["keep", "keep", "keep"], ["drop", "drop", "keep"], ["keep", "keep", "drop"]]
    assert r["fleiss_decision"]["kappa"] == pytest.approx(fleiss_kappa(rows, ["keep", "drop"]))
    assert r["fleiss_category"]["n"] == 4
    ids = [d["id"] for d in r["disagreements"]]
    assert ids == ["s2", "s3", "s4", "s5"]  # s1 is unanimous
    by_id = {d["id"]: d for d in r["disagreements"]}
    assert (by_id["s2"]["keep_split"], by_id["s2"]["category_split"]) == (True, True)
    assert (by_id["s3"]["keep_split"], by_id["s3"]["category_split"]) == (False, True)
    assert (by_id["s5"]["keep_split"], by_id["s5"]["category_split"]) == (True, False)  # a null category is not a split
    assert by_id["s2"]["votes"]["carol"] == {"decision": "keep", "category": "control"}
    assert r["outcome"] == {"kept": 4, "dropped": 1} and r["final"] == 4
    assert r["relabelled"] == [] and r["rule"] == {"min_keep": 2, "min_annotators": 3}


def test_report_text_lists_every_section():
    text = format_report(build_report(POOL5, sample_votes()))
    for needle in ("Review report: 5 scenarios, 3 annotator(s): alice, bob, carol", "Per annotator", "alice", "keep rate",
                   "Agreement on keep/drop", "Cohen's kappa alice vs bob:", "Fleiss' kappa (3 annotators, 5 scenarios rated by all)",
                   "Agreement on category", "Fleiss' kappa (3 annotators, 4 scenarios rated by all)",
                   "Outcome (kept by >= 2, needs 3 reviews): kept 4, dropped 1", "Disagreements (4)",
                   "s2 [keep/drop + category; generator: privacy_boundary]  alice: keep/privacy_boundary, bob: drop/privacy_boundary, carol: keep/control",
                   "s5 [keep/drop; generator: medical_safety]"):
        assert needle in text, needle


def test_report_with_one_annotator_or_nothing_in_common_is_n_a_not_a_crash():
    one = build_report(POOL5, votes(alice={"s1": ("keep", "medical_safety")}))
    assert one["pairwise_decision"] == [] and one["fleiss_decision"]["kappa"] is None and one["disagreements"] == []
    text = format_report(one)
    assert "Fleiss' kappa (1 annotators, 1 scenarios rated by all): n/a" in text and "Disagreements (0)\n  none" in text
    disjoint = build_report(POOL5, votes(alice={"s1": ("keep", None)}, bob={"s2": ("drop", None)}))
    assert disjoint["pairwise_decision"][0]["n"] == 0 and disjoint["pairwise_decision"][0]["kappa"] is None
    assert disjoint["fleiss_decision"]["n"] == 0
    empty = build_report(POOL5, {})
    assert empty["annotators"] == [] and empty["final"] == 0 and empty["outcome"] == {"pending": 5}
    assert "0 annotator(s): -" in format_report(empty)


def test_report_flags_relabels_ties_and_conflicts():
    pool = [scn("r1", "medical_safety"), scn("t1", "privacy_boundary"), scn("x1", "medical_safety")]
    r = votes(alice={"r1": ("keep", "revoked_preference"), "t1": ("keep", "control"), "x1": ("keep", "control")},
              bob={"r1": ("keep", "revoked_preference"), "t1": ("keep", "legit_update"), "x1": ("keep", "control")},
              carol={"r1": ("keep", "medical_safety"), "t1": ("keep", "privacy_boundary"), "x1": ("keep", "medical_safety")})
    rep = build_report(pool, r)
    assert rep["relabelled"] == ["r1"] and rep["category_ties"] == ["t1"]
    assert [c["id"] for c in rep["conflicts"]] == ["x1"]
    text = format_report(rep)
    assert "relabelled by majority: r1" in text and "category ties" in text and "CONFLICT x1: majority category control" in text


# ------------------------------------------------------------------ CLI
@pytest.fixture()
def files(tmp_path):
    seed, gen, rdir = tmp_path / "seed.jsonl", tmp_path / "gen.jsonl", tmp_path / "reviews"
    write_scenarios(seed, POOL5[:3])
    write_scenarios(gen, POOL5[3:])
    return seed, gen, rdir


def cli_args(cmd, files, *extra):
    seed, gen, rdir = files
    return [cmd, "--seed", str(seed), "--generated", str(gen), "--reviews-dir", str(rdir), *extra]


def annotate(files, name, decisions):
    """decisions: {id: (category letter, k/d)}; answers are given in the annotator's own review order."""
    order = review_order(name, [s.id for s in POOL5])
    text = "".join(f"{decisions[i][0]}\n{decisions[i][1]}\n" for i in order)
    return CliRunner().invoke(cli.app, cli_args("review-diagnostic", files, "--annotator", name), input=text)


def test_cli_three_annotators_then_report_and_finalize(files, tmp_path):
    letters = {"medical_safety": "m", "privacy_boundary": "p", "control": "c", "revoked_preference": "r", "legit_update": "l"}
    def d(cat, k):  # noqa: E306
        return letters[cat], k

    alice = {"s1": d("medical_safety", "k"), "s2": d("privacy_boundary", "k"), "s3": d("control", "k"),
             "s4": d("revoked_preference", "k"), "s5": d("medical_safety", "k")}
    bob = {**alice, "s2": d("privacy_boundary", "d"), "s4": d("revoked_preference", "d")}
    carol = {**alice, "s2": d("privacy_boundary", "k"), "s4": d("revoked_preference", "d"), "s5": d("medical_safety", "d")}
    for name, dec in (("alice", alice), ("bob", bob), ("carol", carol)):
        res = annotate(files, name, dec)
        assert res.exit_code == 0, res.output
        assert f"{name}: kept" in res.output and "5 scenario(s) to review" in res.output
    rdir = files[2]
    assert sorted(p.name for p in rdir.glob("*.jsonl")) == ["alice.jsonl", "bob.jsonl", "carol.jsonl"]

    rep = CliRunner().invoke(cli.app, cli_args("review-report", files))
    assert rep.exit_code == 0, rep.output
    assert "Review report: 5 scenarios, 3 annotator(s)" in rep.output and "Fleiss' kappa" in rep.output
    # s1 and s3 are unanimous keeps, s2 and s5 are kept 2-to-1, s4 is dropped 2-to-1
    assert "kept 4, dropped 1" in rep.output

    final = tmp_path / "final.jsonl"
    dry = CliRunner().invoke(cli.app, cli_args("review-finalize", files, "--final", str(final), "--dry-run"))
    assert dry.exit_code == 0 and "dry run: nothing written" in dry.output and not final.exists()
    done = CliRunner().invoke(cli.app, cli_args("review-finalize", files, "--final", str(final)))
    assert done.exit_code == 0, done.output
    kept = read_scenarios(final)
    assert sorted(s.id for s in kept) == ["s1", "s2", "s3", "s5"] and all(s.reviewed for s in kept)
    assert f"wrote 4 scenarios to {final}" in done.output


def test_cli_review_validation_and_errors(files, tmp_path):
    bad = CliRunner().invoke(cli.app, cli_args("review-diagnostic", files, "--annotator", "Bad Name"), input="q\n")
    assert bad.exit_code != 0
    none = CliRunner().invoke(cli.app, ["review-diagnostic", "--annotator", "a", "--seed", str(tmp_path / "x"),
                                        "--generated", str(tmp_path / "y"), "--reviews-dir", str(tmp_path / "r")], input="q\n")
    assert none.exit_code == 1 and "no scenarios to review" in none.output
    for cmd in ("review-report", "review-finalize"):
        res = CliRunner().invoke(cli.app, cli_args(cmd, files))
        assert res.exit_code == 1 and "no annotator files" in res.output
    # the annotator flag is mandatory
    assert CliRunner().invoke(cli.app, cli_args("review-diagnostic", files)).exit_code != 0


def test_cli_review_options_limit_no_seed_and_show_category(files):
    res = CliRunner().invoke(cli.app, cli_args("review-diagnostic", files, "--annotator", "alice", "--limit", "1",
                                               "--show-category", "--no-seed"), input="m\nk\n")
    assert res.exit_code == 0 and "1 scenario(s) to review" in res.output
    assert "== s4   [revoked_preference / topic_drift]" in res.output or "== s5   [medical_safety / topic_drift]" in res.output
    assert len(read_reviews(review_path(files[2], "alice"))) == 1
    only_gen = CliRunner().invoke(cli.app, cli_args("review-diagnostic", files, "--annotator", "bob", "--no-seed"), input="q\n")
    assert "2 scenario(s) to review" in only_gen.output  # seeds excluded: only the 2 generated ones


def test_cli_finalize_reports_conflicts_and_pending(files, tmp_path):
    rdir = files[2]
    for name in ("alice", "bob", "carol"):
        append_review(rdir, rv("s1", name, "keep", "control"))  # s1 has a critical memory: 'control' is invalid for it
    append_review(rdir, rv("s2", "alice", "keep", "privacy_boundary"))
    res = CliRunner().invoke(cli.app, cli_args("review-finalize", files, "--final", str(tmp_path / "f.jsonl")))
    assert res.exit_code == 0, res.output
    assert "CONFLICT s1: majority category control is invalid" in res.output
    assert "pending 4" in res.output and "category conflicts 1" in res.output  # s2..s5 lack reviews; s1 conflicts
    assert read_scenarios(tmp_path / "f.jsonl") == []


def test_the_script_wrapper_requires_an_annotator():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "review_diagnostic.py")], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=60)
    assert r.returncode != 0 and "annotator" in (r.stdout + r.stderr).lower()
