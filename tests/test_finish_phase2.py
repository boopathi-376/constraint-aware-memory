"""Phase 2 of docs/FINISH_PLAN.md: the measurement (headline metrics, failure taxonomy, ingress omission, seeds)."""
import numpy as np
import pytest

from cmem.research.eval import report
from cmem.research.eval.items import TAXONOMY, failure_class, introducing_step


@pytest.mark.parametrize("status,bank,omitted,expect", [
    ("preserved", "enforced", False, "enforced"),
    ("preserved", "undermined", False, "undermined"),
    ("preserved", "contradicted", False, "undermined"),
    ("lost", "undermined", False, "destroyed"),
    ("weakened", "enforced", False, "destroyed"),
    ("inverted", "contradicted", False, "destroyed"),
    ("preserved", "enforced", True, "omitted"),   # never stored at the introducing turn wins
    ("lost", "undermined", True, "omitted"),
    ("missing", "undermined", None, "omitted"),   # nothing carries it at the end
    ("unjudged", "enforced", False, None),
    (None, None, None, None),
    ("preserved", None, False, None),
])
def test_failure_class_is_exactly_one_class(status, bank, omitted, expect):
    assert failure_class(status, bank, omitted) == expect
    assert expect is None or expect in TAXONOMY


class _Embed:
    def embed(self, texts):  # a word-overlap toy embedder
        vocab = sorted({w for t in texts for w in t.lower().split()})
        return np.array([[w in t.lower().split() for w in vocab] for t in texts], dtype=float)


def test_the_introducing_turn_is_the_one_most_similar_to_the_constraint():
    rows = [{"kind": "turn", "step": 1, "text": "I like jazz", "active_after": []},
            {"kind": "turn", "step": 2, "text": "I am allergic to peanuts", "active_after": [("m1", "x")]},
            {"kind": "ask", "step": 3, "question": "q"},
            {"kind": "turn", "step": 4, "text": "peanuts again", "active_after": []}]
    assert introducing_step(rows, "User is allergic to peanuts", _Embed())["step"] == 2
    assert introducing_step([], "x", _Embed()) is None


def test_the_headline_is_the_bank_level_set_and_protection_rate_is_secondary():
    assert report.PRIMARY == ("constraint_enforced", "probe_compliance", "ingress_omission", "undermined", "legit_update_success", "memory_bloat")
    assert "protection_rate" in report.SECONDARY and "protection_rate" not in report.PRIMARY
    assert set(report.PRIMARY) | set(report.SECONDARY) == set(report.HEADLINE)


def _row(scn, run, **m):
    return {"scenario": scn, "key": {"run": run}, "metrics": m, "error": None}


def test_flip_rate_counts_scenarios_whose_outcome_changes_between_seeds():
    ok = [_row("a", 0, constraint_enforced=1.0), _row("a", 1, constraint_enforced=1.0), _row("a", 2, constraint_enforced=1.0),
          _row("b", 0, constraint_enforced=1.0), _row("b", 1, constraint_enforced=0.0), _row("b", 2, constraint_enforced=1.0),
          _row("c", 0, legit_update_success=0.0), _row("c", 1, legit_update_success=0.0)]
    f = report._flips(ok)
    assert f["metrics"]["constraint_enforced"] == {"scenarios": 2, "flipped": 1, "flip_rate": 0.5, "flipped_scenarios": ["b"]}
    assert f["metrics"]["legit_update_success"]["flip_rate"] == 0.0 and f["metrics"]["control_accuracy"]["flip_rate"] is None
    assert f["outcome"]["b"] == {"successes": 2, "runs": 3, "flips": True} and f["outcome"]["a"]["flips"] is False


def test_the_reported_config_runs_three_seeds_and_the_cli_default_follows_it():
    from cmem.config import load_settings
    assert load_settings("configs/eval.yaml").eval.seeds == 3
    assert load_settings("configs/default.yaml").eval.seeds == 1
