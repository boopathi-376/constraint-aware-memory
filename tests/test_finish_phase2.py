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
