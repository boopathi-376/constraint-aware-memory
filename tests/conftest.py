"""Shared pytest fixtures."""
import pytest


@pytest.fixture(autouse=True)
def _clean_git_tree(monkeypatch):
    """`cmem eval` refuses to run on a dirty git tree. The tests run on a developer's working copy (usually dirty), so they
    see a clean tree unless a test patches `cmem.eval.runner.git_info` itself (tests/test_eval_fixes.py does)."""
    monkeypatch.setattr("cmem.eval.runner.git_info", lambda cwd=None: {"commit": "0" * 40, "dirty": False})
