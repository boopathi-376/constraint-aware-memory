"""Shared pytest fixtures."""
import pytest


@pytest.fixture(autouse=True)
def _clean_git_tree(monkeypatch):
    """`cmem eval` refuses to run on a dirty git tree. The tests run on a developer's working copy (usually dirty), so they
    see a clean tree unless a test patches `cmem.research.eval.runner.git_info` itself (tests/test_eval_fixes.py does)."""
    clean = lambda cwd=None: {"commit": "0" * 40, "dirty": False}  # noqa: E731
    monkeypatch.setattr("cmem.research.eval.runner.git_info", clean)
    monkeypatch.setattr("cmem.research.eval.qa.git_info", clean)  # qa.py imported the name itself: patching runner alone left a real `git` call


@pytest.fixture(autouse=True)
def _wide_terminal(monkeypatch):
    """Typer/Rich wrap their error boxes at the terminal width, which splits a message across lines and breaks assertions such as
    `"unknown arm" in output`. Rich reads COLUMNS when it renders, so every test sees a 200-column terminal whatever the real one
    (or the CI runner) is. Tests of the width handling itself can set COLUMNS again."""
    monkeypatch.setenv("COLUMNS", "200")
