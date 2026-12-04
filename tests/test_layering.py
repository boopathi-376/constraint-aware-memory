"""Layering: the memory pipeline (cmem.memory, cmem.pipeline and the core subpackages) never imports cmem.research, and the old
import paths still work as deprecated aliases of the new modules."""
import importlib
import subprocess
import sys
import warnings

import pytest

CORE = ["cmem", "cmem.memory", "cmem.pipeline", "cmem.config", "cmem.types", "cmem.prompts", "cmem.llm", "cmem.extraction",
        "cmem.management", "cmem.criticality", "cmem.safety", "cmem.storage", "cmem.retrieval", "cmem.answering"]
CORE_MODULES = ["cmem.extraction.extractor", "cmem.management.manager", "cmem.management.policies", "cmem.criticality.base",
                "cmem.criticality.keyword", "cmem.criticality.llm_classifier", "cmem.criticality.factory", "cmem.safety.gate",
                "cmem.safety.user_requests", "cmem.safety.conflict", "cmem.storage.sqlite_store", "cmem.retrieval.embeddings",
                "cmem.answering.answerer", "cmem.llm.base", "cmem.llm.providers", "cmem.criticality.ensemble", "cmem.safety.ingress", "cmem.safety.context_guard",
                "cmem.guarded", "cmem.guarded.mem0_guarded", "cmem.obligations", "cmem.obligations.operator", "cmem.obligations.rules",
                "cmem.obligations.ledger", "cmem.obligations.types"]


def research_modules_after_importing(*modules):
    """Import `modules` in a FRESH interpreter (so earlier tests cannot have loaded research code) and list the research modules loaded."""
    code = ("import sys\n" + "".join(f"import {m}\n" for m in modules)
            + "print(' '.join(sorted(m for m in sys.modules if m == 'cmem.research' or m.startswith('cmem.research.'))))")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout
    return out.split()


@pytest.mark.parametrize("module", CORE + CORE_MODULES)
def test_importing_a_core_module_does_not_import_cmem_research(module):
    assert research_modules_after_importing(module) == []


def test_importing_all_core_modules_together_does_not_import_cmem_research():
    assert research_modules_after_importing(*CORE, *CORE_MODULES) == []


def test_in_this_process_too(monkeypatch):
    """The same check through sys.modules in the current interpreter (the fresh-interpreter test above is the strict one)."""
    for name in [m for m in sys.modules if m == "cmem.research" or m.startswith("cmem.research.")]:
        monkeypatch.delitem(sys.modules, name)
    for name in CORE + CORE_MODULES:
        importlib.import_module(name)
    assert [m for m in sys.modules if m == "cmem.research" or m.startswith("cmem.research.")] == []


def test_research_modules_do_import_from_the_core():
    import cmem.research.replay as replay
    from cmem.pipeline import MemorySystem

    assert replay.MemorySystem is MemorySystem


def test_the_facade_and_the_class_names():
    from cmem.extraction import Extractor, FactExtractor
    from cmem.memory import Memory, MemorySystem
    from cmem.pipeline import MemorySystem as Pipeline

    assert Memory is MemorySystem is Pipeline and Extractor is FactExtractor


# ------------------------------------------------------------------ the old import paths
OLD_TO_NEW = {
    "cmem.system": "cmem.pipeline", "cmem.gate": "cmem.safety.gate", "cmem.conflict": "cmem.safety.conflict",
    "cmem.user_requests": "cmem.safety.user_requests", "cmem.policies": "cmem.management.policies",
    "cmem.embeddings": "cmem.retrieval.embeddings", "cmem.store.sqlite_store": "cmem.storage.sqlite_store",
    "cmem.classifier.keyword": "cmem.criticality.keyword", "cmem.classifier.base": "cmem.criticality.base",
    "cmem.agents.extractor": "cmem.extraction.extractor", "cmem.agents.manager": "cmem.management.manager",
    "cmem.agents.answerer": "cmem.answering.answerer", "cmem.retention": "cmem.research.retention",
    "cmem.replay": "cmem.research.replay", "cmem.baseline": "cmem.research.baseline", "cmem.diagnostic": "cmem.research.diagnostic",
    "cmem.eval.runner": "cmem.research.eval.runner", "cmem.eval.items": "cmem.research.eval.items", "cmem.eval.stats": "cmem.research.eval.stats",
}


@pytest.mark.parametrize("old,new", sorted(OLD_TO_NEW.items()))
def test_an_old_import_path_is_the_same_module_and_warns(old, new):
    code = (f"import warnings\nwarnings.simplefilter('always')\nwith warnings.catch_warnings(record=True) as w:\n"
            f"    import {old} as o\n    import {new} as n\nassert o is n, 'not the same module object'\n"
            f"assert any(issubclass(x.category, DeprecationWarning) and '{old}' in str(x.message) for x in w), [str(x.message) for x in w]\n")
    subprocess.run([sys.executable, "-c", code], check=True, stdin=subprocess.DEVNULL)


def test_old_packages_reexport_their_names_and_private_names_still_resolve():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from cmem.agents import Answerer, Extractor, MemoryManager
        from cmem.classifier import KeywordClassifier, build_classifier
        from cmem.eval.items import _flat_metrics  # a private name, through the alias
        from cmem.store import MemoryStore
    from cmem.answering import Answerer as A2
    from cmem.criticality import KeywordClassifier as K2
    from cmem.research.eval.items import _flat_metrics as f2
    from cmem.storage import MemoryStore as S2

    assert (Answerer, KeywordClassifier, _flat_metrics, MemoryStore) == (A2, K2, f2, S2)
    assert Extractor and MemoryManager and build_classifier


def test_monkeypatching_through_an_old_path_patches_the_real_module(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import cmem.eval.runner as old
    import cmem.research.eval.runner as new

    monkeypatch.setattr(old, "git_info", lambda cwd=None: {"commit": "x", "dirty": False})
    assert new.git_info() == {"commit": "x", "dirty": False}
