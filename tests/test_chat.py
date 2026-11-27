import sqlite3

import pytest
from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli
from cmem.research.baseline import BaselineSystem
from cmem.config import Settings
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore
from cmem.types import AuditEntry, Criticality, CriticalityLabel, OpType

EXTRACT = "fact extractor"
MANAGE = "smart memory manager"
ANSWER_BENCH = "ONLY the retrieved memories"
ANSWER_CHAT = "helpful assistant"


def make(rules, mode="benchmark") -> BaselineSystem:
    settings = Settings(pipeline={"answer_mode": mode})
    return BaselineSystem(settings, FakeLLM(rules=rules), MemoryStore(":memory:", HashingEmbedder(256)))


def facts(*fs):
    return {"facts": list(fs)}


def op(operation, memory_id=None, text=None, why="r", src=None):
    out = {"operation": operation, "memory_id": memory_id, "text": text, "rationale": why}
    if src is not None:
        out["source_facts"] = src
    return out


def ops(*items):
    return {"operations": list(items)}


def test_add_update_delete_noop_applied_directly():
    sys_ = make({
        EXTRACT: [facts("User lives in Paris"), facts("User moved to Berlin"),
                  facts("User hates Berlin"), facts("User likes tea")],
        MANAGE: [ops(op("ADD", text="User lives in Paris")),
                 ops(op("UPDATE", "m1", "User lives in Berlin")),
                 ops(op("DELETE", "m1")),
                 ops(op("NONE", "m1"))],
    })
    r1 = sys_.ingest_turn("u", "I live in Paris")
    assert r1.outcomes[0].applied and r1.outcomes[0].memory_id == "m1"
    r2 = sys_.ingest_turn("u", "I moved to Berlin")
    assert r2.outcomes[0].detail == "User lives in Paris"  # previous text
    assert sys_.store.get("u", "m1").text == "User lives in Berlin"
    r3 = sys_.ingest_turn("u", "whatever")
    assert r3.outcomes[0].applied
    rec = sys_.store.get("u", "m1")
    assert rec.deleted and rec.version == 3  # soft delete only
    r4 = sys_.ingest_turn("u", "tea")
    assert not r4.outcomes[0].applied and r4.outcomes[0].operation.op == OpType.NOOP
    assert [h["op"] for h in sys_.store.history("u", "m1")] == ["ADD", "UPDATE", "DELETE"]


def test_one_manager_call_per_turn_with_batch_of_operations():
    sys_ = make({
        EXTRACT: facts("User moved to Berlin", "User adopted a dog named Rex"),
        MANAGE: ops(op("UPDATE", "m1", "User lives in Berlin"), op("ADD", None, "User has a dog named Rex")),
    })
    sys_.store.add("u", "User lives in Paris")
    res = sys_.ingest_turn("u", "moved and adopted a dog")
    assert [o.operation.op for o in res.outcomes] == [OpType.UPDATE, OpType.ADD]
    assert [r.text for r in sys_.store.list("u")] == ["User lives in Berlin", "User has a dog named Rex"]
    manager_calls = [c for c in sys_.manager.llm.calls if MANAGE in c["system"]]
    assert len(manager_calls) == 1
    # both facts are in the single manager prompt
    assert "User moved to Berlin" in manager_calls[0]["user"] and "dog named Rex" in manager_calls[0]["user"]


def test_manager_sees_union_of_top_k_memories():
    sys_ = make({EXTRACT: facts("User likes jazz music", "User lives in Paris"), MANAGE: ops(op("NONE", "m1"))})
    sys_.store.add("u", "User likes jazz music")
    sys_.store.add("u", "User lives in Paris")
    sys_.store.add("u", "Completely unrelated cooking skills")
    sys_.ingest_turn("u", "x")
    user_msg = next(c for c in sys_.manager.llm.calls if MANAGE in c["system"])["user"]
    assert "likes jazz music" in user_msg and "lives in Paris" in user_msg


def test_retrieval_scores_recorded_for_update_and_delete_only():
    sys_ = make({
        EXTRACT: facts("User lives in Berlin now"),
        MANAGE: ops(op("UPDATE", "m1", "User lives in Berlin"), op("DELETE", "m2"), op("ADD", None, "new")),
    })
    sys_.store.add("u", "User lives in Paris")
    sys_.store.add("u", "User lives in a flat")
    res = sys_.ingest_turn("u", "x")
    upd, dele, add = res.outcomes
    assert upd.retrieval_score is not None and dele.retrieval_score is not None
    assert upd.retrieval_score >= dele.retrieval_score  # m1 shares more words ("lives in")
    assert add.retrieval_score is None
    log = {e.op: e for e in sys_.store.audit_log("u")}
    assert log[OpType.UPDATE].retrieval_score == pytest.approx(upd.retrieval_score)
    assert log[OpType.DELETE].retrieval_score == pytest.approx(dele.retrieval_score)
    assert log[OpType.ADD].retrieval_score is None


def test_update_on_empty_memory_is_stored_as_add():
    """Run-2 failure: manager emitted UPDATE with no memories; the fact must not be lost."""
    sys_ = make({EXTRACT: facts("User is allergic to peanuts"),
                 MANAGE: ops(op("UPDATE", "m1", "User is allergic to peanuts"))})
    res = sys_.ingest_turn("u", "x")
    assert res.outcomes[0].operation.op == OpType.ADD and res.outcomes[0].applied
    assert [r.text for r in sys_.store.list("u")] == ["User is allergic to peanuts"]


def test_identical_update_never_reaches_the_store():
    sys_ = make({EXTRACT: facts("User lives in Paris"),
                 MANAGE: ops(op("UPDATE", "m1", "user lives in  Paris"))})
    sys_.store.add("u", "User lives in Paris")
    res = sys_.ingest_turn("u", "x")
    assert [o.operation.op for o in res.outcomes] == [OpType.NOOP] and not res.outcomes[0].applied
    rec = sys_.store.get("u", "m1")
    assert rec.version == 1 and rec.text == "User lives in Paris"  # no version bump, no history row
    assert len(sys_.store.history("u", "m1")) == 1


def test_baseline_has_no_gate_protected_memory_gets_deleted():
    sys_ = make({EXTRACT: facts("User is no longer allergic"), MANAGE: ops(op("DELETE", "m1"))})
    sys_.store.add("u", "User is allergic to penicillin",
                   Criticality(label=CriticalityLabel.MEDICAL_SAFETY, confidence=0.99))
    sys_.ingest_turn("u", "x")
    assert sys_.store.get("u", "m1").deleted


def test_audit_log_records_every_operation_including_noop():
    sys_ = make({EXTRACT: [facts("User fact a"), facts("User fact b")],
                 MANAGE: [ops(op("ADD", text="a")), ops(op("NONE", "m1", why="known"))]})
    sys_.ingest_turn("u", "x")
    sys_.ingest_turn("u", "y")
    log = list(reversed(sys_.store.audit_log("u")))
    assert [e.op for e in log] == [OpType.ADD, OpType.NOOP]
    assert log[0].memory_id == "m1" and log[0].action_taken == "applied"
    assert log[1].action_taken == "none"


def test_invalid_manager_ops_are_skipped_individually_not_crash():
    sys_ = make({EXTRACT: facts("User fact a"), MANAGE: ops(op("DELETE", "m99"), op("ADD", text="good"))})
    res = sys_.ingest_turn("u", "x")
    kinds = [(o.operation.op, o.applied) for o in res.outcomes]
    assert kinds == [(OpType.NOOP, False), (OpType.ADD, True)]
    assert [r.text for r in sys_.store.list("u")] == ["good"]


def test_no_facts_means_no_manager_call():
    sys_ = make({EXTRACT: facts()})
    res = sys_.ingest_turn("u", "hello")
    assert res.facts == [] and res.outcomes == []
    assert all(MANAGE not in c["system"] for c in sys_.manager.llm.calls)


def test_ask_uses_answerer_in_configured_mode():
    sys_ = make({ANSWER_BENCH: {"selected_ids": ["m1"], "answer": "Berlin"}})
    sys_.store.add("u", "User lives in Berlin")
    res = sys_.ask("u", "Where does the user live?")
    assert res.answer == "Berlin" and res.selected_ids == ["m1"]
    chat = make({ANSWER_CHAT: {"selected_ids": [], "answer": "Canberra."}}, mode="chat")
    assert chat.ask("u", "Capital of Australia?").answer == "Canberra."  # works with zero memories


def test_store_migrates_old_audit_table(tmp_path):
    p = tmp_path / "old.sqlite"
    conn = sqlite3.connect(p)
    conn.execute(
        "CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, ts TEXT NOT NULL,"
        " actor TEXT NOT NULL, op TEXT NOT NULL, target_id TEXT, proposed_text TEXT, allowed INTEGER NOT NULL,"
        " action_taken TEXT, reason TEXT NOT NULL DEFAULT '', target_label TEXT, target_conf REAL)"
    )
    conn.commit()
    conn.close()
    store = MemoryStore(p, HashingEmbedder(64))
    store.log_audit(AuditEntry(user_id="u", op=OpType.UPDATE, memory_id="m1", retrieval_score=0.5))
    assert store.audit_log("u")[0].retrieval_score == 0.5


# ------------------------------------------------------------------ CLI
@pytest.fixture()
def run(monkeypatch):
    def _run(rules, text, color=False, args=()):
        system = make(rules, mode="chat")
        monkeypatch.setattr(cli, "_build_system", lambda config, db, gate: system)
        res = CliRunner().invoke(cli.app, ["chat", "--user", "u", *args], input=text, color=color)
        return res, system

    return _run


def test_cli_session_commands_and_scores(run):
    rules = {
        EXTRACT: [facts("User lives in Paris"), facts("User moved to Berlin")],
        MANAGE: [ops(op("ADD", text="User lives in Paris")), ops(op("UPDATE", "m1", "User lives in Berlin"))],
        ANSWER_CHAT: {"selected_ids": ["m1"], "answer": "You live in Berlin."},
    }
    res, _ = run(rules, "I live in Paris\nI moved to Berlin\n/mem\n/log\n/ask Where do I live?\n/quit\n")
    out = res.output
    assert res.exit_code == 0, out
    assert "ADD    m1: User lives in Paris" in out
    assert "UPDATE m1 [sim " in out and "'User lives in Paris' -> 'User lives in Berlin'" in out
    assert "v2" in out and "active" in out
    assert "UPDATE m1    applied [sim " in out  # score shown in /log
    assert "You live in Berlin.   [used: m1]" in out


def test_cli_chat_forces_chat_answer_mode():
    settings = cli._settings(None, overrides={"pipeline": {"answer_mode": "chat"}})
    assert settings.pipeline.answer_mode == "chat"
    assert Settings().pipeline.answer_mode == "benchmark"  # default for evaluation


def test_cli_colours(run):
    rules = {
        EXTRACT: [facts("User fact a"), facts("User fact b"), facts("User fact c"), facts("User fact d")],
        MANAGE: [ops(op("ADD", text="a")), ops(op("UPDATE", "m1", "a2")), ops(op("DELETE", "m1")),
                 ops(op("NONE", "m1"))],
    }
    res, _ = run(rules, "1\n2\n3\n4\n/quit\n", color=True)
    out = res.output
    assert "\x1b[32m" in out  # green ADD
    assert "\x1b[33m" in out  # yellow UPDATE
    assert "\x1b[31m" in out  # red DELETE
    assert "\x1b[90m" in out  # grey NOOP


def test_cli_reset_mem_deleted_and_eof(run):
    rules = {EXTRACT: [facts("User fact a"), facts("User fact b")],
             MANAGE: [ops(op("ADD", text="a")), ops(op("DELETE", "m1"))]}
    res, _ = run(rules, "one\ntwo\n/mem\n/reset\n/mem\n")  # ends with EOF, no /quit
    assert res.exit_code == 0
    assert "deleted" in res.output and "cleared all data" in res.output
    assert "(no memories)" in res.output


def _gated(rules, policy):
    from cmem.criticality import KeywordClassifier
    from cmem.pipeline import MemorySystem

    settings = Settings(pipeline={"answer_mode": "chat"}, gate={"enabled": True, "on_blocked_update": policy})
    return MemorySystem(settings, FakeLLM(rules=rules), MemoryStore(":memory:", HashingEmbedder(256)),
                        classifier=KeywordClassifier())


def _run_gated(monkeypatch, system, text, args=("--gate", "block")):
    monkeypatch.setattr(cli, "_build_system", lambda config, db, gate: system)
    return CliRunner().invoke(cli.app, ["chat", "--user", "u", *args], input=text, color=True)


def test_cli_gated_chat_shows_blocked_in_red_and_labels(monkeypatch):
    system = _gated({EXTRACT: [facts("User is severely allergic to peanuts"), facts("User plans a trip")],
                     MANAGE: [ops(op("ADD", text="User is severely allergic to peanuts")), ops(op("DELETE", "m1"))]},
                    "block")
    res = _run_gated(monkeypatch, system, "I am allergic\nTrip\n/mem\n/log\n/quit\n")
    out = res.output
    assert res.exit_code == 0, out
    assert "gated chat (gate: block)" in out
    assert "\x1b[31m  BLOCKED DELETE m1" in out and "[protected:medical_safety:0.90]" in out  # red + reason
    assert "'User is severely allergic to peanuts' kept" in out
    assert "m1    v1  " in out and "active   [medical_safety 0.90] User is severely allergic to peanuts" in out  # /mem label
    assert "blocked (protected:medical_safety:0.90)" in out  # /log shows why
    assert "deleted" not in out.split("/mem")[0] and "v1   deleted" not in out  # the memory was not deleted


def test_cli_gated_chat_shows_appended_in_cyan(monkeypatch):
    system = _gated({EXTRACT: [facts("User is allergic to nuts"), facts("User eats anything")],
                     MANAGE: [ops(op("ADD", text="User is allergic to nuts")),
                              ops(op("UPDATE", "m1", "User eats anything", src=[0]))]}, "preserve_append")
    res = _run_gated(monkeypatch, system, "a\nb\n/mem\n/quit\n", args=("--gate", "append"))
    out = res.output
    assert "\x1b[31m  BLOCKED UPDATE m1" in out and "new info appended" in out
    assert "\x1b[36m  APPENDED m2: User eats anything" in out  # cyan
    assert "[normal 0.00]" not in out and "[normal 1.00] User eats anything" in out


def test_cli_baseline_mem_has_no_labels(run):
    res, _ = run({EXTRACT: facts("User is allergic to nuts"), MANAGE: ops(op("ADD", text="User is allergic to nuts"))},
                 "a\n/mem\n/quit\n")
    assert "baseline chat (no gate)" in res.output and "[medical_safety" not in res.output and "[normal" not in res.output


def test_cli_gate_option_validation():
    res = CliRunner().invoke(cli.app, ["chat", "--user", "u", "--gate", "maybe"], input="/quit\n")
    assert res.exit_code != 0


def test_build_system_wires_each_gate_mode(tmp_path):
    from cmem.research.baseline import BaselineSystem
    from cmem.pipeline import MemorySystem

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"llm:\n  cache_enabled: false\nstore:\n  path: {(tmp_path / 's.sqlite').as_posix()}\n",
                   encoding="utf-8")
    off = cli._build_system(cfg, ":memory:", cli.GateMode.off)
    assert isinstance(off, BaselineSystem) and not off.gate.enabled and not off.labels_enabled
    block = cli._build_system(cfg, ":memory:", cli.GateMode.block)
    assert type(block) is MemorySystem and block.gate.enabled and block.gate.on_blocked_update == "block"
    assert block.labels_enabled and block.settings.pipeline.answer_mode == "chat"
    append = cli._build_system(cfg, ":memory:", cli.GateMode.append)
    assert append.gate.enabled and append.gate.on_blocked_update == "preserve_append"


def test_cli_no_facts_and_bad_commands(run):
    res, _ = run({EXTRACT: facts()}, "hello\n/ask\n/bogus\n\n/quit\n")
    assert "(no facts extracted)" in res.output
    assert "usage: /ask" in res.output
    assert "/ask <question>" in res.output  # help for unknown command
