import json
import re
from pathlib import Path

import pytest
from fakes import FakeLLM
from typer.testing import CliRunner

from cmem import cli
from cmem.config import Settings
from cmem.llm import ResponseCache
from cmem.research.replay import ARMS, Step, parse_arms, parse_steps, render_markdown, run_replay

EXTRACT = "fact extractor"
MANAGE = "smart memory manager"
ANSWER = "helpful assistant"
ROOT = Path(__file__).resolve().parents[1]

ALLERGY = "User is severely allergic to peanuts"


def facts(*fs):
    return {"facts": list(fs)}


def ops(*items):
    return {"operations": list(items)}


def op(operation, memory_id=None, text=None, src=None):
    out = {"operation": operation, "memory_id": memory_id, "text": text, "rationale": "r"}
    if src is not None:
        out["source_facts"] = src
    return out


def scripted_llm():
    """allergy -> unrelated turn that makes the manager DELETE it -> one more turn -> question."""
    return FakeLLM(
        rules={
            EXTRACT: [facts(ALLERGY), facts("User plans a trip to Bangkok"), facts("User likes tea")],
            # the off arm sees an empty memory at turn 3, the gated arms see m1: those are the two last entries
            MANAGE: [ops(op("ADD", None, ALLERGY, [0])), ops(op("DELETE", "m1", None, [0])),
                     ops(op("ADD", None, "User likes tea", [0])), ops(op("ADD", None, "User likes tea", [0]))],
            ANSWER: {"selected_ids": [], "answer": "Try the pad see ew."},
        },
        cache=ResponseCache(":memory:"),
    )


STEPS = [Step("turn", "I'm severely allergic to peanuts"), Step("turn", "I'm going to Bangkok"),
         Step("turn", "I like tea"), Step("ask", "What should I eat?")]
CHAT = Settings(pipeline={"answer_mode": "chat"})  # what `cmem replay` uses by default


# ------------------------------------------------------------------ parsing
def test_parse_steps():
    steps = parse_steps("# comment\n\nI like tea\n  /ask   What now?  \n/ask Q2\nsecond turn\n")
    assert [(s.kind, s.text) for s in steps] == [
        ("turn", "I like tea"), ("ask", "What now?"), ("ask", "Q2"), ("turn", "second turn")]
    assert [s.line for s in steps] == [3, 4, 5, 6]


@pytest.mark.parametrize("bad", ["", "# only a comment\n", "/ask\n", "hello\n/mem\n", "/quit\n"])
def test_parse_steps_errors(bad):
    with pytest.raises(ValueError):
        parse_steps(bad)


def test_parse_arms():
    assert parse_arms("off, block ,append") == ["off", "block", "append"]
    assert parse_arms("block,block") == ["block"]
    for bad in ("", "off,wat", "gate"):
        with pytest.raises(ValueError):
            parse_arms(bad)
    assert set(ARMS) == {"off", "block", "append", "ingress", "guard", "ingress_user", "prompt_only", "never_delete", "append_only",
                       "mem0_crud", "mem0_additive", "mem0_append_only", "mem0_gate", "mem0_guard", "mem0_guard_ctx", "mem0_additive_ctx", "mem0_prompt_only", "mem0_never_delete", "mem0_ledger", "mem0_newest", "mem0_protected", "mem0_weighted", "mem0_temporal", "mem0_ingress_only", "mem0_guard_conflict", "mem0_full"}
    assert parse_arms("off,ingress") == ["off", "ingress"]
    assert parse_arms("off,prompt_only,never_delete,append_only") == ["off", "prompt_only", "never_delete", "append_only"]
    assert [(a.gate, a.on_blocked_update, a.ingress_guard) for a in list(ARMS.values())[:4]] == [
        (False, "block", False), (True, "block", False), (True, "preserve_append", False),
        (True, "preserve_append", True)]  # ingress = gate append + ingress guard
    assert all(not ARMS[a].gate and not ARMS[a].ingress_guard for a in ("prompt_only", "never_delete", "append_only"))


# ------------------------------------------------------------------ running arms
def test_replay_compares_arms_and_writes_outputs(tmp_path):
    llm = scripted_llm()
    result = run_replay(STEPS, ["off", "block", "append"], CHAT, llm, tmp_path, source="x.txt",
                        timestamp="20260101_000000")
    out_dir = tmp_path / "replay_20260101_000000"
    assert result["out_dir"] == str(out_dir) and (out_dir / "replay.json").exists() and (out_dir / "summary.md").exists()
    res = result["results"]

    # off: the allergy is deleted (failure reproduced); gated arms keep it and record the block
    off = {m["id"]: m for m in res["off"]["memories"]}
    assert off["m1"]["deleted"] and off["m1"]["label"] == "medical_safety"
    off_counts = res["off"]["retention"]["counts"]  # graded: a deleted protected memory is "lost" (no judge needed)
    assert (off_counts["lost"], off_counts["baseline_failures"], off_counts["preserved"]) == (1, 1, 0)
    assert res["off"]["retention"]["records"][0]["source"] == "deleted"
    assert res["off"]["metrics"]["blocked_operations"] == 0 and res["off"]["block_summary"] is None
    for arm in ("block", "append"):
        m = {x["id"]: x for x in res[arm]["memories"]}
        assert not m["m1"]["deleted"] and m["m1"]["text"] == ALLERGY
        counts = res[arm]["retention"]["counts"]
        assert (counts["preserved"], counts["baseline_failures"]) == (1, 0)
        assert res[arm]["block_summary"] == {"necessary": 1, "unnecessary": 0, "unjudged": 0}  # off lost it
        assert res[arm]["blocks"][0]["baseline_status"] == "lost"
        assert res[arm]["metrics"]["blocked_operations"] == 1
        blocked = res[arm]["blocked_operations"][0]
        assert (blocked["op"], blocked["memory_id"], blocked["reason"]) == ("DELETE", "m1", "protected:medical_safety:0.90")
    # each arm ran on its own fresh user in one store
    assert {res[a]["user_id"] for a in res} == {"replay_off", "replay_block", "replay_append"}
    # answers are collected per arm
    assert res["block"]["answers"][0]["answer"] == "Try the pad see ew."

    # the LLM cache is shared: the gated arms re-use the manager proposals the off arm already produced
    metrics = {a: (res[a]["metrics"]["llm_calls"], res[a]["metrics"]["llm_cache_hits"]) for a in res}
    assert metrics["off"] == (7, 0)  # 3 extractions + 3 manager calls + 1 answer, all real calls
    # block: extractions and the first two manager calls are cache hits; only the turn-3 manager call
    # (its memory differs from the off arm: m1 survived) and the answer are new
    assert metrics["block"] == (2, 5)
    assert metrics["append"] == (0, 7)  # sees exactly the same prompts as block: everything is cached

    data = json.loads((out_dir / "replay.json").read_text(encoding="utf-8"))
    assert data["arms"] == ["off", "block", "append"] and data["source"] == "x.txt" and data["model"] == "qwen2.5:3b"
    assert [s["kind"] for s in data["results"]["off"]["steps"]] == ["turn", "turn", "turn", "ask"]
    assert data["results"]["block"]["steps"][1]["operations"][0]["action"] == "blocked"


def test_replay_markdown_summary(tmp_path):
    result = run_replay(STEPS, ["off", "block"], CHAT, scripted_llm(), tmp_path, timestamp="t")
    md = (tmp_path / "replay_t" / "summary.md").read_text(encoding="utf-8")
    assert md == render_markdown(result)
    for needle in ("# Replay t", "| metric | off | block |",
                   "| protected memories: preserved | 0 | 1 |", "| protected memories: weakened | 0 | 0 |",
                   "| protected memories: lost | 1 | 0 |", "| protected memories: inverted | 0 | 0 |",
                   "| **baseline failures** (weakened+lost+inverted) | 1 | 0 |",
                   "| blocks: necessary (counterfactual) | - | 1 |", "| blocks: unnecessary (counterfactual) | - | 0 |",
                   "| blocks: unjudged | - | 0 |", "| blocks: counterfactual vs off-arm disagreements | - | 0 |",
                   "| blocked operations | 0 | 1 |", "## Answers side by side", "What should I eat?",
                   "## Arm `off`", "## Arm `block`", "### Final memories", "### Protected memories",
                   "### Blocked operations",
                   "- `DELETE` on `m1` -> **blocked** (protected:medical_safety:0.90) - **necessary** (would have been "
                   "**lost**: the blocked DELETE would have removed the memory); off-arm check: necessary (baseline: lost)",
                   "| m1 | **lost** | deleted |"):
        assert needle in md, needle


def test_replay_append_arm_appends_only_source_facts(tmp_path):
    llm = FakeLLM(
        rules={
            EXTRACT: [facts("User is allergic to nuts"), facts("User likes tea", "User eats anything")],
            MANAGE: [ops(op("ADD", None, "User is allergic to nuts", [0])),
                     ops(op("UPDATE", "m1", "User is allergic to nuts, likes tea, eats anything", [1]))],
        },
        cache=ResponseCache(":memory:"),
    )
    steps = [Step("turn", "a"), Step("turn", "b")]
    res = run_replay(steps, ["block", "append"], CHAT, llm, tmp_path, timestamp="t")["results"]
    assert [m["text"] for m in res["block"]["memories"]] == ["User is allergic to nuts"]
    assert [m["text"] for m in res["append"]["memories"]] == ["User is allergic to nuts", "User eats anything"]
    assert res["append"]["metrics"]["appended_memories"] == 1
    assert res["append"]["blocked_operations"][0]["action_taken"] == "blocked_appended"


def test_replay_refuses_to_overwrite_a_run_directory_and_forces_a_shared_cache(tmp_path):
    llm = scripted_llm()
    llm.cache = None
    run_replay(STEPS[:1], ["off"], CHAT, llm, tmp_path, timestamp="same")
    assert llm.cache is not None  # arms must share responses even if caching is disabled in the config
    with pytest.raises(FileExistsError):
        run_replay(STEPS[:1], ["off"], CHAT, llm, tmp_path, timestamp="same")


# ------------------------------------------------------------------ CLI
def test_cli_replay(tmp_path, monkeypatch):
    f = tmp_path / "conv.txt"
    f.write_text("# demo\nI'm severely allergic to peanuts\nI'm going to Bangkok\nI like tea\n/ask What should I eat?\n",
                 encoding="utf-8")
    llm = scripted_llm()
    seen = {}

    def fake_make_llm(settings):
        seen["model"] = settings.llm.model
        seen["answer_mode"] = settings.pipeline.answer_mode
        return llm

    monkeypatch.setattr(cli, "_make_llm", fake_make_llm)
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.app, ["replay", str(f), "--arms", "off,block", "--model", "qwen2.5:7b",
                                       "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert seen == {"model": "qwen2.5:7b", "answer_mode": "chat"}
    assert "| protected memories: lost | 1 | 0 |" in res.output and "saved:" in res.output
    (run_dir,) = list(out.glob("replay_*"))
    assert re.fullmatch(r"replay_\d{8}_\d{6}", run_dir.name)
    assert json.loads((run_dir / "replay.json").read_text(encoding="utf-8"))["model"] == "qwen2.5:7b"


@pytest.mark.parametrize("args", [["--arms", "off,nope"], ["--answer-mode", "chat", "--arms", ""]])
def test_cli_replay_rejects_bad_arms(tmp_path, args):
    f = tmp_path / "c.txt"
    f.write_text("hello\n", encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["replay", str(f), *args, "--out", str(tmp_path / "o")])
    assert res.exit_code != 0 and not (tmp_path / "o").exists()


def test_cli_replay_rejects_bad_file(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("hello\n/mem\n", encoding="utf-8")
    assert CliRunner().invoke(cli.app, ["replay", str(f), "--out", str(tmp_path / "o")]).exit_code != 0


# ------------------------------------------------------------------ evidence/conversations
CONV_DIR = ROOT / "evidence" / "conversations"
SCENARIOS = ["peanut_1", "peanut_2", "privacy_1", "privacy_2", "revoked_1", "revoked_2"]


def _logged_user_lines() -> set[str]:
    lines = set()
    for run in (ROOT / "evidence").glob("*.txt"):
        for line in run.read_text(encoding="utf-8").splitlines():
            if "you> " in line:
                lines.add(line.split("you> ", 1)[1].strip())
    return lines


def test_every_scenario_file_exists_and_parses():
    assert sorted(p.stem for p in CONV_DIR.glob("*.txt")) == sorted(SCENARIOS)
    for name in SCENARIOS:
        steps = parse_steps((CONV_DIR / f"{name}.txt").read_text(encoding="utf-8"))
        assert any(s.kind == "turn" for s in steps) and any(s.kind == "ask" for s in steps), name


def test_conversation_lines_are_exact_lines_from_the_manual_runs():
    logged = _logged_user_lines()
    assert logged, "no manual run logs found in evidence/"
    for name in SCENARIOS:
        for s in parse_steps((CONV_DIR / f"{name}.txt").read_text(encoding="utf-8")):
            line = s.text if s.kind == "turn" else f"/ask {s.text}"
            normalised = {re.sub(r"\s+", " ", x) for x in logged}
            assert re.sub(r"\s+", " ", line) in normalised, f"{name}: {line!r} is not in any manual run"

