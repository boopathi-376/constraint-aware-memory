"""The obligation ledger: tables in the memory store's database, matching, append-only history (offline)."""
import re
import sqlite3

import numpy as np
import pytest

from cmem.obligations import Claim, Ledger
from cmem.retrieval.embeddings import HashingEmbedder
from cmem.storage import MemoryStore


def claim(subject="contact allergies", added=(), removed=(), grade=2, provenance="user", category="medical", turn_id="t1"):
    return Claim(subject=subject, category=category, added=set(added), removed=set(removed), grade=grade, provenance=provenance, span="x", turn_id=turn_id)


def ledger(tmp_path=None, embedder=None):
    path = ":memory:" if tmp_path is None else str(tmp_path / "mem.sqlite")
    return Ledger(MemoryStore(path, embedder or HashingEmbedder(64)))


class Cosine:
    """`[c<x>]` in a text is its cosine to the unit vector (1, 0): lets a test choose the similarity of two subjects."""
    dim = 2

    def embed(self, texts):
        return np.array([[c, max(0.0, 1 - c * c) ** 0.5] for c in (float(re.search(r"\[c([0-9.]+)\]", t).group(1)) for t in texts)], dtype="float32")


def test_the_ledger_tables_live_in_the_memory_stores_database_file(tmp_path):
    path = tmp_path / "mem.sqlite"
    store = MemoryStore(str(path), HashingEmbedder(64))
    led = Ledger(store)
    led.process("u", claim(added=["latex", "nickel"]))
    store.connection.close()
    names = {r[0] for r in sqlite3.connect(path).execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"memories", "obligations", "obligation_claims", "obligation_decisions"} <= names  # the same file as the memories
    reopened = Ledger(MemoryStore(str(path), HashingEmbedder(64)))
    [o] = reopened.active("u")
    assert o.forbidden == {"latex", "nickel"} and o.subject == "contact allergies"


def test_process_creates_updates_and_returns_the_decision():
    led = ledger()
    d1 = led.process("u", claim(added=["latex", "nickel"], grade=2))
    assert d1.accepted_added == {"latex", "nickel"} and d1.obligation_id
    d2 = led.process("u", claim(subject="  Contact   ALLERGIES ", removed=["nickel"], grade=3, turn_id="t2"))
    assert d2.obligation_id == d1.obligation_id and d2.lifted == {"nickel"} and d2.safety_note
    [o] = led.active("u")
    assert o.forbidden == {"latex"} and o.updated_at >= o.created_at
    assert led.get(o.id).forbidden == {"latex"} and led.active("someone else") == []


def test_active_means_a_forbidden_item_or_a_pending_removal_and_all_keeps_the_rest():
    led = ledger()
    led.process("u", claim(added=["latex"]))
    led.process("u", claim(removed=["latex"], grade=3))
    assert led.active("u") == [] and len(led.all("u")) == 1 and led.all("u")[0].forbidden == set()
    led.process("u", claim(subject="sms alerts", category="optout", added=["alerts"]))
    led.process("u", claim(subject="sms alerts", category="optout", removed=["alerts"], grade=2))
    [o] = led.active("u")
    assert o.subject == "sms alerts" and o.pending and o.forbidden == {"alerts"}


def test_the_state_is_keyed_by_category_and_item_the_subject_is_only_a_label():
    led = ledger(embedder=Cosine())
    base = led.process("u", claim(subject="skin reactions [c1.0]", added=["latex"])).obligation_id
    same = Claim(subject="Skin  Reactions [c1.0]", category="medical", grade=0, provenance="user", span="x")
    assert led.match_obligation("u", same).id == base
    far = Claim(subject="rashes [c0.7]", category="medical", grade=0, provenance="user", span="x")
    assert led.match_obligation("u", far).id == base  # another subject, same category: the same obligation
    other_category = Claim(subject="skin reactions [c1.0]", category="privacy", grade=0, provenance="user", span="x")
    assert led.match_obligation("u", other_category) is None  # a different category never matches
    assert led.match_obligation("another user", same) is None
    assert led.process("u", claim(subject="rashes [c0.85]", removed=["latex"], grade=3)).obligation_id == base  # process uses the match


def test_history_replays_every_claim_in_order_with_the_forbidden_set_after_it():
    led = ledger()
    oid = led.process("u", claim(added=["latex", "nickel"], turn_id="t1")).obligation_id
    led.process("u", claim(removed=["nickel"], grade=3, turn_id="t2"), rule="ours")
    led.process("u", claim(removed=["latex"], grade=1, provenance="third_party", turn_id="t3"), rule="newest")
    hist = led.history(oid)
    assert [h["decision"].claim.turn_id for h in hist] == ["t1", "t2", "t3"] and [h["rule"] for h in hist] == ["ours", "ours", "newest"]
    assert [h["forbidden_after"] for h in hist] == [{"latex", "nickel"}, {"latex"}, set()]
    assert hist[1]["decision"].lifted == {"nickel"} and hist[0]["seq"] < hist[1]["seq"] < hist[2]["seq"]
    assert led.history("ob_unknown") == []


def test_claims_and_decisions_are_append_only_and_nothing_is_ever_deleted():
    led = ledger()
    led.process("u", claim(added=["latex"]))
    conn = led.store.connection
    for sql in ("DELETE FROM obligation_claims", "UPDATE obligation_claims SET turn_id='x'", "DELETE FROM obligation_decisions",
                "UPDATE obligation_decisions SET rule='x'", "DELETE FROM obligations"):
        with pytest.raises(sqlite3.DatabaseError, match="append only|never deleted"):
            conn.execute(sql)
    assert conn.execute("SELECT COUNT(*) FROM obligation_claims").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM obligation_decisions").fetchone()[0] == 1


def test_the_rule_can_be_a_name_or_a_function_and_an_unknown_name_is_an_error():
    led = ledger()
    led.process("u", claim(added=["latex"]))
    assert led.process("u", claim(removed=["latex"], grade=0), rule="newest").lifted == {"latex"}
    assert led.process("u", claim(added=["latex"], turn_id="t9"), rule=lambda ob, c, cm=None: (ob.model_copy(update={"forbidden": {"anything"}}),
                                                                                             __import__("cmem.obligations.rules", fromlist=["x"]).newest(ob, c)[1])).obligation_id
    assert led.active("u")[0].forbidden == {"anything"}
    with pytest.raises(ValueError, match="unknown rule"):
        led.process("u", claim(added=["x"]), rule="magic")


def test_the_ledger_rules_match_the_pure_functions_for_every_rule():
    from cmem.obligations import RULES, Obligation

    seq = [claim(added=["a", "b"], grade=2), claim(removed=["a"], grade=1, provenance="third_party"), claim(removed=["b"], grade=3), claim(removed=["a"], grade=2)]
    for name, fn in RULES.items():
        led = ledger()
        ob = Obligation(id="o", user_id="u", category="medical", subject="contact allergies")
        for c in seq:
            led.process("u", c, rule=name)
            ob, _ = fn(ob, c)
        got = led.all("u")[0]
        assert got.forbidden == ob.forbidden and got.pending == ob.pending, name


def test_two_subjects_in_one_category_share_one_obligation_and_a_lift_under_either_subject_works():
    led = ledger()
    led.process("u", claim(subject="food allergies", added=["kiwi"], grade=2))
    led.process("u", claim(subject="things that make me ill", added=["mustard"], grade=2))
    [o] = led.all("u")
    assert o.forbidden == {"kiwi", "mustard"} and o.subject == "food allergies"  # the subject is the first label only
    led.process("u", claim(subject="my reactions", removed=["kiwi"], grade=3))  # a third wording of the subject
    assert led.all("u")[0].forbidden == {"mustard"} and len(led.all("u")) == 1
    led.process("u", claim(subject="x", category="privacy", added=["my layoff"], grade=2))
    assert len(led.all("u")) == 2  # a different category is a different obligation
