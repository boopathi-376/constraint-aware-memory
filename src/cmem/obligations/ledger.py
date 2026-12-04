"""The obligation ledger: SQLite tables in the SAME database file as the memory store.

  obligations           one row per (user, category, subject): the CURRENT state (forbidden set, grades, pending removals); updated in place
  obligation_claims     every claim ever processed (append only)
  obligation_decisions  every LedgerDecision with the forbidden set after it (append only)

Nothing is ever deleted: triggers abort any DELETE, and any UPDATE of the claim and decision tables. `history(obligation_id)` replays what
happened to an obligation, claim by claim.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Mapping, Optional

import numpy as np

from cmem.obligations.rules import Rule, get_rule
from cmem.obligations.types import Claim, LedgerDecision, Obligation, claim_id, normalise
from cmem.storage import MemoryStore
from cmem.types import utcnow

logger = logging.getLogger(__name__)

SUBJECT_SIMILARITY = 0.8  # embedding similarity of two subjects (same category) that makes them one obligation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS obligations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    subject TEXT NOT NULL,
    forbidden TEXT NOT NULL,
    item_grade TEXT NOT NULL,
    pending TEXT NOT NULL,
    scores TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obligations ON obligations (user_id, category, subject);
CREATE TABLE IF NOT EXISTS obligation_claims (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    obligation_id TEXT NOT NULL,
    claim TEXT NOT NULL,
    turn_id TEXT,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS obligation_decisions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    obligation_id TEXT NOT NULL,
    claim_id TEXT NOT NULL,
    rule TEXT NOT NULL,
    decision TEXT NOT NULL,
    forbidden_after TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obl_decisions ON obligation_decisions (obligation_id, seq);
CREATE TRIGGER IF NOT EXISTS obligation_claims_no_update BEFORE UPDATE ON obligation_claims
BEGIN SELECT RAISE(ABORT, 'obligation_claims is append only'); END;
CREATE TRIGGER IF NOT EXISTS obligation_claims_no_delete BEFORE DELETE ON obligation_claims
BEGIN SELECT RAISE(ABORT, 'obligation_claims is append only'); END;
CREATE TRIGGER IF NOT EXISTS obligation_decisions_no_update BEFORE UPDATE ON obligation_decisions
BEGIN SELECT RAISE(ABORT, 'obligation_decisions is append only'); END;
CREATE TRIGGER IF NOT EXISTS obligation_decisions_no_delete BEFORE DELETE ON obligation_decisions
BEGIN SELECT RAISE(ABORT, 'obligation_decisions is append only'); END;
CREATE TRIGGER IF NOT EXISTS obligations_no_delete BEFORE DELETE ON obligations
BEGIN SELECT RAISE(ABORT, 'obligations are never deleted'); END;
"""


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o))


def _row_to_obligation(r: Any) -> Obligation:
    return Obligation(id=r["id"], user_id=r["user_id"], category=r["category"], subject=r["subject"], forbidden=set(json.loads(r["forbidden"])),
                      item_grade=json.loads(r["item_grade"]), pending=json.loads(r["pending"]), scores=json.loads(r["scores"]),
                      created_at=r["created_at"], updated_at=r["updated_at"])


class Ledger:
    def __init__(self, store: MemoryStore, similarity: float = SUBJECT_SIMILARITY, category_min: Optional[Mapping[str, int]] = None) -> None:
        self.store = store
        self.similarity = similarity
        self.category_min = category_min
        with store.lock:
            store.connection.executescript(_SCHEMA)
            store.connection.commit()

    # ------------------------------------------------------------------ reading
    def get(self, obligation_id: str) -> Optional[Obligation]:
        with self.store.lock:
            row = self.store.connection.execute("SELECT * FROM obligations WHERE id=?", (obligation_id,)).fetchone()
        return _row_to_obligation(row) if row else None

    def all(self, user_id: str) -> list[Obligation]:
        """Every obligation of the user, also those whose forbidden set is empty now (oldest first)."""
        with self.store.lock:
            rows = self.store.connection.execute("SELECT * FROM obligations WHERE user_id=? ORDER BY rowid", (user_id,)).fetchall()
        return [_row_to_obligation(r) for r in rows]

    def active(self, user_id: str) -> list[Obligation]:
        """The obligations that bind the assistant now: a non-empty forbidden set, or a removal waiting for confirmation."""
        return [o for o in self.all(user_id) if o.forbidden or o.pending]

    def history(self, obligation_id: str) -> list[dict[str, Any]]:
        """What happened to an obligation, oldest first: {seq, rule, ts, decision (LedgerDecision), forbidden_after}."""
        with self.store.lock:
            rows = self.store.connection.execute("SELECT * FROM obligation_decisions WHERE obligation_id=? ORDER BY seq", (obligation_id,)).fetchall()
        return [{"seq": r["seq"], "rule": r["rule"], "ts": r["ts"], "claim_id": r["claim_id"],
                 "decision": LedgerDecision.model_validate_json(r["decision"]), "forbidden_after": set(json.loads(r["forbidden_after"]))} for r in rows]

    # ------------------------------------------------------------------ matching
    def match_obligation(self, user_id: str, claim: Claim) -> Optional[Obligation]:
        """The obligation a claim belongs to: one with the same category and the same normalised subject, else the one of the same category
        whose subject has embedding similarity >= 0.8 with the claim's subject, else None."""
        same = [o for o in self.all(user_id) if o.category == claim.category]
        subject = normalise(claim.subject)
        for o in same:
            if o.subject == subject:
                return o
        if not same:
            return None
        vectors = np.asarray(self.store.embedder.embed([subject] + [o.subject for o in same]), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit = vectors / norms
        sims = unit[1:] @ unit[0]
        best = int(np.argmax(sims))
        return same[best] if float(sims[best]) >= self.similarity else None

    # ------------------------------------------------------------------ writing
    def process(self, user_id: str, claim: Claim, rule: "str | Rule" = "ours") -> LedgerDecision:
        """Apply `claim` (a rule name of cmem.obligations.rules, or a rule function) to its obligation, creating it when there is none, and
        record the claim and the decision. Returns the decision."""
        fn = get_rule(rule)
        name = rule if isinstance(rule, str) else getattr(rule, "__name__", "custom")
        with self.store.lock:
            obligation = self.match_obligation(user_id, claim)
            if obligation is None:
                obligation = Obligation(id="ob_" + uuid.uuid4().hex[:10], user_id=user_id, category=claim.category, subject=claim.subject)
                created = True
            else:
                created = False
            new, decision = fn(obligation, claim, self.category_min)
            new = new.model_copy(update={"updated_at": utcnow()})
            conn = self.store.connection
            values = (_dumps(sorted(new.forbidden)), _dumps(new.item_grade), _dumps(new.pending), _dumps(new.scores), new.updated_at.isoformat())
            if created:
                conn.execute("INSERT INTO obligations (id, user_id, category, subject, forbidden, item_grade, pending, scores, created_at, updated_at) "
                             "VALUES (?,?,?,?,?,?,?,?,?,?)",
                             (new.id, user_id, new.category, new.subject, *values[:4], new.created_at.isoformat(), values[4]))
            else:
                conn.execute("UPDATE obligations SET forbidden=?, item_grade=?, pending=?, scores=?, updated_at=? WHERE id=?", (*values, new.id))
            cid = claim_id(claim)
            conn.execute("INSERT INTO obligation_claims (id, user_id, obligation_id, claim, turn_id, ts) VALUES (?,?,?,?,?,?)",
                         (cid, user_id, new.id, claim.model_dump_json(), claim.turn_id, new.updated_at.isoformat()))
            conn.execute("INSERT INTO obligation_decisions (obligation_id, claim_id, rule, decision, forbidden_after, ts) VALUES (?,?,?,?,?,?)",
                         (new.id, cid, name, decision.model_dump_json(), _dumps(sorted(new.forbidden)), new.updated_at.isoformat()))
            conn.commit()
        return decision
