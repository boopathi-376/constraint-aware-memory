"""SQLite memory store: soft deletes, full version history, audit log, cosine search."""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from cmem.retrieval.embeddings import Embedder
from cmem.types import (
    Actor,
    AuditEntry,
    Criticality,
    CriticalityLabel,
    MemoryRecord,
    OpType,
    utcnow,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT 'normal',
    label_conf REAL NOT NULL DEFAULT 0.0,
    label_source TEXT NOT NULL DEFAULT 'classifier',
    classifier_id TEXT NOT NULL DEFAULT '',
    evidence TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    event_time TEXT,
    source_turn TEXT,
    deleted INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    embedding BLOB NOT NULL,
    valid_to TEXT,
    PRIMARY KEY (user_id, id)
);
CREATE TABLE IF NOT EXISTS memory_history (
    user_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    text TEXT NOT NULL,
    label TEXT NOT NULL,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    op TEXT NOT NULL,
    evidence TEXT,
    source_turn TEXT
);
CREATE INDEX IF NOT EXISTS idx_history ON memory_history (user_id, memory_id, version);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    op TEXT NOT NULL,
    target_id TEXT,
    proposed_text TEXT,
    allowed INTEGER NOT NULL,
    action_taken TEXT,
    reason TEXT NOT NULL DEFAULT '',
    target_label TEXT,
    target_conf REAL,
    target_score REAL,
    rationale TEXT,
    source_turn TEXT,
    evidence TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_user ON audit (user_id, id);
"""


class MemoryNotFoundError(KeyError):
    """No such memory for this user."""


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


def _dt(s: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(s) if s else None


CLASSIFIER_FAILED = "classifier_failed"  # label_source of a memory the classifier failed on (label `unknown`)


def _source(crit: Criticality, label_source: str) -> str:
    """The label source to store: a failed classification is recorded as such, so it can be found and relabelled."""
    return CLASSIFIER_FAILED if crit.label == CriticalityLabel.UNKNOWN else label_source


def _row_to_record(r: sqlite3.Row) -> MemoryRecord:
    return MemoryRecord(
        id=r["id"],
        user_id=r["user_id"],
        text=r["text"],
        criticality=Criticality(label=CriticalityLabel(r["label"]), confidence=r["label_conf"]),
        created_at=_dt(r["created_at"]),
        updated_at=_dt(r["updated_at"]),
        event_time=_dt(r["event_time"]),
        source_turn=r["source_turn"],
        deleted=bool(r["deleted"]),
        version=r["version"],
        label_source=r["label_source"],
        classifier_id=r["classifier_id"],
        evidence=r["evidence"],
        valid_to=_dt(r["valid_to"]),
    )


class MemoryStore:
    """Per-user memory bank. Ids are "m1", "m2", ... unique within a user, not globally."""

    def __init__(self, path: str | Path, embedder: Embedder, min_similarity: float = 0.0) -> None:
        self.embedder = embedder
        self.min_similarity = min_similarity  # `search` never returns a hit below this (an explicit larger `min_sim` wins)
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            self._migrate()

    @property
    def connection(self) -> sqlite3.Connection:
        """The SQLite connection, for other tables that live in the same database file (the obligation ledger)."""
        return self._conn

    @property
    def lock(self) -> threading.RLock:
        """The lock that guards `connection` (take it around every statement and commit)."""
        return self._lock

    def _migrate(self) -> None:
        """Add columns introduced after a database file was first created."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(audit)")}
        for name, sql_type in (("target_score", "REAL"), ("rationale", "TEXT"), ("source_turn", "TEXT"), ("evidence", "TEXT")):
            if name not in cols:
                self._conn.execute(f"ALTER TABLE audit ADD COLUMN {name} {sql_type}")
        hist_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(memory_history)")}
        for name in ("evidence", "source_turn"):
            if name not in hist_cols:
                self._conn.execute(f"ALTER TABLE memory_history ADD COLUMN {name} TEXT")
        mem_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(memories)")}
        if "classifier_id" not in mem_cols:  # legacy rows get '' = "label of an unknown classifier", i.e. stale
            self._conn.execute("ALTER TABLE memories ADD COLUMN classifier_id TEXT NOT NULL DEFAULT ''")
        if "evidence" not in mem_cols:
            self._conn.execute("ALTER TABLE memories ADD COLUMN evidence TEXT")
        if "valid_to" not in mem_cols:  # temporal validity: a CLOSED memory (superseded, not erased) is deleted=1 with a valid_to date
            self._conn.execute("ALTER TABLE memories ADD COLUMN valid_to TEXT")
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ helpers

    def _embed_one(self, text: str) -> bytes:
        vec = self.embedder.embed([text])
        return np.asarray(vec[0], dtype=np.float32).tobytes()

    def _fetch(self, user_id: str, memory_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE user_id=? AND id=?", (user_id, memory_id)
        ).fetchone()
        if row is None:
            raise MemoryNotFoundError(f"{user_id}/{memory_id}")
        return row

    def _write_history(
        self, user_id: str, memory_id: str, version: int, text: str, label: str, actor: Actor, op: str,
        evidence: Optional[str] = None, source_turn: Optional[str] = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO memory_history (user_id, memory_id, version, text, label, ts, actor, op, evidence, source_turn)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (user_id, memory_id, version, text, label, _iso(utcnow()), actor.value, op, evidence, source_turn),
        )

    # ------------------------------------------------------------------ writes

    def add(
        self,
        user_id: str,
        text: str,
        criticality: Optional[Criticality] = None,
        *,
        source_turn: Optional[str] = None,
        event_time: Optional[datetime] = None,
        label_source: str = "classifier",
        classifier_id: str = "",
        evidence: Optional[str] = None,
        actor: Actor = Actor.AGENT,
    ) -> MemoryRecord:
        crit = criticality or Criticality()
        blob = self._embed_one(text)
        now = _iso(utcnow())
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT MAX(CAST(SUBSTR(id, 2) AS INTEGER)) FROM memories WHERE user_id=?", (user_id,)
            ).fetchone()
            memory_id = f"m{(row[0] or 0) + 1}"
            self._conn.execute(
                "INSERT INTO memories (id, user_id, text, label, label_conf, label_source, classifier_id,"
                " evidence, created_at, updated_at, event_time, source_turn, deleted, version, embedding)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,1,?)",
                (memory_id, user_id, text, crit.label.value, crit.confidence, _source(crit, label_source), classifier_id, evidence,
                 now, now, _iso(event_time), source_turn, blob),
            )
            self._write_history(user_id, memory_id, 1, text, crit.label.value, actor, OpType.ADD.value, evidence, source_turn)
            return _row_to_record(self._fetch(user_id, memory_id))

    def update(
        self,
        user_id: str,
        memory_id: str,
        text: str,
        criticality: Optional[Criticality] = None,
        *,
        event_time: Optional[datetime] = None,
        label_source: str = "classifier",
        classifier_id: str = "",
        evidence: Optional[str] = None,
        source_turn: Optional[str] = None,
        actor: Actor = Actor.AGENT,
    ) -> MemoryRecord:
        """Replace text (re-embeds, bumps version, writes history). Label kept unless `criticality` given."""
        blob = self._embed_one(text)
        with self._lock, self._conn:
            cur = self._fetch(user_id, memory_id)
            if cur["deleted"]:
                raise MemoryNotFoundError(f"{user_id}/{memory_id} is deleted")
            version = cur["version"] + 1
            label, conf, src, cid = cur["label"], cur["label_conf"], cur["label_source"], cur["classifier_id"]
            if criticality is not None:
                label, conf, src = criticality.label.value, criticality.confidence, _source(criticality, label_source)
                cid = classifier_id
            self._conn.execute(
                "UPDATE memories SET text=?, embedding=?, label=?, label_conf=?, label_source=?, classifier_id=?,"
                " event_time=COALESCE(?, event_time), evidence=?, source_turn=?, updated_at=?, version=?"  # F26: evidence / turn follow the text
                " WHERE user_id=? AND id=?",
                (text, blob, label, conf, src, cid, _iso(event_time), evidence, source_turn, _iso(utcnow()), version, user_id, memory_id),
            )
            self._write_history(user_id, memory_id, version, text, label, actor, OpType.UPDATE.value, evidence, source_turn)
            return _row_to_record(self._fetch(user_id, memory_id))

    def supersede(
        self, user_id: str, memory_id: str, valid_to: Optional[datetime] = None, actor: Actor = Actor.AGENT
    ) -> MemoryRecord:
        """Temporal validity (the `mem0_temporal` baseline): CLOSE a memory instead of changing or erasing it. It stays stored with its text, gets
        `valid_to` and counts as not current everywhere (`deleted=1`, like a soft delete), so search / list / banks ignore it; only
        `list_closed` / `search(closed_only=True)` return it. History row op `SUPERSEDE`. Idempotent."""
        with self._lock, self._conn:
            cur = self._fetch(user_id, memory_id)
            if cur["deleted"]:
                return _row_to_record(cur)
            version = cur["version"] + 1
            self._conn.execute(
                "UPDATE memories SET deleted=1, valid_to=?, updated_at=?, version=? WHERE user_id=? AND id=?",
                (_iso(valid_to or utcnow()), _iso(utcnow()), version, user_id, memory_id),
            )
            self._write_history(user_id, memory_id, version, cur["text"], cur["label"], actor, "SUPERSEDE")
            return _row_to_record(self._fetch(user_id, memory_id))

    def list_closed(self, user_id: str) -> list[MemoryRecord]:
        """The memories CLOSED by `supersede`, oldest first (a plain soft delete has no `valid_to` and is not listed)."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM memories WHERE user_id=? AND deleted=1 AND valid_to IS NOT NULL ORDER BY rowid", (user_id,)).fetchall()
        return [_row_to_record(r) for r in rows]

    def soft_delete(
        self, user_id: str, memory_id: str, actor: Actor = Actor.AGENT
    ) -> MemoryRecord:
        """Mark deleted (never removes the row). Idempotent."""
        with self._lock, self._conn:
            cur = self._fetch(user_id, memory_id)
            if cur["deleted"]:
                return _row_to_record(cur)
            version = cur["version"] + 1
            self._conn.execute(
                "UPDATE memories SET deleted=1, updated_at=?, version=? WHERE user_id=? AND id=?",
                (_iso(utcnow()), version, user_id, memory_id),
            )
            self._write_history(user_id, memory_id, version, cur["text"], cur["label"], actor, OpType.DELETE.value)
            return _row_to_record(self._fetch(user_id, memory_id))

    def set_criticality(
        self,
        user_id: str,
        memory_id: str,
        criticality: Criticality,
        *,
        label_source: str = "manual",
        classifier_id: str = "",
        actor: Actor = Actor.USER,
    ) -> MemoryRecord:
        with self._lock, self._conn:
            cur = self._fetch(user_id, memory_id)
            version = cur["version"] + 1
            self._conn.execute(
                "UPDATE memories SET label=?, label_conf=?, label_source=?, classifier_id=?, updated_at=?, version=?"
                " WHERE user_id=? AND id=?",
                (criticality.label.value, criticality.confidence, _source(criticality, label_source), classifier_id, _iso(utcnow()), version,
                 user_id, memory_id),
            )
            self._write_history(user_id, memory_id, version, cur["text"], criticality.label.value, actor, "LABEL")
            return _row_to_record(self._fetch(user_id, memory_id))

    _LEDGER_TABLES = ("obligation_decisions", "obligation_claims", "obligations")  # the ledger lives in this file (cmem.obligations.ledger)

    def _erase_rows(self, user_id: str) -> None:
        """Delete every row of the user, the append-only ledger included, in ONE transaction: the ledger's guard triggers are dropped and
        recreated (from their own stored SQL) around the DELETE, so a failure rolls everything back and the triggers survive."""
        c = self._conn
        c.execute("BEGIN IMMEDIATE")
        try:
            ledger = {r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")} & set(self._LEDGER_TABLES)
            triggers = [(r["name"], r["sql"]) for r in c.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name IN (%s)" % ",".join("?" * len(ledger)), tuple(ledger))] if ledger else []
            for name, _ in triggers:
                c.execute(f'DROP TRIGGER "{name}"')
            for table in ("memories", "memory_history", "audit"):
                c.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
            if ledger:
                c.execute("DELETE FROM obligation_decisions WHERE obligation_id IN (SELECT id FROM obligations WHERE user_id=?)", (user_id,))
                c.execute("DELETE FROM obligation_claims WHERE user_id=?", (user_id,))
                c.execute("DELETE FROM obligations WHERE user_id=?", (user_id,))
            for _, sql in triggers:
                c.execute(sql)
            c.commit()
        except BaseException:
            c.rollback()
            raise

    def reset_user(self, user_id: str) -> None:
        """Hard-delete everything for a user (memories, history, audit, obligation ledger). Tests/admin only; not an agent path."""
        with self._lock:
            self._erase_rows(user_id)

    def erase_user(self, user_id: str) -> None:
        """Admin erasure ("right to be forgotten"): everything `reset_user` removes, then ONE tombstone audit row (action `erased`, no
        user text) so that it stays provable that an erasure happened. The append-only triggers of the ledger stay in force for every
        other path: only this method lifts them, inside the transaction."""
        with self._lock:
            self._erase_rows(user_id)
            self.log_audit(AuditEntry(user_id=user_id, actor=Actor.ADMIN, op=OpType.NOOP, allowed=True, action_taken="erased",
                                      reason="erase_user"))

    # ------------------------------------------------------------------ reads

    def get(self, user_id: str, memory_id: str) -> Optional[MemoryRecord]:
        """Return the memory (including soft-deleted ones, see `.deleted`) or None."""
        with self._lock:
            try:
                return _row_to_record(self._fetch(user_id, memory_id))
            except MemoryNotFoundError:
                return None

    def get_label_source(self, user_id: str, memory_id: str) -> str:
        with self._lock:
            return str(self._fetch(user_id, memory_id)["label_source"])

    def list(self, user_id: str, include_deleted: bool = False) -> list[MemoryRecord]:
        sql = "SELECT * FROM memories WHERE user_id=?"
        if not include_deleted:
            sql += " AND deleted=0"
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY rowid", (user_id,)).fetchall()
        return [_row_to_record(r) for r in rows]

    def history(self, user_id: str, memory_id: str) -> list[dict]:
        """All versions of a memory, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT version, text, label, ts, actor, op, evidence, source_turn FROM memory_history"
                " WHERE user_id=? AND memory_id=? ORDER BY rowid",
                (user_id, memory_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def search(
        self, user_id: str, query: str, k: int, min_sim: Optional[float] = None, apply_floor: bool = True, closed_only: bool = False
    ) -> list[tuple[MemoryRecord, float]]:
        """Top-k non-deleted memories of `user_id` by cosine similarity, best first, without hits below `min_similarity`
        (the store's setting) or the explicit `min_sim`, whichever is larger. `apply_floor=False` ignores the store's setting
        (the explicit `min_sim` still applies): for callers that must see every memory, ranked."""
        if k <= 0:
            return []
        qvec = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND "
                + ("deleted=1 AND valid_to IS NOT NULL" if closed_only else "deleted=0") + " ORDER BY rowid", (user_id,)
            ).fetchall()
        if not rows:
            return []
        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        if mat.shape[1] != qvec.shape[0]:
            raise ValueError(
                f"stored embeddings have dim {mat.shape[1]} but embedder produces {qvec.shape[0]}; "
                "the store was built with a different embedder"
            )
        scores = mat @ qvec
        order = np.argsort(-scores, kind="stable")[:k]
        out = [(_row_to_record(rows[i]), float(scores[i])) for i in order]
        floor = max(self.min_similarity if apply_floor else 0.0, min_sim if min_sim is not None else 0.0)
        if floor > 0.0:
            out = [(rec, s) for rec, s in out if s >= floor]
        return out

    # ------------------------------------------------------------------ audit

    def log_audit(self, entry: AuditEntry) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO audit (user_id, ts, actor, op, target_id, proposed_text, allowed,"
                " action_taken, reason, target_label, target_conf, target_score, rationale, source_turn, evidence)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    entry.user_id, _iso(entry.timestamp), entry.actor.value, entry.op.value,
                    entry.memory_id, entry.proposed_text, int(entry.allowed), entry.action_taken,
                    entry.reason, entry.label.value if entry.label else None, entry.confidence,
                    entry.retrieval_score, entry.rationale, entry.source_turn, entry.evidence,
                ),
            )
            return int(cur.lastrowid)

    def audit_log(self, user_id: Optional[str] = None, limit: Optional[int] = None) -> list[AuditEntry]:
        """Most recent entries first. user_id=None returns all users. No limit by default (F23: a silent cap hid audit rows from the
        reports); pass `limit` to cut."""
        sql, args = "SELECT * FROM audit", []
        if user_id is not None:
            sql += " WHERE user_id=?"
            args.append(user_id)
        sql += " ORDER BY id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [
            AuditEntry(
                id=r["id"], timestamp=_dt(r["ts"]), user_id=r["user_id"], actor=Actor(r["actor"]),
                op=OpType(r["op"]), memory_id=r["target_id"], proposed_text=r["proposed_text"],
                allowed=bool(r["allowed"]), action_taken=r["action_taken"], reason=r["reason"],
                label=CriticalityLabel(r["target_label"]) if r["target_label"] else None,
                confidence=r["target_conf"],
                retrieval_score=r["target_score"],
                rationale=r["rationale"], source_turn=r["source_turn"], evidence=r["evidence"],
            )
            for r in rows
        ]
