"""SQLite persistence for state, dedup, short-term memory, facts, rate limits, and queues."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator


class Database:
    """Thread-safe SQLite store strictly partitioned by contact name."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS contact_states (
                    contact TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'active',
                    reason TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dedup_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact TEXT NOT NULL,
                    msg_hash TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_dedup_lookup
                    ON dedup_records(contact, msg_hash, created_at);

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    msg_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    msg_time TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_contact
                    ON messages(contact, id);

                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    fact_text TEXT NOT NULL,
                    keywords TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    UNIQUE(contact, date_str, fact_text)
                );
                CREATE INDEX IF NOT EXISTS idx_facts_contact
                    ON facts(contact, id);

                CREATE TABLE IF NOT EXISTS reply_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact TEXT NOT NULL,
                    sent_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reply_events_contact
                    ON reply_events(contact, sent_at);

                CREATE TABLE IF NOT EXISTS handoff_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact TEXT NOT NULL,
                    layer TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS copilot_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact TEXT NOT NULL,
                    incoming_text TEXT NOT NULL,
                    action TEXT NOT NULL,
                    replies_json TEXT NOT NULL,
                    meme_tag TEXT DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at REAL NOT NULL
                );
                """
            )

    @staticmethod
    def _hash_message(contact: str, content: str) -> str:
        normalized = f"{contact.strip()}\n{content.strip()}"
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Contact status / pause state
    # ------------------------------------------------------------------
    def get_contact_status(self, contact: str) -> dict[str, str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT contact, status, reason, updated_at FROM contact_states WHERE contact = ?",
                (contact,),
            ).fetchone()
            if not row:
                return {"contact": contact, "status": "active", "reason": "", "updated_at": ""}
            return dict(row)

    def is_contact_paused(self, contact: str) -> bool:
        return self.get_contact_status(contact)["status"] == "paused"

    def pause_contact(self, contact: str, reason: str) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO contact_states (contact, status, reason, updated_at)
                VALUES (?, 'paused', ?, ?)
                ON CONFLICT(contact) DO UPDATE SET
                    status = 'paused',
                    reason = excluded.reason,
                    updated_at = excluded.updated_at
                """,
                (contact, reason, now_iso),
            )

    def resume_contact(self, contact: str) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO contact_states (contact, status, reason, updated_at)
                VALUES (?, 'active', '', ?)
                ON CONFLICT(contact) DO UPDATE SET
                    status = 'active',
                    reason = '',
                    updated_at = excluded.updated_at
                """,
                (contact, now_iso),
            )

    # ------------------------------------------------------------------
    # Persistent deduplication
    # ------------------------------------------------------------------
    def is_duplicate(
        self, contact: str, content: str, window_seconds: float, now: float | None = None
    ) -> bool:
        ts = time.time() if now is None else now
        cutoff = ts - window_seconds
        msg_hash = self._hash_message(contact, content)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM dedup_records
                WHERE contact = ? AND msg_hash = ? AND created_at >= ?
                LIMIT 1
                """,
                (contact, msg_hash, cutoff),
            ).fetchone()
            return row is not None

    def record_dedup(self, contact: str, content: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        msg_hash = self._hash_message(contact, content)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dedup_records (contact, msg_hash, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (contact, msg_hash, content.strip(), ts),
            )

    def check_and_record_dedup(
        self, contact: str, content: str, window_seconds: float, now: float | None = None
    ) -> bool:
        """Atomically check duplicate within window and record if new. Returns True if duplicate."""
        ts = time.time() if now is None else now
        with self._lock:
            if self.is_duplicate(contact, content, window_seconds, now=ts):
                return True
            self.record_dedup(contact, content, now=ts)
            return False

    # ------------------------------------------------------------------
    # Short-term sliding window messages
    # ------------------------------------------------------------------
    def add_message(
        self,
        contact: str,
        sender: str,
        direction: str,
        msg_type: str,
        content: str,
        msg_time: str = "",
        now: float | None = None,
    ) -> int:
        ts = time.time() if now is None else now
        actual_msg_time = msg_time or datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (contact, sender, direction, msg_type, content, msg_time, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (contact, sender, direction, msg_type, content, actual_msg_time, ts),
            )
            return int(cur.lastrowid)

    def get_recent_messages(self, contact: str, limit: int = 15) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, contact, sender, direction, msg_type, content, msg_time, created_at
                FROM messages
                WHERE contact = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (contact, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def count_messages(self, contact: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE contact = ?",
                (contact,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    # ------------------------------------------------------------------
    # Long-term fact memory (strictly isolated per contact)
    # ------------------------------------------------------------------
    def add_fact(
        self,
        contact: str,
        date_str: str,
        fact_text: str,
        keywords: str = "",
        now: float | None = None,
    ) -> None:
        ts = time.time() if now is None else now
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO facts (contact, date_str, fact_text, keywords, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (contact, date_str, fact_text.strip(), keywords.strip(), ts),
            )

    def get_all_facts(self, contact: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, contact, date_str, fact_text, keywords, created_at
                FROM facts
                WHERE contact = ?
                ORDER BY date_str DESC, id DESC
                """,
                (contact,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Rate limits
    # ------------------------------------------------------------------
    def record_reply_event(self, contact: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO reply_events (contact, sent_at) VALUES (?, ?)",
                (contact, ts),
            )

    def count_recent_replies(
        self, contact: str, window_seconds: float = 3600.0, now: float | None = None
    ) -> int:
        ts = time.time() if now is None else now
        cutoff = ts - window_seconds
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM reply_events
                WHERE contact = ? AND sent_at >= ?
                """,
                (contact, cutoff),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_last_reply_time(self, contact: str) -> float | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(sent_at) AS last_ts FROM reply_events WHERE contact = ?",
                (contact,),
            ).fetchone()
            if not row or row["last_ts"] is None:
                return None
            return float(row["last_ts"])

    # ------------------------------------------------------------------
    # Handoff queue and copilot drafts
    # ------------------------------------------------------------------
    def enqueue_handoff(
        self, contact: str, layer: str, reason: str, snippet: str, now: float | None = None
    ) -> int:
        ts = time.time() if now is None else now
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO handoff_queue (contact, layer, reason, snippet, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (contact, layer, reason, snippet, ts),
            )
            return int(cur.lastrowid)

    def list_handoffs(self, status: str | None = "pending") -> list[dict]:
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM handoff_queue ORDER BY id DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM handoff_queue WHERE status = ? ORDER BY id DESC",
                    (status,),
                ).fetchall()
            return [dict(r) for r in rows]

    def save_copilot_draft(
        self,
        contact: str,
        incoming_text: str,
        action: str,
        replies: list[str],
        meme_tag: str = "",
        reason: str = "",
        now: float | None = None,
    ) -> int:
        ts = time.time() if now is None else now
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO copilot_drafts
                    (contact, incoming_text, action, replies_json, meme_tag, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'draft', ?)
                """,
                (
                    contact,
                    incoming_text,
                    action,
                    json.dumps(replies, ensure_ascii=False),
                    meme_tag or "",
                    reason,
                    ts,
                ),
            )
            return int(cur.lastrowid)

    def list_copilot_drafts(self, contact: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if contact is None:
                rows = conn.execute("SELECT * FROM copilot_drafts ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM copilot_drafts WHERE contact = ? ORDER BY id DESC",
                    (contact,),
                ).fetchall()
            return [dict(r) for r in rows]
