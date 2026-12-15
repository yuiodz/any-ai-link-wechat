"""SQLite persistence for state, dedup, short-term memory, facts, rate limits, style feedback, and queues."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from src.privacy import redact_sensitive_text


class Database:
    """Thread-safe SQLite store strictly partitioned by contact name."""

    def __init__(self, db_path: str | Path, connect_timeout: float = 30.0) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connect_timeout = max(10.0, float(connect_timeout))
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Open a per-thread SQLite connection; serialize writes under self._lock."""
        if write:
            self._lock.acquire()
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=self.connect_timeout,
                check_same_thread=True,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=15000;")
            yield conn
            if write:
                conn.commit()
        except Exception:
            if conn is not None:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
            raise
        finally:
            if conn is not None:
                conn.close()
            if write:
                self._lock.release()

    @staticmethod
    def _ensure_columns(
        conn: sqlite3.Connection, table: str, columns: list[tuple[str, str]]
    ) -> None:
        existing = {
            str(row["name"])
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_def in columns:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    def _init_schema(self) -> None:
        with self._connect(write=True) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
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
                    created_at REAL NOT NULL,
                    resolved_at REAL NOT NULL DEFAULT 0.0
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
                    created_at REAL NOT NULL,
                    edited_replies_json TEXT NOT NULL DEFAULT '',
                    diff_summary TEXT NOT NULL DEFAULT '',
                    user_instruction TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL DEFAULT 0.0,
                    sent_at REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS style_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contact TEXT NOT NULL,
                    draft_id INTEGER,
                    incoming_text TEXT NOT NULL,
                    original_replies_json TEXT NOT NULL DEFAULT '[]',
                    final_replies_json TEXT NOT NULL DEFAULT '[]',
                    final_reply_text TEXT NOT NULL,
                    was_edited INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_style_feedback_contact
                    ON style_feedback(contact, id DESC);

                CREATE TABLE IF NOT EXISTS system_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._ensure_columns(
                conn,
                "copilot_drafts",
                [
                    ("edited_replies_json", "TEXT NOT NULL DEFAULT ''"),
                    ("diff_summary", "TEXT NOT NULL DEFAULT ''"),
                    ("user_instruction", "TEXT NOT NULL DEFAULT ''"),
                    ("updated_at", "REAL NOT NULL DEFAULT 0.0"),
                    ("sent_at", "REAL NOT NULL DEFAULT 0.0"),
                ],
            )
            self._ensure_columns(
                conn,
                "handoff_queue",
                [
                    ("resolved_at", "REAL NOT NULL DEFAULT 0.0"),
                ],
            )

    @staticmethod
    def _hash_message(contact: str, content: str) -> str:
        normalized = f"{contact.strip()}\n{content.strip()}"
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _set_contact_state_conn(
        conn: sqlite3.Connection, contact: str, status: str, reason: str, updated_at: str
    ) -> None:
        conn.execute(
            """
            INSERT INTO contact_states (contact, status, reason, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(contact) DO UPDATE SET
                status = excluded.status,
                reason = excluded.reason,
                updated_at = excluded.updated_at
            """,
            (contact, status, reason, updated_at),
        )

    # ------------------------------------------------------------------
    # Contact status / pause state
    # ------------------------------------------------------------------
    def get_contact_status(self, contact: str) -> dict[str, str]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT contact, status, reason, updated_at FROM contact_states WHERE contact = ?",
                (contact,),
            ).fetchone()
            if not row:
                return {"contact": contact, "status": "active", "reason": "", "updated_at": ""}
            return dict(row)

    def list_all_contact_states(self) -> dict[str, dict[str, str]]:
        with self._connect(write=False) as conn:
            rows = conn.execute(
                "SELECT contact, status, reason, updated_at FROM contact_states ORDER BY contact ASC"
            ).fetchall()
            return {str(r["contact"]): dict(r) for r in rows}

    def is_contact_paused(self, contact: str) -> bool:
        return self.get_contact_status(contact)["status"] == "paused"

    def pause_contact(self, contact: str, reason: str) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self._connect(write=True) as conn:
            self._set_contact_state_conn(conn, contact, "paused", reason, now_iso)

    def resume_contact(self, contact: str) -> None:
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self._connect(write=True) as conn:
            self._set_contact_state_conn(conn, contact, "active", "", now_iso)

    # ------------------------------------------------------------------
    # Persistent deduplication
    # ------------------------------------------------------------------
    def is_duplicate(
        self, contact: str, content: str, window_seconds: float, now: float | None = None
    ) -> bool:
        ts = time.time() if now is None else now
        cutoff = ts - window_seconds
        msg_hash = self._hash_message(contact, content)
        with self._connect(write=False) as conn:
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
        with self._connect(write=True) as conn:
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
        cutoff = ts - window_seconds
        msg_hash = self._hash_message(contact, content)
        with self._connect(write=True) as conn:
            row = conn.execute(
                """
                SELECT 1 FROM dedup_records
                WHERE contact = ? AND msg_hash = ? AND created_at >= ?
                LIMIT 1
                """,
                (contact, msg_hash, cutoff),
            ).fetchone()
            if row is not None:
                return True
            conn.execute(
                """
                INSERT INTO dedup_records (contact, msg_hash, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (contact, msg_hash, content.strip(), ts),
            )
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
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (contact, sender, direction, msg_type, content, msg_time, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (contact, sender, direction, msg_type, content, actual_msg_time, ts),
            )
            return int(cur.lastrowid)

    def get_recent_messages(self, contact: str, limit: int = 15) -> list[dict]:
        with self._connect(write=False) as conn:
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
        with self._connect(write=False) as conn:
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
        with self._connect(write=True) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO facts (contact, date_str, fact_text, keywords, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (contact, date_str, fact_text.strip(), keywords.strip(), ts),
            )

    def get_all_facts(self, contact: str) -> list[dict]:
        with self._connect(write=False) as conn:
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
    # Style feedback memory (strictly isolated per contact, PII redacted)
    # ------------------------------------------------------------------
    def add_style_feedback(
        self,
        contact: str,
        incoming_text: str,
        final_replies: list[str],
        original_replies: list[str] | None = None,
        draft_id: int | None = None,
        now: float | None = None,
    ) -> int:
        ts = time.time() if now is None else now
        raw_final = [str(item) for item in final_replies]
        raw_original = [str(item) for item in original_replies] if original_replies is not None else []
        was_edited = 1 if (original_replies is not None and raw_final != raw_original) else 0

        redacted_incoming = redact_sensitive_text(incoming_text)
        redacted_original = [redact_sensitive_text(item) for item in raw_original]
        redacted_final = [redact_sensitive_text(item) for item in raw_final]
        final_reply_text = "\n".join(redacted_final)

        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO style_feedback (
                    contact, draft_id, incoming_text,
                    original_replies_json, final_replies_json,
                    final_reply_text, was_edited, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    contact,
                    draft_id,
                    redacted_incoming,
                    json.dumps(redacted_original, ensure_ascii=False),
                    json.dumps(redacted_final, ensure_ascii=False),
                    final_reply_text,
                    was_edited,
                    ts,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_style_feedback(self, contact: str, limit: int = 5) -> list[dict]:
        if limit <= 0:
            return []
        with self._connect(write=False) as conn:
            rows = conn.execute(
                """
                SELECT id, contact, draft_id, incoming_text,
                       original_replies_json, final_replies_json,
                       final_reply_text, was_edited, created_at
                FROM style_feedback
                WHERE contact = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (contact, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    # ------------------------------------------------------------------
    # Rate limits & stats
    # ------------------------------------------------------------------
    def record_reply_event(self, contact: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            conn.execute(
                "INSERT INTO reply_events (contact, sent_at) VALUES (?, ?)",
                (contact, ts),
            )

    def count_recent_replies(
        self, contact: str, window_seconds: float = 3600.0, now: float | None = None
    ) -> int:
        ts = time.time() if now is None else now
        cutoff = ts - window_seconds
        with self._connect(write=False) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM reply_events
                WHERE contact = ? AND sent_at >= ?
                """,
                (contact, cutoff),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_last_reply_time(self, contact: str) -> float | None:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT MAX(sent_at) AS last_ts FROM reply_events WHERE contact = ?",
                (contact,),
            ).fetchone()
            if not row or row["last_ts"] is None:
                return None
            return float(row["last_ts"])

    def get_contact_rate_stats(
        self, contact: str, window_seconds: float = 3600.0, now: float | None = None
    ) -> dict[str, int | float | None]:
        ts = time.time() if now is None else now
        cutoff = ts - window_seconds
        with self._connect(write=False) as conn:
            cnt_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM reply_events
                WHERE contact = ? AND sent_at >= ?
                """,
                (contact, cutoff),
            ).fetchone()
            last_row = conn.execute(
                "SELECT MAX(sent_at) AS last_ts FROM reply_events WHERE contact = ?",
                (contact,),
            ).fetchone()
            last_ts = (
                float(last_row["last_ts"])
                if last_row and last_row["last_ts"] is not None
                else None
            )
            return {
                "replies_last_hour": int(cnt_row["cnt"]) if cnt_row else 0,
                "last_reply_at": last_ts,
            }

    # ------------------------------------------------------------------
    # Handoff queue & unpause
    # ------------------------------------------------------------------
    def enqueue_handoff(
        self, contact: str, layer: str, reason: str, snippet: str, now: float | None = None
    ) -> int:
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO handoff_queue (contact, layer, reason, snippet, status, created_at, resolved_at)
                VALUES (?, ?, ?, ?, 'pending', ?, 0.0)
                """,
                (contact, layer, reason, snippet, ts),
            )
            return int(cur.lastrowid)

    def list_handoffs(self, status: str | None = "pending") -> list[dict]:
        with self._connect(write=False) as conn:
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

    def resolve_handoff(
        self, handoff_id: int, unpause: bool = True, now: float | None = None
    ) -> dict | None:
        ts = time.time() if now is None else now
        now_iso = datetime.fromtimestamp(ts).isoformat(timespec="seconds")
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM handoff_queue WHERE id = ?",
                (handoff_id,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE handoff_queue SET status = 'handled', resolved_at = ? WHERE id = ?",
                (ts, handoff_id),
            )
            if unpause:
                self._set_contact_state_conn(conn, str(row["contact"]), "active", "", now_iso)
            updated = conn.execute(
                "SELECT * FROM handoff_queue WHERE id = ?",
                (handoff_id,),
            ).fetchone()
            return dict(updated) if updated is not None else None

    def unpause_contact(self, contact: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        now_iso = datetime.fromtimestamp(ts).isoformat(timespec="seconds")
        with self._connect(write=True) as conn:
            self._set_contact_state_conn(conn, contact, "active", "", now_iso)
            conn.execute(
                """
                UPDATE handoff_queue
                SET status = 'handled', resolved_at = ?
                WHERE contact = ? AND status = 'pending'
                """,
                (ts, contact),
            )

    # ------------------------------------------------------------------
    # Copilot drafts
    # ------------------------------------------------------------------
    def save_copilot_draft(
        self,
        contact: str,
        incoming_text: str,
        action: str,
        replies: list[str],
        meme_tag: str = "",
        reason: str = "",
        user_instruction: str = "",
        status: str = "draft",
        now: float | None = None,
    ) -> int:
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                INSERT INTO copilot_drafts (
                    contact, incoming_text, action, replies_json,
                    meme_tag, reason, status, created_at,
                    edited_replies_json, diff_summary, user_instruction, updated_at, sent_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', '', ?, ?, 0.0)
                """,
                (
                    contact,
                    incoming_text,
                    action,
                    json.dumps(replies, ensure_ascii=False),
                    meme_tag or "",
                    reason,
                    status,
                    ts,
                    user_instruction,
                    ts,
                ),
            )
            return int(cur.lastrowid)

    def get_copilot_draft(self, draft_id: int) -> dict | None:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM copilot_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_copilot_drafts(
        self, contact: str | None = None, status: str | None = None
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []
        if contact is not None:
            clauses.append("contact = ?")
            params.append(contact)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM copilot_drafts {where_sql} ORDER BY id DESC"
        with self._connect(write=False) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [dict(r) for r in rows]

    def claim_draft_for_send(
        self, draft_id: int, now: float | None = None
    ) -> tuple[str, dict | None]:
        """Atomically transition draft -> sending to prevent double-click duplicate sends."""
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM copilot_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
            if row is None:
                return "not_found", None
            if str(row["status"]) != "draft":
                return "conflict", dict(row)
            conn.execute(
                "UPDATE copilot_drafts SET status = 'sending', updated_at = ? WHERE id = ?",
                (ts, draft_id),
            )
            updated = conn.execute(
                "SELECT * FROM copilot_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
            return "claimed", (dict(updated) if updated is not None else dict(row))

    def claim_draft_for_regenerate(
        self, draft_id: int, now: float | None = None
    ) -> dict[str, Any] | None:
        """Atomically transition draft -> regenerating to prevent concurrent duplicate regenerations."""
        ts = time.time() if now is None else now
        with self._lock:
            with self._connect(write=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE copilot_drafts
                    SET status = 'regenerating', updated_at = ?
                    WHERE id = ? AND status = 'draft'
                    """,
                    (ts, draft_id),
                )
                if cur.rowcount != 1:
                    return None
                row = conn.execute(
                    "SELECT * FROM copilot_drafts WHERE id = ?",
                    (draft_id,),
                ).fetchone()
                return dict(row) if row is not None else None

    def release_draft_claim(self, draft_id: int, now: float | None = None) -> bool:
        """Revert a 'sending' or 'regenerating' draft back to 'draft' on failure/deferral."""
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE copilot_drafts
                SET status = 'draft', updated_at = ?
                WHERE id = ? AND status IN ('sending', 'regenerating')
                """,
                (ts, draft_id),
            )
            return cur.rowcount > 0

    def approve_copilot_draft(
        self,
        draft_id: int,
        edited_replies: list[str] | None = None,
        now: float | None = None,
        interrupted: bool = False,
        sent_count: int | None = None,
    ) -> dict | None:
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM copilot_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
            if row is None:
                return None
            before = json.loads(row["replies_json"] or "[]")
            final_replies = (
                [str(item) for item in edited_replies]
                if edited_replies is not None
                else list(before)
            )
            actual_sent_count = len(final_replies) if sent_count is None else int(sent_count)
            diff_payload = {
                "changed": final_replies != before,
                "before": before,
                "after": final_replies,
                "interrupted": bool(interrupted),
                "sent_count": actual_sent_count,
            }
            conn.execute(
                """
                UPDATE copilot_drafts
                SET status = 'approved',
                    edited_replies_json = ?,
                    diff_summary = ?,
                    updated_at = ?,
                    sent_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(final_replies, ensure_ascii=False),
                    json.dumps(diff_payload, ensure_ascii=False),
                    ts,
                    ts,
                    draft_id,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM copilot_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
            return dict(updated) if updated is not None else None

    def mark_draft_regenerated(
        self, draft_id: int, user_instruction: str = "", now: float | None = None
    ) -> bool:
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE copilot_drafts
                SET status = 'regenerated', user_instruction = ?, updated_at = ?
                WHERE id = ? AND status IN ('draft', 'regenerating')
                """,
                (user_instruction, ts, draft_id),
            )
            return cur.rowcount > 0

    def discard_copilot_draft(self, draft_id: int, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE copilot_drafts
                SET status = 'discarded', updated_at = ?
                WHERE id = ? AND status = 'draft'
                """,
                (ts, draft_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Persistent system flags (emergency stop & runtime UI switches)
    # ------------------------------------------------------------------
    def get_bool_state(self, key: str) -> bool | None:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT value FROM system_state WHERE key = ?",
                (str(key),),
            ).fetchone()
            if row is None:
                return None
            return str(row["value"]).strip().lower() in ("1", "true", "yes", "on")

    def set_bool_state(self, key: str, value: bool, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        val = "1" if value else "0"
        with self._connect(write=True) as conn:
            conn.execute(
                """
                INSERT INTO system_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (str(key), val, ts),
            )

    def get_contact_auto_send_overrides(self) -> dict[str, bool]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT value FROM system_state WHERE key = 'contact_auto_send_overrides'"
            ).fetchone()
            if row is None:
                return {}
            try:
                parsed = json.loads(str(row["value"] or "{}"))
            except Exception:
                return {}
            if not isinstance(parsed, dict):
                return {}
            return {str(k): bool(v) for k, v in parsed.items()}

    def set_contact_auto_send_overrides(
        self, updates: dict[str, bool], now: float | None = None
    ) -> dict[str, bool]:
        ts = time.time() if now is None else now
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT value FROM system_state WHERE key = 'contact_auto_send_overrides'"
            ).fetchone()
            current: dict[str, bool] = {}
            if row is not None:
                try:
                    parsed = json.loads(str(row["value"] or "{}"))
                    if isinstance(parsed, dict):
                        current = {str(k): bool(v) for k, v in parsed.items()}
                except Exception:
                    current = {}
            for k, v in updates.items():
                current[str(k)] = bool(v)
            conn.execute(
                """
                INSERT INTO system_state (key, value, updated_at)
                VALUES ('contact_auto_send_overrides', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(current, ensure_ascii=False), ts),
            )
            return dict(current)

    def is_emergency_stopped(self) -> bool:
        return bool(self.get_bool_state("emergency_stop"))

    def set_emergency_stop(self, stopped: bool, now: float | None = None) -> None:
        self.set_bool_state("emergency_stop", stopped, now=now)
