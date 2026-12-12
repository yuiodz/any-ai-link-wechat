"""Unit and concurrency tests for v2 Config dual-lock/loopback and thread-isolated SQLite Database."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.config import (
    AppConfig,
    ContactConfig,
    LOCKED_MODE,
    WebPanelConfig,
    load_config,
)
from src.db import Database


def test_load_config_v2_defaults_and_loopback_enforcement(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ALLOW_AUTO_SEND", raising=False)
    monkeypatch.delenv("WEB_PANEL_PORT", raising=False)
    monkeypatch.delenv("TWIN_MODE", raising=False)

    cfg = load_config()
    assert cfg.mode == LOCKED_MODE
    assert cfg.web_panel.enabled is True
    assert cfg.web_panel.host == "127.0.0.1"
    assert cfg.web_panel.port == 8765
    assert cfg.wechat.idle_guard_seconds == 8.0
    assert cfg.wechat.park_session == "文件传输助手"
    assert cfg.wechat.clipboard_restore_delay_seconds == 0.3
    assert cfg.visual_layout.right_avatar_x1_ratio == 0.88
    assert cfg.visual_layout.segment_interrupt_bottom_ratio == 0.35
    assert cfg.guardrail.voice_policy == "ask_followup"
    assert "语音通话" in cfg.guardrail.special_handoff_types
    assert cfg.memory.async_fact_extraction is True
    assert cfg.memory.fact_extract_trigger_turns == 6
    assert cfg.memory.style_feedback_limit == 5
    assert cfg.allow_auto_send is False
    assert cfg.emergency_stop is False

    # Direct construction with non-loopback host is forced to 127.0.0.1
    forced_wp = WebPanelConfig(host="0.0.0.0", port=9000)
    assert forced_wp.host == "127.0.0.1"
    assert WebPanelConfig(host="localhost").host == "localhost"
    assert WebPanelConfig(host="::1").host == "::1"

    # YAML with non-loopback host + mode="auto" + WEB_PANEL_PORT env override
    bad_settings = tmp_path / "settings.yaml"
    bad_settings.write_text(
        """
mode: "auto"
web_panel:
  enabled: true
  host: "0.0.0.0"
  port: 8765
memory:
  summary_trigger_turns: 9
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("WEB_PANEL_PORT", "8899")
    cfg2 = load_config(settings_path=bad_settings)
    assert cfg2.mode == LOCKED_MODE
    assert cfg2.web_panel.host == "127.0.0.1"
    assert cfg2.web_panel.port == 8899
    # Legacy summary_trigger_turns used as fallback when fact_extract_trigger_turns is omitted
    assert cfg2.memory.fact_extract_trigger_turns == 9


def test_dual_lock_can_auto_send_checks(tmp_path: Path, monkeypatch) -> None:
    contacts_yaml = tmp_path / "contacts.yaml"
    contacts_yaml.write_text(
        """
contacts:
  阿哲:
    enabled: true
    auto_send: true
  小李:
    enabled: true
    auto_send: false
  禁用好友:
    enabled: false
    auto_send: true
  文件传输助手:
    enabled: true
    auto_send: true
""".strip(),
        encoding="utf-8",
    )

    # 1. Missing ALLOW_AUTO_SEND=true -> everyone False
    monkeypatch.delenv("ALLOW_AUTO_SEND", raising=False)
    cfg_locked = load_config(contacts_path=contacts_yaml)
    assert cfg_locked.allow_auto_send is False
    assert cfg_locked.can_auto_send("阿哲") is False
    assert cfg_locked.can_auto_send("小李") is False

    # 2. ALLOW_AUTO_SEND=true -> only enabled + auto_send + non-system contact is True
    monkeypatch.setenv("ALLOW_AUTO_SEND", "true")
    cfg_unlocked = load_config(contacts_path=contacts_yaml)
    assert cfg_unlocked.allow_auto_send is True
    assert cfg_unlocked.can_auto_send("阿哲") is True
    assert cfg_unlocked.can_auto_send("小李") is False
    assert cfg_unlocked.can_auto_send("禁用好友") is False
    assert cfg_unlocked.can_auto_send("文件传输助手") is False
    assert cfg_unlocked.can_auto_send("不存在的人") is False

    # 3. Emergency stop overrides everything
    cfg_unlocked.emergency_stop = True
    assert cfg_unlocked.can_auto_send("阿哲") is False


def test_db_timeout_wal_and_v1_schema_migration(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "v1_legacy.db"
    # Create an older v1 database without v2 columns/tables
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE copilot_drafts (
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
        CREATE TABLE handoff_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            contact TEXT NOT NULL,
            layer TEXT NOT NULL,
            reason TEXT NOT NULL,
            snippet TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at REAL NOT NULL
        );
        INSERT INTO copilot_drafts (contact, incoming_text, action, replies_json, created_at)
        VALUES ('阿哲', '吃啥', 'reply', '["烧烤"]', 100.0);
        """
    )
    conn.commit()
    conn.close()

    observed_connect_kwargs: list[dict] = []
    real_connect = sqlite3.connect

    def _spy_connect(*args, **kwargs):
        observed_connect_kwargs.append(dict(kwargs))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _spy_connect)
    db = Database(db_file)
    assert db.connect_timeout >= 10.0
    assert observed_connect_kwargs
    assert all(kw.get("timeout", 0) >= 10.0 for kw in observed_connect_kwargs)
    assert all(kw.get("check_same_thread") is True for kw in observed_connect_kwargs)

    # Existing row preserved & new columns migrated cleanly
    draft = db.get_copilot_draft(1)
    assert draft is not None
    assert draft["contact"] == "阿哲"
    assert draft["edited_replies_json"] == ""
    assert draft["user_instruction"] == ""
    assert draft["sent_at"] == 0.0

    # Verify WAL mode active
    with db._connect(write=False) as check_conn:
        jm = check_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(jm).lower() == "wal"


def test_style_feedback_isolation_and_pii_redaction(tmp_path: Path) -> None:
    db = Database(tmp_path / "style.db")

    id1 = db.add_style_feedback(
        contact="阿哲",
        incoming_text="我手机号13812345678，转我500，身份证11010119950101123X",
        original_replies=["收到"],
        final_replies=["打我卡6222021234567890123吧", "花200元买烧烤"],
        draft_id=10,
        now=100.0,
    )
    assert id1 > 0
    db.add_style_feedback(
        contact="阿哲",
        incoming_text="第二条",
        original_replies=["行"],
        final_replies=["行"],
        now=101.0,
    )
    db.add_style_feedback(
        contact="阿哲",
        incoming_text="第三条",
        original_replies=["好"],
        final_replies=["好嘞"],
        now=102.0,
    )
    db.add_style_feedback(
        contact="小李",
        incoming_text="小李的消息",
        original_replies=["好的"],
        final_replies=["好呀"],
        now=103.0,
    )

    azhe_rows = db.get_recent_style_feedback("阿哲", limit=2)
    assert len(azhe_rows) == 2
    assert [r["incoming_text"] for r in azhe_rows] == ["第二条", "第三条"]
    assert azhe_rows[0]["was_edited"] == 0
    assert azhe_rows[1]["was_edited"] == 1

    all_azhe = db.get_recent_style_feedback("阿哲", limit=10)
    first = all_azhe[0]
    assert first["was_edited"] == 1
    assert "13812345678" not in first["incoming_text"]
    assert "11010119950101123X" not in first["incoming_text"]
    assert "[手机号]" in first["incoming_text"]
    assert "[身份证号]" in first["incoming_text"]
    assert "6222021234567890123" not in first["final_reply_text"]
    assert "[银行卡号]" in first["final_reply_text"]
    assert "200元" not in first["final_reply_text"]
    assert "[金额]" in first["final_reply_text"]

    # Strict contact isolation
    xiaoli_rows = db.get_recent_style_feedback("小李", limit=5)
    assert len(xiaoli_rows) == 1
    assert xiaoli_rows[0]["contact"] == "小李"
    assert all(r["contact"] == "阿哲" for r in all_azhe)


def test_draft_claim_approve_release_regenerate_discard_and_handoff(tmp_path: Path) -> None:
    db = Database(tmp_path / "workflow.db")

    d1 = db.save_copilot_draft("阿哲", "今晚吃啥", "reply", ["烧烤", "走起"], meme_tag="笑死", now=10.0)
    d2 = db.save_copilot_draft("阿哲", "几点见", "reply", ["八点"], now=20.0)
    d3 = db.save_copilot_draft("小李", "在吗", "reply", ["在的"], now=30.0)

    assert len(db.list_copilot_drafts()) == 3
    assert len(db.list_copilot_drafts(contact="阿哲", status="draft")) == 2

    # Claim -> release -> re-claim -> approve
    status, _ = db.claim_draft_for_send(9999)
    assert status == "not_found"

    status, claimed = db.claim_draft_for_send(d1, now=15.0)
    assert status == "claimed"
    assert claimed is not None and claimed["status"] == "sending"

    # Second concurrent claim must conflict
    status2, conflict_row = db.claim_draft_for_send(d1, now=16.0)
    assert status2 == "conflict"
    assert conflict_row is not None and conflict_row["status"] == "sending"

    # Release claim reverts to draft
    assert db.release_draft_claim(d1, now=17.0) is True
    assert db.release_draft_claim(d1, now=17.5) is False
    assert db.get_copilot_draft(d1)["status"] == "draft"

    # Claim again then approve with edit
    status3, _ = db.claim_draft_for_send(d1, now=18.0)
    assert status3 == "claimed"
    approved = db.approve_copilot_draft(d1, edited_replies=["老王烧烤走起"], now=19.0)
    assert approved is not None
    assert approved["status"] == "approved"
    diff = json.loads(approved["diff_summary"])
    assert diff["changed"] is True
    assert diff["before"] == ["烧烤", "走起"]
    assert diff["after"] == ["老王烧烤走起"]
    assert diff["sent_count"] == 1
    assert diff["interrupted"] is False

    # Regenerate & discard
    claimed_regen = db.claim_draft_for_regenerate(d2, now=22.0)
    assert claimed_regen is not None
    assert claimed_regen["status"] == "regenerating"
    # Second concurrent regenerate claim must fail
    assert db.claim_draft_for_regenerate(d2, now=22.5) is None
    # Discard must reject non-'draft' rows (e.g. 'regenerating' or 'approved')
    assert db.discard_copilot_draft(d2, now=22.8) is False
    assert db.discard_copilot_draft(d1, now=22.9) is False

    # Release from 'regenerating' -> back to 'draft', then claim again and mark regenerated
    assert db.release_draft_claim(d2, now=23.0) is True
    assert db.get_copilot_draft(d2)["status"] == "draft"
    claimed_regen2 = db.claim_draft_for_regenerate(d2, now=24.0)
    assert claimed_regen2 is not None
    assert db.mark_draft_regenerated(d2, user_instruction="语气更随意一点", now=25.0) is True
    assert db.get_copilot_draft(d2)["status"] == "regenerated"
    assert db.get_copilot_draft(d2)["user_instruction"] == "语气更随意一点"
    # Already regenerated draft cannot be regenerated or discarded again
    assert db.mark_draft_regenerated(d2, user_instruction="again", now=26.0) is False
    assert db.discard_copilot_draft(d2, now=26.5) is False

    assert db.discard_copilot_draft(d3, now=35.0) is True
    assert db.get_copilot_draft(d3)["status"] == "discarded"
    assert db.discard_copilot_draft(d3, now=36.0) is False

    # Handoff resolve + unpause
    db.pause_contact("阿哲", "L1触发")
    h1 = db.enqueue_handoff("阿哲", "L1", "借钱", "借我500", now=50.0)
    assert db.is_contact_paused("阿哲") is True
    resolved = db.resolve_handoff(h1, unpause=True, now=60.0)
    assert resolved is not None
    assert resolved["status"] == "handled"
    assert resolved["resolved_at"] == 60.0
    assert db.is_contact_paused("阿哲") is False

    # unpause_contact clears pending handoffs too
    db.pause_contact("小李", "L2触发")
    db.enqueue_handoff("小李", "L2", "情绪冲突", "别说话", now=70.0)
    db.unpause_contact("小李", now=80.0)
    assert db.is_contact_paused("小李") is False
    assert db.list_handoffs(status="pending") == []

    # Emergency stop & stats
    assert db.is_emergency_stopped() is False
    db.set_emergency_stop(True, now=90.0)
    assert db.is_emergency_stopped() is True
    db.set_emergency_stop(False, now=91.0)
    assert db.is_emergency_stopped() is False

    db.record_reply_event("阿哲", now=1000.0)
    db.record_reply_event("阿哲", now=1010.0)
    stats = db.get_contact_rate_stats("阿哲", window_seconds=3600.0, now=1100.0)
    assert stats == {"replies_last_hour": 2, "last_reply_at": 1010.0}
    states = db.list_all_contact_states()
    assert states["阿哲"]["status"] == "active"


def test_db_concurrent_multithreaded_reads_and_writes(tmp_path: Path) -> None:
    db = Database(tmp_path / "concurrent.db")
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def _web_worker(worker_idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(25):
                did = db.save_copilot_draft(
                    "阿哲", f"msg-{worker_idx}-{i}", "reply", [f"r-{i}"]
                )
                status, _ = db.claim_draft_for_send(did)
                assert status == "claimed"
                db.approve_copilot_draft(did, edited_replies=[f"edited-{i}"])
                db.add_style_feedback(
                    "阿哲",
                    f"in-{worker_idx}-{i}",
                    [f"edited-{i}"],
                    original_replies=[f"r-{i}"],
                    draft_id=did,
                )
                _ = db.list_copilot_drafts(contact="阿哲")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _main_loop_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(40):
                db.add_message("阿哲", "阿哲", "in", "文本", f"hello-{i}", now=1000.0 + i)
                db.check_and_record_dedup("阿哲", f"dedup-{i}", window_seconds=300.0, now=1000.0 + i)
                hid = db.enqueue_handoff("小李", "L1", "test", f"snip-{i}", now=1000.0 + i)
                if i % 5 == 0:
                    db.resolve_handoff(hid, unpause=True, now=1001.0 + i)
                _ = db.get_contact_rate_stats("阿哲")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _fact_extractor_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(40):
                db.add_fact("阿哲", "2026-12-12", f"fact-{i}", keywords="烧烤", now=2000.0 + i)
                _ = db.get_all_facts("阿哲")
                _ = db.get_recent_messages("阿哲", limit=15)
                _ = db.get_recent_style_feedback("阿哲", limit=5)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(_web_worker, 0),
            pool.submit(_web_worker, 1),
            pool.submit(_main_loop_worker),
            pool.submit(_main_loop_worker),
            pool.submit(_fact_extractor_worker),
            pool.submit(_fact_extractor_worker),
        ]
        for fut in futures:
            fut.result()

    assert errors == []
    assert len(db.list_copilot_drafts(contact="阿哲", status="approved")) == 50
    assert len(db.get_recent_style_feedback("阿哲", limit=100)) == 50
    assert len(db.get_all_facts("阿哲")) == 40
    assert db.count_messages("阿哲") == 80


def test_db_rollback_on_error(tmp_path: Path) -> None:
    db = Database(tmp_path / "rollback.db")
    with pytest.raises(sqlite3.OperationalError):
        with db._connect(write=True) as conn:
            conn.execute(
                "INSERT INTO facts (contact, date_str, fact_text, keywords, created_at) VALUES (?, ?, ?, ?, ?)",
                ("阿哲", "2026-12-12", "should_rollback", "", 1.0),
            )
            conn.execute("INSERT INTO nonexistent_table VALUES (1)")
    assert db.get_all_facts("阿哲") == []
