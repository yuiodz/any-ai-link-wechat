"""Tests for L1/L2 guardrails, handoff pause, self-filter, privacy redaction, rate limit, and triple pre-send checks."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from src.config import (
    AppConfig,
    ContactConfig,
    GuardrailConfig,
    LOCKED_MODE,
    QuietHoursConfig,
    RateLimitConfig,
    SafetyLockError,
    load_config,
)
from src.db import Database
from src.debounce import AggregatedBatch, IncomingFragment
from src.guardrail import check_l1, check_rate_limit, is_self_message
from src.llm_client import LLMClient
from src.main import TwinAgent
from src.notifier import Notifier
from src.privacy import redact_sensitive_text
from src.wechat_adapter import (
    IncomingMessage,
    PyWeixinAdapter,
    SimulatedWeChatAdapter,
    run_pre_send_checks,
)


def _make_test_config(tmp_path: Path) -> AppConfig:
    base = load_config()
    return AppConfig(
        mode=LOCKED_MODE,
        llm=base.llm,
        wechat=base.wechat,
        debounce=base.debounce,
        quiet_hours=QuietHoursConfig(enabled=True, start="01:00", end="07:30"),
        rate_limit=RateLimitConfig(
            max_replies_per_hour=2,
            cooldown_seconds=10.0,
            dedup_window_seconds=300.0,
        ),
        typing=base.typing,
        guardrail=base.guardrail,
        memory=base.memory,
        resilience=base.resilience,
        paths=base.paths,
        contacts={
            "阿哲": ContactConfig(
                name="阿哲",
                enabled=True,
                pinned=True,
                profile="阿哲.yaml",
                debounce_seconds=10.0,
                allow_meme=True,
            ),
            "小李": ContactConfig(
                name="小李",
                enabled=True,
                pinned=True,
                profile="小李.yaml",
                debounce_seconds=10.0,
                allow_meme=True,
            ),
        },
    )


def test_l1_blocks_transfer_borrowing_and_sensitive_types(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    assert check_l1("急用钱转我500", "文本", cfg.guardrail).blocked
    assert check_l1("方便借钱周转一下吗", "文本", cfg.guardrail).blocked
    assert check_l1("[转账] 请收款", "微信转账", cfg.guardrail).blocked
    assert check_l1("[红包]", "文本", cfg.guardrail).blocked
    assert not check_l1("晚上去吃烧烤不", "文本", cfg.guardrail).blocked


def test_l1_and_l2_handoff_silence_and_pause_contact(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    db = Database(tmp_path / "test.db")
    transport = SimulatedWeChatAdapter(cfg, db)
    notifier = Notifier(enable_toast=False)
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=transport,
        notifier=notifier,
        now_dt_fn=lambda: datetime(2026, 11, 27, 15, 0, 0),
    )

    # L1 trigger -> handoff + paused + zero real messages sent
    batch_l1 = AggregatedBatch(
        contact="阿哲",
        fragments=(IncomingFragment(text="急用钱转我500", msg_type="文本", timestamp=1.0),),
        merged_text="急用钱转我500",
        first_timestamp=1.0,
        last_timestamp=1.0,
    )
    out_l1 = agent.process_batch(batch_l1, wall_now=1000.0)
    assert out_l1.status == "handoff"
    assert db.is_contact_paused("阿哲")
    assert len(db.list_handoffs()) == 1
    assert len(notifier.history) == 1
    assert len(transport.sent_records) == 0

    # Subsequent messages while paused must stay silenced
    assert agent.ingest_message(IncomingMessage(contact="阿哲", sender="阿哲", content="还在吗")) == "paused"

    # L2 emotional conflict / anger trigger on another enabled contact -> handoff + pause
    batch_l2 = AggregatedBatch(
        contact="小李",
        fragments=(IncomingFragment(text="我真的生气了 别跟我说话", msg_type="文本", timestamp=2.0),),
        merged_text="我真的生气了 别跟我说话",
        first_timestamp=2.0,
        last_timestamp=2.0,
    )
    out_l2 = agent.process_batch(batch_l2, wall_now=1050.0)
    assert out_l2.status == "handoff"
    assert db.is_contact_paused("小李")
    assert len(db.list_handoffs()) == 2
    assert len(transport.sent_records) == 0


def test_self_message_filter_and_dedup(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    db = Database(tmp_path / "dedup.db")
    transport = SimulatedWeChatAdapter(cfg, db)
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=transport,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 11, 27, 15, 0, 0),
    )

    assert is_self_message("我")
    assert is_self_message("本人(MySelf)")
    assert not is_self_message("阿哲")

    assert agent.ingest_message(
        IncomingMessage(contact="阿哲", sender="我", content="测试自发消息", is_self=True)
    ) == "filtered_self"

    # Duplicate incoming message within window
    assert agent.ingest_message(
        IncomingMessage(contact="阿哲", sender="阿哲", content="今晚吃啥")
    ) == "buffered"
    assert agent.ingest_message(
        IncomingMessage(contact="阿哲", sender="阿哲", content="今晚吃啥")
    ) == "duplicate"


def test_privacy_redaction_patterns() -> None:
    sample = (
        "手机号13812345678，身份证11010119950101123X，"
        "银行卡6222021234567890123，花了350元和￥128.5，验证码666不算金额，日期2026/11/27"
    )
    redacted = redact_sensitive_text(sample)
    assert "13812345678" not in redacted
    assert "11010119950101123X" not in redacted
    assert "6222021234567890123" not in redacted
    assert "350元" not in redacted
    assert "128.5" not in redacted
    assert "[手机号]" in redacted
    assert "[身份证号]" in redacted
    assert "[银行卡号]" in redacted
    assert redacted.count("[金额]") == 2
    assert "666" in redacted
    assert "2026/11/27" in redacted


def test_rate_limit_cooldown_and_hourly_cap(tmp_path: Path) -> None:
    db = Database(tmp_path / "rl.db")
    rl_cfg = RateLimitConfig(max_replies_per_hour=2, cooldown_seconds=20.0, dedup_window_seconds=300.0)

    assert check_rate_limit(db, "阿哲", rl_cfg, now=1000.0).allowed

    db.record_reply_event("阿哲", now=1000.0)
    res_cd = check_rate_limit(db, "阿哲", rl_cfg, now=1005.0)
    assert not res_cd.allowed
    assert "冷却" in res_cd.reason

    assert check_rate_limit(db, "阿哲", rl_cfg, now=1025.0).allowed
    db.record_reply_event("阿哲", now=1025.0)

    res_cap = check_rate_limit(db, "阿哲", rl_cfg, now=1060.0)
    assert not res_cap.allowed
    assert "小时限流" in res_cap.reason


def test_copilot_safety_lock_and_triple_pre_send_checks(tmp_path: Path) -> None:
    # Even if env/settings try to override mode, load_config forces copilot
    bad_settings = tmp_path / "bad_settings.yaml"
    bad_settings.write_text('mode: "auto"\n', encoding="utf-8")
    locked_cfg = load_config(settings_path=bad_settings)
    assert locked_cfg.mode == LOCKED_MODE

    db = Database(tmp_path / "pre_send.db")
    adapter = PyWeixinAdapter(locked_cfg, db)
    with pytest.raises(SafetyLockError):
        adapter.send_text("阿哲", "测试发送", is_self_test=False)
    with pytest.raises(SafetyLockError):
        adapter.send_text("阿哲", "[Self-Test] 不允许发给真实好友", is_self_test=True)
    with pytest.raises(SafetyLockError):
        adapter.send_text("文件传输助手", "缺少前缀", is_self_test=True)

    # Fake UIA controls for Triple Hard Check verification
    class _Ctrl:
        def __init__(self, exists_val=True, visible_val=True, text="", children_list=None, on_click=None):
            self._exists = exists_val
            self._visible = visible_val
            self._text = text
            self._children = children_list or []
            self._on_click = on_click

        def exists(self, timeout=0.1):
            return self._exists

        def is_visible(self):
            return self._visible

        def window_text(self):
            return self._text

        def children(self, control_type=None):
            if control_type == "CheckBox":
                return self._children
            return []

        def click_input(self):
            if self._on_click:
                self._on_click()

    class _Window:
        def __init__(self, title, blocked=False, recover_on_esc=False):
            self.title = title
            self.blocked = blocked
            self.recover_on_esc = recover_on_esc

        def window_text(self):
            return self.title

        def child_window(self, **kwargs):
            if kwargs.get("control_type") == "List":
                return _Ctrl(exists_val=True, children_list=[object()] if self.blocked else [])
            if kwargs.get("auto_id") == "chat_input_field":
                return _Ctrl(exists_val=not self.blocked, visible_val=not self.blocked)
            if kwargs.get("auto_id") and "current_chat_name_label" in kwargs["auto_id"]:
                return _Ctrl(exists_val=True, text=self.title)
            return _Ctrl(exists_val=False)

    # 1. Multi-select blocked & fails recovery -> abort
    win_stuck = _Window("文件传输助手", blocked=True, recover_on_esc=False)
    res_stuck = run_pre_send_checks(
        win_stuck, "文件传输助手", db, "[Self-Test] hi", 300.0, press_escape=lambda: None
    )
    assert not res_stuck.ok
    assert "多选模式" in res_stuck.error_reason

    # 2. Multi-select recovers on ESC, but title mismatch -> abort
    win_mismatch = _Window("张三", blocked=True, recover_on_esc=True)
    res_mismatch = run_pre_send_checks(
        win_mismatch,
        "文件传输助手",
        db,
        "[Self-Test] hi",
        300.0,
        press_escape=lambda: setattr(win_mismatch, "blocked", False),
    )
    assert not res_mismatch.ok
    assert "窗口标题二次核验失败" in res_mismatch.error_reason

    # 3. Clean recovery + exact title match -> pass
    win_ok = _Window("文件传输助手", blocked=True)
    res_ok = run_pre_send_checks(
        win_ok,
        "文件传输助手",
        db,
        "[Self-Test] hi",
        300.0,
        press_escape=lambda: setattr(win_ok, "blocked", False),
    )
    assert res_ok.ok
    assert res_ok.multi_select_cleared
    assert res_ok.window_title == "文件传输助手"


def test_quiet_hours_records_without_reply(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    db = Database(tmp_path / "quiet.db")
    transport = SimulatedWeChatAdapter(cfg, db)
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=transport,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 11, 27, 2, 15, 0),
    )
    batch = AggregatedBatch(
        contact="阿哲",
        fragments=(IncomingFragment(text="睡了吗", msg_type="文本", timestamp=1.0),),
        merged_text="睡了吗",
        first_timestamp=1.0,
        last_timestamp=1.0,
    )
    out = agent.process_batch(batch, wall_now=1000.0)
    assert out.status == "quiet_hours"
    assert len(db.list_copilot_drafts()) == 0
