"""Tests for Milestone M4: Web Copilot Console APIs, loopback binding, dual-lock auto-send, and deliverables."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from src.config import AppConfig, ContactConfig, LOCKED_MODE, PathsConfig, load_config
from src.db import Database
from src.debounce import AggregatedBatch, IncomingFragment
from src.main import TwinAgent, main
from src.notifier import Notifier
from src.visual_adapter import SegmentedSendResult, WindowRect
from src.web_panel import WebPanelServer
from src.wechat_adapter import (
    IncomingMessage,
    SimulatedWeChatAdapter,
    UserBusyDeferredError,
    WindowOccludedError,
)


def _make_m4_config(
    tmp_path: Path,
    *,
    allow_auto_send: bool = False,
    azhe_auto_send: bool = False,
    xiaoli_auto_send: bool = False,
    xiaoli_voice_policy: str = "",
    emergency_stop: bool = False,
) -> AppConfig:
    base = load_config()
    memes_dir = tmp_path / "memes"
    memes_dir.mkdir(parents=True, exist_ok=True)
    meme_file = memes_dir / "laugh.png"
    # Minimal valid PNG header+payload bytes for HTTP serving check
    meme_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake")

    memes_index = memes_dir / "index.yaml"
    memes_index.write_text(
        """
memes:
  laugh_cry:
    file: "memes/laugh.png"
    tags:
      - "笑死"
    caption: "笑死"
""".strip(),
        encoding="utf-8",
    )
    # Also create an outside file to test path traversal protection
    outside_file = tmp_path / "secret.png"
    outside_file.write_bytes(b"\x89PNG\r\n\x1a\nsecret")

    contacts = {
        "阿哲": ContactConfig(
            name="阿哲",
            enabled=True,
            pinned=True,
            relationship="死党",
            profile="阿哲.yaml",
            debounce_seconds=10.0,
            allow_meme=True,
            auto_send=azhe_auto_send,
        ),
        "小李": ContactConfig(
            name="小李",
            enabled=True,
            pinned=True,
            relationship="朋友",
            profile="小李.yaml",
            debounce_seconds=10.0,
            allow_meme=True,
            auto_send=xiaoli_auto_send,
            voice_policy=xiaoli_voice_policy,
        ),
    }
    paths = PathsConfig(
        db_path=tmp_path / "app.db",
        profiles_dir=tmp_path / "profiles",
        memes_index=memes_index,
        log_dir=tmp_path / "logs",
    )
    paths.profiles_dir.mkdir(parents=True, exist_ok=True)
    paths.log_dir.mkdir(parents=True, exist_ok=True)

    return replace(
        base,
        mode=LOCKED_MODE,
        contacts=contacts,
        paths=paths,
        allow_auto_send=allow_auto_send,
        emergency_stop=emergency_stop,
    )


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), {k.lower(): v for k, v in err.headers.items()}, err.read()


def _make_batch(contact: str, text: str, msg_type: str = "文本") -> AggregatedBatch:
    return AggregatedBatch(
        contact=contact,
        fragments=(IncomingFragment(text=text, msg_type=msg_type, timestamp=1.0),),
        merged_text=text,
        first_timestamp=1.0,
        last_timestamp=1.0,
    )


def test_web_panel_binds_strictly_loopback_and_serves_all_endpoints(tmp_path: Path) -> None:
    cfg = _make_m4_config(tmp_path, allow_auto_send=False)
    # Fix meme_file relative path resolution by pointing MemeLibrary project_root=tmp_path
    db = Database(cfg.paths.db_path)
    transport = SimulatedWeChatAdapter(cfg, db)
    transport.last_hwnd = 43210
    transport.last_rect = WindowRect(100, 100, 1000, 750)
    transport.last_window_status = (True, "")
    transport.last_scan_time = 1700000000.0
    transport._get_idle_seconds = lambda: 15.2  # type: ignore[attr-defined]

    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=transport,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    # Reload memes with project_root=tmp_path so memes/laugh.png resolves under memes_dir
    from src.vision import MemeLibrary

    agent.memes = MemeLibrary(cfg.paths.memes_index, project_root=tmp_path)

    # Passing 0.0.0.0 MUST be coerced to 127.0.0.1
    server = WebPanelServer(agent=agent, host="0.0.0.0", port=0)
    server.start()
    try:
        assert server.host == "127.0.0.1"
        assert server.httpd.server_address[0] == "127.0.0.1"
        assert server.base_url.startswith("http://127.0.0.1:")
        assert server.port > 0

        # 1. GET / returns single-file HTML5 dashboard without CDN
        st, hdrs, body = _http_request(f"{server.base_url}/")
        assert st == 200
        assert "text/html" in hdrs["content-type"]
        html = body.decode("utf-8")
        assert "WeChat Twin Copilot" in html
        assert "https://cdn." not in html

        # 2. Seed draft + handoff + meme draft
        out = agent.process_batch(_make_batch("阿哲", "晚上去老王烧烤不"), wall_now=1000.0)
        assert out.status == "copilot_draft"

        d_meme_id = db.save_copilot_draft(
            contact="阿哲",
            incoming_text="[动画表情]",
            action="reply_with_meme",
            replies=["笑死 你哪偷的图"],
            meme_tag="笑死",
            reason="接梗",
            now=1001.0,
        )
        d_discard_id = db.save_copilot_draft(
            contact="小李",
            incoming_text="在吗",
            action="reply",
            replies=["在的"],
            reason="闲聊",
            now=1002.0,
        )

        # GET /api/health & /api/state & /api/drafts
        st, _, raw = _http_request(f"{server.base_url}/api/health")
        assert st == 200
        health = json.loads(raw.decode("utf-8"))
        assert health["hwnd"] == 43210
        assert health["window_rect"]["width"] == 900
        assert health["window_ok"] is True
        assert health["user_idle_seconds"] == 15.2
        assert health["user_is_idle"] is True
        assert health["mode"] == "copilot"
        assert health["allow_auto_send_env"] is False
        assert health["emergency_stop"] is False
        assert "阿哲" in health["contacts"]

        st, _, raw = _http_request(f"{server.base_url}/api/state")
        assert st == 200
        state_payload = json.loads(raw.decode("utf-8"))
        assert len(state_payload["drafts"]) == 3

        st, _, raw = _http_request(f"{server.base_url}/api/drafts?status=draft")
        assert st == 200
        drafts_list = json.loads(raw.decode("utf-8"))["drafts"]
        assert len(drafts_list) == 3
        first_draft_id = drafts_list[-1]["id"]

        # 3. Approve errors: 404 missing, 400 empty replies
        st, _, raw = _http_request(f"{server.base_url}/api/drafts/99999/approve", method="POST", payload={})
        assert st == 404
        assert json.loads(raw.decode("utf-8"))["error"] == "draft_not_found"

        st, _, raw = _http_request(
            f"{server.base_url}/api/drafts/{first_draft_id}/approve",
            method="POST",
            payload={"replies": ["   ", "。", ""]},
        )
        assert st == 400
        assert json.loads(raw.decode("utf-8"))["error"] == "empty_replies"
        assert db.get_copilot_draft(first_draft_id)["status"] == "draft"

        # 4. Approve with edited reply containing PII -> sends via transport, writes redacted style_feedback
        st, _, raw = _http_request(
            f"{server.base_url}/api/drafts/{first_draft_id}/approve",
            method="POST",
            payload={"replies": ["老王烧烤走起 电话13812345678 花了200元。"]},
        )
        assert st == 200
        approve_res = json.loads(raw.decode("utf-8"))
        assert approve_res["ok"] is True
        assert approve_res["draft"]["status"] == "approved"
        assert len(transport.sent_records) == 1
        assert transport.sent_records[0].payload == "老王烧烤走起 电话13812345678 花了200元"

        fb = db.get_recent_style_feedback("阿哲", limit=5)
        assert len(fb) == 1
        assert fb[0]["was_edited"] == 1
        assert "13812345678" not in fb[0]["final_reply_text"]
        assert "[手机号]" in fb[0]["final_reply_text"]
        assert "[金额]" in fb[0]["final_reply_text"]

        # Re-approve same draft -> 409 conflict
        st, _, raw = _http_request(
            f"{server.base_url}/api/drafts/{first_draft_id}/approve",
            method="POST",
            payload={},
        )
        assert st == 409
        assert json.loads(raw.decode("utf-8"))["error"] == "draft_not_pending"

        # 5. Regenerate draft with user instruction
        st, _, raw = _http_request(
            f"{server.base_url}/api/drafts/{d_meme_id}/regenerate",
            method="POST",
            payload={"instruction": "简短点"},
        )
        assert st == 200
        regen_res = json.loads(raw.decode("utf-8"))
        assert regen_res["ok"] is True
        assert regen_res["draft"]["id"] != d_meme_id
        assert regen_res["draft"]["user_instruction"] == "简短点"
        assert db.get_copilot_draft(d_meme_id)["status"] == "regenerated"

        # Regenerating old draft again -> 409
        st, _, _ = _http_request(
            f"{server.base_url}/api/drafts/{d_meme_id}/regenerate",
            method="POST",
            payload={"instruction": "再改"},
        )
        assert st == 409

        # 6. Discard draft
        st, _, raw = _http_request(
            f"{server.base_url}/api/drafts/{d_discard_id}/discard",
            method="POST",
            payload={},
        )
        assert st == 200
        assert db.get_copilot_draft(d_discard_id)["status"] == "discarded"

        # 7. Handoffs & Chinese contact unpause
        out_h = agent.process_batch(_make_batch("阿哲", "急用钱转我500"), wall_now=1200.0)
        assert out_h.status == "handoff"
        assert db.is_contact_paused("阿哲") is True

        st, _, raw = _http_request(f"{server.base_url}/api/handoffs?status=pending")
        assert st == 200
        handoffs = json.loads(raw.decode("utf-8"))["handoffs"]
        assert len(handoffs) == 1
        hid = handoffs[0]["id"]

        st, _, raw = _http_request(
            f"{server.base_url}/api/handoffs/{hid}/resolve",
            method="POST",
            payload={"unpause": True},
        )
        assert st == 200
        assert json.loads(raw.decode("utf-8"))["handoff"]["status"] == "handled"
        assert db.is_contact_paused("阿哲") is False

        # Test UTF-8 encoded Chinese contact unpause endpoint directly
        db.pause_contact("阿哲", "manual test")
        assert db.is_contact_paused("阿哲") is True
        encoded_name = urllib.parse.quote("阿哲", safe="")
        st, _, raw = _http_request(
            f"{server.base_url}/api/contacts/{encoded_name}/unpause",
            method="POST",
            payload={},
        )
        assert st == 200
        assert db.is_contact_paused("阿哲") is False

        # 8. Emergency stop endpoint
        st, _, raw = _http_request(
            f"{server.base_url}/api/emergency-stop",
            method="POST",
            payload={"stopped": True},
        )
        assert st == 200
        assert json.loads(raw.decode("utf-8"))["emergency_stop"] is True
        assert db.is_emergency_stopped() is True
        assert cfg.emergency_stop is True

        st, _, raw = _http_request(
            f"{server.base_url}/api/emergency-stop",
            method="POST",
            payload={"stopped": False},
        )
        assert st == 200
        assert json.loads(raw.decode("utf-8"))["emergency_stop"] is False
        assert db.is_emergency_stopped() is False

        # 9. /api/meme serving + 404 safety check
        meme_tag_q = urllib.parse.quote("笑死", safe="")
        st, hdrs, meme_bytes = _http_request(f"{server.base_url}/api/meme?tag={meme_tag_q}")
        assert st == 200
        assert hdrs["content-type"] == "image/png"
        assert meme_bytes.startswith(b"\x89PNG")

        st, _, _ = _http_request(f"{server.base_url}/api/meme?tag=nonexistent_tag")
        assert st == 404

        # Inject an entry outside memes_dir and verify /api/meme blocks it with 404
        from src.vision import MemeEntry

        agent.memes.entries.append(
            MemeEntry(
                meme_id="escape",
                file_path=tmp_path / "secret.png",
                tags=("越权",),
            )
        )
        esc_q = urllib.parse.quote("越权", safe="")
        st, _, _ = _http_request(f"{server.base_url}/api/meme?tag={esc_q}")
        assert st == 404
    finally:
        server.stop()
        agent.shutdown(wait=True)


def test_web_approve_deferral_reverts_draft_and_handles_segment_interrupt(
    tmp_path: Path,
) -> None:
    cfg = _make_m4_config(tmp_path)
    db = Database(cfg.paths.db_path)

    class _FakeSegmentTransport(SimulatedWeChatAdapter):
        def __init__(self, cfg_obj: AppConfig, db_obj: Database) -> None:
            super().__init__(cfg_obj, db_obj)
            self.fail_next = True
            self.sent_segments_calls: list[list[str]] = []

        def send_segments(
            self,
            contact: str,
            replies: list[str],
            delays: list[float] | None = None,
            *,
            meme_path: Path | None = None,
            copilot_approved: bool = False,
            is_self_test: bool = False,
            sleep_fn=None,
        ) -> SegmentedSendResult:
            self.sent_segments_calls.append(list(replies))
            if self.fail_next:
                raise WindowOccludedError("窗口被遮挡(85%)")
            self.sent_records.append(
                # Only first segment was actually sent before friend interrupted
                type("Rec", (), {"contact": contact, "kind": "text", "payload": replies[0]})()
            )
            return SegmentedSendResult(
                sent_count=1,
                interrupted=True,
                remaining_replies=tuple(replies[1:]),
                new_incoming=IncomingMessage(
                    contact=contact,
                    sender=contact,
                    content="等下先别来",
                    msg_type="文本",
                ),
            )

    transport = _FakeSegmentTransport(cfg, db)
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=transport,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    server = WebPanelServer(agent=agent, host="127.0.0.1", port=0)
    server.start()
    try:
        did = db.save_copilot_draft(
            contact="阿哲",
            incoming_text="晚上出去吗",
            action="reply",
            replies=["第一句", "第二句", "第三句"],
            reason="测试分段",
            now=100.0,
        )

        # 1. Occluded window defers with 0 sent -> HTTP 409 and draft MUST revert to 'draft'
        st, _, raw = _http_request(
            f"{server.base_url}/api/drafts/{did}/approve",
            method="POST",
            payload={},
        )
        assert st == 409
        assert "遮挡" in json.loads(raw.decode("utf-8"))["error"]
        assert db.get_copilot_draft(did)["status"] == "draft"

        # 2. Retry succeeds on segment 0 then interrupts before segment 1 -> 200, partial feedback & re-queue
        transport.fail_next = False
        st, _, raw = _http_request(
            f"{server.base_url}/api/drafts/{did}/approve",
            method="POST",
            payload={},
        )
        assert st == 200
        res = json.loads(raw.decode("utf-8"))
        assert res["ok"] is True
        assert res["interrupted"] is True
        assert res["sent_count"] == 1
        assert res["draft"]["status"] == "approved"
        diff = json.loads(res["draft"]["diff_summary"])
        assert diff["interrupted"] is True
        assert diff["sent_count"] == 1
        assert diff["after"] == ["第一句"]

        # New incoming message from friend was re-queued into debouncer
        pending_batches = agent.debouncer.pop_ready(now=1e12)
        assert len(pending_batches) == 1
        assert pending_batches[0].contact == "阿哲"
        assert "等下先别来" in pending_batches[0].merged_text
    finally:
        server.stop()
        agent.shutdown(wait=True)


def test_dual_lock_auto_send_emergency_stop_and_special_routing(tmp_path: Path) -> None:
    # 1. Missing ALLOW_AUTO_SEND -> contact with auto_send=True stays copilot_draft
    cfg1 = _make_m4_config(tmp_path / "c1", allow_auto_send=False, azhe_auto_send=True)
    db1 = Database(cfg1.paths.db_path)
    t1 = SimulatedWeChatAdapter(cfg1, db1)
    a1 = TwinAgent(cfg1, db1, t1, notifier=Notifier(enable_toast=False), now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0))
    try:
        out1 = a1.process_batch(_make_batch("阿哲", "今晚吃啥"), wall_now=1000.0)
        assert out1.status == "copilot_draft"
        assert len(t1.sent_records) == 0
    finally:
        a1.shutdown(wait=True)

    # 2. ALLOW_AUTO_SEND=true, contact.auto_send=False -> copilot_draft
    cfg2 = _make_m4_config(tmp_path / "c2", allow_auto_send=True, azhe_auto_send=False)
    db2 = Database(cfg2.paths.db_path)
    t2 = SimulatedWeChatAdapter(cfg2, db2)
    a2 = TwinAgent(cfg2, db2, t2, notifier=Notifier(enable_toast=False), now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0))
    try:
        out2 = a2.process_batch(_make_batch("阿哲", "今晚吃啥"), wall_now=1000.0)
        assert out2.status == "copilot_draft"
        assert len(t2.sent_records) == 0
    finally:
        a2.shutdown(wait=True)

    # 3. Both True -> ONLY 阿哲 auto-sends; 小李 (auto_send=False) stays copilot_draft; Emergency Stop reverts 阿哲
    cfg3 = _make_m4_config(
        tmp_path / "c3",
        allow_auto_send=True,
        azhe_auto_send=True,
        xiaoli_auto_send=False,
        xiaoli_voice_policy="handoff",
    )
    db3 = Database(cfg3.paths.db_path)
    t3 = SimulatedWeChatAdapter(cfg3, db3)
    a3 = TwinAgent(cfg3, db3, t3, notifier=Notifier(enable_toast=False), now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0))
    try:
        out_azhe = a3.process_batch(_make_batch("阿哲", "今晚吃啥"), wall_now=1000.0)
        assert out_azhe.status == "auto_sent"
        assert len(t3.sent_records) == 2  # ["走起啊", "七点半老王那见"]

        out_xiaoli = a3.process_batch(_make_batch("小李", "今晚吃啥"), wall_now=1000.0)
        assert out_xiaoli.status == "copilot_draft"
        assert len(t3.sent_records) == 2

        # Activate global emergency stop -> 阿哲 reverts to copilot_draft
        a3.set_emergency_stop(True)
        out_stopped = a3.process_batch(_make_batch("阿哲", "打游戏不"), wall_now=1100.0)
        assert out_stopped.status == "copilot_draft"
        assert len(t3.sent_records) == 2

        # Special messages route to handoff and pause contact
        out_file = a3.process_batch(_make_batch("阿哲", "[文件] 合同.pdf"), wall_now=1200.0)
        assert out_file.status == "handoff"
        assert db3.is_contact_paused("阿哲") is True

        # Pure [语音] with per-contact voice_policy="handoff" on 小李 -> handoff
        out_voice_li = a3.process_batch(_make_batch("小李", "[语音]", msg_type="语音"), wall_now=1250.0)
        assert out_voice_li.status == "handoff"
        assert db3.is_contact_paused("小李") is True

        # Pure [语音] with default ask_followup on unpaused 阿哲 -> copilot_draft ["刚没方便听 打字说"]
        a3.unpause_contact("阿哲")
        out_voice_azhe = a3.process_batch(_make_batch("阿哲", "[语音] 5\"", msg_type="语音"), wall_now=1300.0)
        assert out_voice_azhe.status == "copilot_draft"
        assert out_voice_azhe.decision is not None
        assert out_voice_azhe.decision.replies == ["刚没方便听 打字说"]
    finally:
        a3.shutdown(wait=True)


def test_auto_send_segment_interrupt_and_busy_fallback(tmp_path: Path) -> None:
    cfg = _make_m4_config(tmp_path, allow_auto_send=True, azhe_auto_send=True)
    db = Database(cfg.paths.db_path)

    class _SegMockTransport(SimulatedWeChatAdapter):
        def __init__(self, c, d):
            super().__init__(c, d)
            self.mode = "interrupt"

        def send_segments(
            self,
            contact: str,
            replies: list[str],
            delays: list[float] | None = None,
            *,
            meme_path: Path | None = None,
            copilot_approved: bool = False,
            is_self_test: bool = False,
            sleep_fn=None,
        ) -> SegmentedSendResult:
            if self.mode == "busy":
                raise UserBusyDeferredError("用户键鼠活跃")
            return SegmentedSendResult(
                sent_count=1,
                interrupted=True,
                remaining_replies=tuple(replies[1:]),
                new_incoming=IncomingMessage(contact=contact, sender=contact, content="先不去了"),
            )

    transport = _SegMockTransport(cfg, db)
    agent = TwinAgent(
        cfg,
        db,
        transport,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    try:
        out_int = agent.process_batch(_make_batch("阿哲", "今晚吃啥"), wall_now=1000.0)
        assert out_int.status == "interrupted_requeued"
        queued = agent.debouncer.pop_ready(now=1e12)
        assert len(queued) == 1 and "先不去了" in queued[0].merged_text

        # When UserBusyDeferredError occurs in auto-send, gracefully falls back to copilot_draft
        transport.mode = "busy"
        out_fb = agent.process_batch(_make_batch("阿哲", "打游戏吗"), wall_now=1100.0)
        assert out_fb.status == "copilot_draft"
    finally:
        agent.shutdown(wait=True)


def test_cli_copilot_starts_and_stops_web_panel_and_bat_hygiene(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _make_m4_config(tmp_path)
    monkeypatch.setattr("src.main.load_config", lambda: cfg)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    class _StubVisual(SimulatedWeChatAdapter):
        pass

    monkeypatch.setattr("src.main.VisualWeChatAdapter", _StubVisual)

    rc = main(["--copilot", "--max-cycles", "1", "--port", "0"])
    assert rc == 0

    rc_noweb = main(["--copilot", "--max-cycles", "1", "--no-web"])
    assert rc_noweb == 0

    bat_path = Path(__file__).resolve().parent.parent / "4_start_dashboard.bat"
    assert bat_path.exists()
    raw_bytes = bat_path.read_bytes()
    assert b"\r\n" in raw_bytes
    assert raw_bytes.replace(b"\r\n", b"").find(b"\n") == -1
    text = raw_bytes.decode("ascii")  # Must be 100% pure ASCII
    assert text.startswith("@echo off\r\n")
    assert "chcp 65001 >nul" in text
    assert '".venv\\Scripts\\python.exe" -m src.main --copilot' in text


def test_web_panel_runtime_auto_reply_and_idle_guard_switches_persist(tmp_path: Path) -> None:
    cfg = _make_m4_config(tmp_path, allow_auto_send=False, azhe_auto_send=False)
    db = Database(cfg.paths.db_path)
    transport = SimulatedWeChatAdapter(cfg, db)
    agent = TwinAgent(
        cfg,
        db,
        transport,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    server = WebPanelServer(agent, host="127.0.0.1", port=0)
    server.start()
    try:
        # Initially auto_reply is OFF and idle_guard is ON
        status, _, body = _http_request(f"{server.base_url}/api/health")
        assert status == 200
        h0 = json.loads(body.decode("utf-8"))
        assert h0["auto_reply_enabled"] is False
        assert h0["idle_guard_enabled"] is True

        # Turn OFF 8s idle guard via Web Console switch
        st_idle, _, raw_idle = _http_request(
            f"{server.base_url}/api/idle-guard", method="POST", payload={"enabled": False}
        )
        assert st_idle == 200
        assert json.loads(raw_idle.decode("utf-8"))["idle_guard_enabled"] is False
        assert agent.cfg.wechat.idle_guard_enabled is False

        # Turn ON hands-free auto-reply switch -> enables global + active contacts and bypasses approval
        st_auto, _, raw_auto = _http_request(
            f"{server.base_url}/api/auto-reply", method="POST", payload={"enabled": True}
        )
        assert st_auto == 200
        auto_data = json.loads(raw_auto.decode("utf-8"))
        assert auto_data["auto_reply_enabled"] is True
        assert auto_data["contacts"]["阿哲"]["can_auto_send"] is True
        assert auto_data["contacts"]["小李"]["can_auto_send"] is True

        # Per-contact toggle can still put 小李 back on draft review while 阿哲 stays automatic
        st_li, _, raw_li = _http_request(
            f"{server.base_url}/api/contacts/" + urllib.parse.quote("小李", safe="") + "/auto-send",
            method="POST",
            payload={"auto_send": False},
        )
        assert st_li == 200
        assert json.loads(raw_li.decode("utf-8"))["can_auto_send"] is False

        out_azhe = agent.process_batch(_make_batch("阿哲", "今晚吃啥"), wall_now=1000.0)
        assert out_azhe.status == "auto_sent"
        out_xiaoli = agent.process_batch(_make_batch("小李", "今晚吃啥"), wall_now=1010.0)
        assert out_xiaoli.status == "copilot_draft"

        # Restarting TwinAgent against same DB restores persisted switch states automatically
        cfg_restarted = _make_m4_config(tmp_path, allow_auto_send=False, azhe_auto_send=False)
        agent2 = TwinAgent(
            cfg_restarted,
            db,
            SimulatedWeChatAdapter(cfg_restarted, db),
            notifier=Notifier(enable_toast=False),
            now_dt_fn=lambda: datetime(2026, 12, 12, 15, 5, 0),
        )
        try:
            assert agent2.cfg.wechat.idle_guard_enabled is False
            assert agent2.cfg.allow_auto_send is True
            assert agent2.cfg.can_auto_send("阿哲") is True
            assert agent2.cfg.can_auto_send("小李") is False
        finally:
            agent2.shutdown(wait=True)

        # Static web_ui host & path traversal blocks
        st_idx, hdr_idx, body_idx = _http_request(f"{server.base_url}/index.html")
        assert st_idx == 200 and "text/html" in hdr_idx["content-type"]
        assert "WeChat Twin Copilot" in body_idx.decode("utf-8")
        for blocked in (
            "/assets/../.env",
            "/assets/%2e%2e/%2e%2e/.env",
            "/assets/FRONTEND_PROMPT.md",
            "/assets/.hidden",
        ):
            st_blk, _, _ = _http_request(f"{server.base_url}{blocked}")
            assert st_blk == 404
    finally:
        server.stop()
        agent.shutdown(wait=True)
