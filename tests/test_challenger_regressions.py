"""Gate 2 challenger regression and boundary tests (isolated tmp_path mocks only)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest import mock

import pytest
from PIL import Image, ImageDraw

from src.config import (
    AppConfig,
    ContactConfig,
    LOCKED_MODE,
    PathsConfig,
    VisualLayoutConfig,
    load_config,
)
from src.db import Database
from src.debounce import AggregatedBatch, IncomingFragment
from src.main import TwinAgent
from src.notifier import Notifier
from src.visual_adapter import (
    LocalOCR,
    OCRLine,
    VisualWeChatAdapter,
    WS_EX_LAYERED,
    WindowLayerInfo,
    WindowRect,
    evaluate_window_occlusion,
    extract_incoming_below_my_bubble,
    find_last_my_green_bubble_bottom,
    find_last_my_right_avatar_bottom,
)
from src.web_panel import WebPanelServer
from src.wechat_adapter import (
    IncomingMessage,
    SafetyLockError,
    SimulatedWeChatAdapter,
)


def _make_cfg(
    tmp_path: Path,
    *,
    allow_auto_send: bool = False,
    azhe_auto_send: bool = True,
    extra_contacts: dict[str, ContactConfig] | None = None,
) -> AppConfig:
    base = load_config()
    memes_dir = tmp_path / "memes"
    memes_dir.mkdir(parents=True, exist_ok=True)
    (memes_dir / "laugh.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake")
    memes_index = memes_dir / "index.yaml"
    memes_index.write_text(
        'memes:\n  laugh_cry:\n    file: "memes/laugh.png"\n    tags:\n      - "笑死"\n    caption: "笑死"\n',
        encoding="utf-8",
    )
    contacts: dict[str, ContactConfig] = {
        "阿哲": ContactConfig(
            name="阿哲",
            enabled=True,
            pinned=True,
            relationship="死党",
            profile="阿哲.yaml",
            auto_send=azhe_auto_send,
        ),
        "小李": ContactConfig(
            name="小李",
            enabled=True,
            pinned=True,
            relationship="朋友",
            profile="小李.yaml",
            auto_send=False,
        ),
    }
    if extra_contacts:
        contacts.update(extra_contacts)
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
        emergency_stop=False,
    )


def _http_req(
    url: str,
    *,
    method: str = "GET",
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=raw_body, headers=dict(headers or {}), method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), {k.lower(): v for k, v in err.headers.items()}, err.read()


# ---------------------------------------------------------------------------
# Reproducible Bug Regressions
# ---------------------------------------------------------------------------


def test_regression_concurrent_regenerate_same_draft_allows_only_one(tmp_path: Path) -> None:
    """Concurrent POST /api/drafts/{id}/regenerate on the same draft must allow only 1 winner (409 for losers)."""
    cfg = _make_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=SimulatedWeChatAdapter(cfg, db),
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    server = WebPanelServer(agent=agent, host="127.0.0.1", port=0)
    server.start()
    try:
        draft_id = db.save_copilot_draft("阿哲", "今晚吃啥", "reply", ["烧烤"], now=10.0)
        read_barrier = threading.Barrier(2)
        orig_get = db.get_copilot_draft
        seen_count = [0]
        seen_lock = threading.Lock()

        def _sync_get(did: int):
            row = orig_get(did)
            with seen_lock:
                seen_count[0] += 1
                idx = seen_count[0]
            if did == draft_id and idx <= 2:
                try:
                    read_barrier.wait(timeout=0.3)
                except threading.BrokenBarrierError:
                    pass
            return row

        with mock.patch.object(db, "get_copilot_draft", side_effect=_sync_get):
            def _hit(idx: int) -> tuple[int, dict]:
                st, _, body = _http_req(
                    f"{server.base_url}/api/drafts/{draft_id}/regenerate",
                    method="POST",
                    raw_body=json.dumps({"instruction": f"指引{idx}"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                return st, json.loads(body.decode("utf-8"))

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(_hit, range(2)))

        statuses = [st for st, _ in results]
        assert statuses.count(200) == 1, f"Expected exactly 1 regenerate 200, got {statuses}"
        assert statuses.count(409) == 1, f"Expected 1 regenerate 409 conflict, got {statuses}"
        assert len(db.list_copilot_drafts(contact="阿哲", status="draft")) == 1
    finally:
        server.stop()
        agent.shutdown(wait=True)


def test_regression_visual_send_segments_midstream_failure_preserves_partial_sent_state(
    tmp_path: Path,
) -> None:
    """When VisualWeChatAdapter.send_segments sends segment 0 then fails on segment 1, partial send must be recorded and NOT reverted to 'draft'."""
    cfg = _make_cfg(tmp_path, allow_auto_send=True, azhe_auto_send=True)
    db = Database(cfg.paths.db_path)
    img = Image.new("RGB", (1000, 750), (245, 245, 245))

    class _StubOCR(LocalOCR):
        def recognize(self, image):
            _, h = image.size
            if h < 100:
                return [OCRLine("阿哲", 0.99, (10, 10, 60, 35))]
            return []

    hotkey_calls = [0]

    def _fail_on_second_segment(*_args, **_kwargs) -> None:
        hotkey_calls[0] += 1
        if hotkey_calls[0] == 2:
            raise RuntimeError("mid-stream send failure on segment 2")

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=_StubOCR(),
        window_finder=lambda: (1234, WindowRect(0, 0, 1000, 750)),
        window_capturer=lambda _r: img,
        click_fn=lambda _x, _y: None,
        idle_seconds_fn=lambda: 20.0,
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=adapter,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    try:
        draft_id = db.save_copilot_draft(
            "阿哲", "在吗", "reply", ["第一句", "第二句"], now=10.0
        )
        with (
            mock.patch("src.visual_adapter.read_clipboard_text", return_value=None),
            mock.patch("src.visual_adapter.write_clipboard_text"),
            mock.patch("pyautogui.hotkey", side_effect=_fail_on_second_segment),
            mock.patch("pyautogui.press"),
            mock.patch("time.sleep"),
        ):
            result = agent.approve_and_send_draft(draft_id)

        assert result["ok"] is True
        assert result["sent_count"] == 1
        assert result["interrupted"] is True
        draft = db.get_copilot_draft(draft_id)
        assert draft is not None and draft["status"] == "approved"
        fb = db.get_recent_style_feedback("阿哲", limit=5)
        assert len(fb) == 1
        assert fb[0]["final_reply_text"] == "第一句"
    finally:
        agent.shutdown(wait=True)


def test_regression_web_panel_unpause_button_must_not_interpolate_raw_encodeURIComponent_into_single_quoted_onclick(
    tmp_path: Path,
) -> None:
    """GET / HTML/JS must not inject unescaped single quotes from contact names (e.g. \"'-alert(1)-'\") into onclick='...${encodeURIComponent(c.name)}...'."""
    cfg = _make_cfg(tmp_path)
    db = Database(cfg.paths.db_path)
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=SimulatedWeChatAdapter(cfg, db),
        notifier=Notifier(enable_toast=False),
    )
    server = WebPanelServer(agent=agent, host="127.0.0.1", port=0)
    server.start()
    try:
        st, _, body = _http_req(f"{server.base_url}/")
        assert st == 200
        html = body.decode("utf-8")
        # encodeURIComponent("'-alert(1)-'") leaves ', (, ) unescaped, causing DOM XSS / SyntaxError in onclick="unpauseContact('...')"
        unsafe_pattern = re.search(
            r'''onclick="[^"]*'\$\{encodeURIComponent\([^)]+\)\}'[^"]*"''',
            html,
        )
        assert unsafe_pattern is None, (
            f"Unsafe single-quoted onclick interpolation found: {unsafe_pattern.group(0)}"
        )
    finally:
        server.stop()
        agent.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Additional Boundary & Security Probes (Passing Verification)
# ---------------------------------------------------------------------------


def test_web_panel_security_boundaries_and_double_approve_race(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    (tmp_path / ".env").write_text("SECRET=should_never_leak\n", encoding="utf-8")
    db = Database(cfg.paths.db_path)

    class _SlowSendTransport(SimulatedWeChatAdapter):
        def send_text(self, contact, text, *, is_self_test=False, copilot_approved=False):
            time.sleep(0.05)
            return super().send_text(
                contact, text, is_self_test=is_self_test, copilot_approved=copilot_approved
            )

    transport = _SlowSendTransport(cfg, db)
    agent = TwinAgent(
        cfg=cfg,
        db=db,
        transport=transport,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    from src.vision import MemeLibrary

    agent.memes = MemeLibrary(cfg.paths.memes_index, project_root=tmp_path)

    server = WebPanelServer(agent=agent, host="0.0.0.0", port=0)
    server.start()
    try:
        assert server.host == "127.0.0.1"
        assert server.httpd.server_address[0] == "127.0.0.1"

        # Path traversal probes on /api/meme
        for bad_tag in ("../../.env", "..%2F..%2F.env", "..\\.env", "."):
            st, _, _ = _http_req(
                f"{server.base_url}/api/meme?tag={urllib.parse.quote(bad_tag, safe='')}"
            )
            assert st == 404

        # Malformed JSON / wrong JSON type / invalid UTF-8 / invalid IDs
        for url, body_bytes in (
            (f"{server.base_url}/api/emergency-stop", b"{bad"),
            (f"{server.base_url}/api/emergency-stop", b"[1,2,3]"),
            (f"{server.base_url}/api/emergency-stop", b"\xff\xfe"),
            (f"{server.base_url}/api/drafts/1/approve", b'{"replies":123}'),
        ):
            st, _, _ = _http_req(
                url,
                method="POST",
                raw_body=body_bytes,
                headers={"Content-Type": "application/json"},
            )
            assert st == 400

        for bad_url in (
            f"{server.base_url}/api/drafts/abc/approve",
            f"{server.base_url}/api/drafts/-1/approve",
        ):
            st, _, _ = _http_req(
                bad_url,
                method="POST",
                raw_body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            assert st == 404

        # Concurrent 8-way double-approve race must result in exactly 1 send
        draft_id = db.save_copilot_draft("阿哲", "在吗", "reply", ["在的"], now=10.0)
        barrier = threading.Barrier(8)

        def _approve(_i: int) -> int:
            barrier.wait(timeout=5.0)
            st, _, _ = _http_req(
                f"{server.base_url}/api/drafts/{draft_id}/approve",
                method="POST",
                raw_body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            return st

        with ThreadPoolExecutor(max_workers=8) as pool:
            codes = list(pool.map(_approve, range(8)))
        assert codes.count(200) == 1
        assert codes.count(409) == 7
        assert len(transport.sent_records) == 1
    finally:
        server.stop()
        agent.shutdown(wait=True)


def test_dual_lock_casing_emergency_stop_persistence_and_never_reply_override(
    tmp_path: Path, monkeypatch
) -> None:
    settings = tmp_path / "settings.yaml"
    settings.write_text("mode: auto\nweb_panel:\n  host: 0.0.0.0\n", encoding="utf-8")
    contacts = tmp_path / "contacts.yaml"
    contacts.write_text(
        "contacts:\n  阿哲:\n    enabled: true\n    auto_send: true\n  文件传输助手:\n    enabled: true\n    auto_send: true\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"

    for val, expected in (("  TrUe  ", True), ("1", False), ("yes", False), ("false", False)):
        monkeypatch.setenv("ALLOW_AUTO_SEND", val)
        cfg = load_config(
            project_root=tmp_path,
            settings_path=settings,
            contacts_path=contacts,
            env_path=env_file,
        )
        assert cfg.allow_auto_send is expected
        assert cfg.can_auto_send("阿哲") is expected
        assert cfg.can_auto_send("文件传输助手") is False
        assert cfg.is_contact_allowed("文件传输助手") is False

    monkeypatch.setenv("ALLOW_AUTO_SEND", "true")
    cfg1 = load_config(
        project_root=tmp_path,
        settings_path=settings,
        contacts_path=contacts,
        env_path=env_file,
    )
    db_path = tmp_path / "reload.db"
    db1 = Database(db_path)
    a1 = TwinAgent(
        cfg1,
        db1,
        SimulatedWeChatAdapter(cfg1, db1),
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    a1.set_emergency_stop(True)
    a1.shutdown(wait=True)

    # Reload DB & config in fresh TwinAgent
    cfg2 = load_config(
        project_root=tmp_path,
        settings_path=settings,
        contacts_path=contacts,
        env_path=env_file,
    )
    db2 = Database(db_path)
    t2 = SimulatedWeChatAdapter(cfg2, db2)
    a2 = TwinAgent(
        cfg2,
        db2,
        t2,
        notifier=Notifier(enable_toast=False),
        now_dt_fn=lambda: datetime(2026, 12, 12, 15, 0, 0),
    )
    try:
        assert db2.is_emergency_stopped() is True
        assert a2.get_health_snapshot()["emergency_stop"] is True
        out = a2.process_batch(
            AggregatedBatch("阿哲", (IncomingFragment("吃啥", "文本", 1.0),), "吃啥", 1.0, 1.0),
            wall_now=100.0,
        )
        assert out.status == "copilot_draft"
        assert len(t2.sent_records) == 0
        with pytest.raises(SafetyLockError):
            t2.send_text("阿哲", "bypass", copilot_approved=False)
    finally:
        a2.shutdown(wait=True)


def test_occlusion_overlap_alpha_boundary_and_dark_mode_right_avatar() -> None:
    target = WindowRect(0, 0, 1000, 1000)

    # Overlapping 40% + 40% -> 50% union (<70%): allowed
    w1 = WindowLayerInfo(1, "A", "C", WindowRect(0, 0, 400, 1000), True, False, 0, 0, None)
    w2 = WindowLayerInfo(2, "B", "C", WindowRect(100, 0, 500, 1000), True, False, 0, 0, None)
    assert evaluate_window_occlusion(999, target, [w1, w2])[0] is True

    # Disjoint 35% + 36% -> 71% union (>=70%): blocked
    w3 = WindowLayerInfo(3, "D", "C", WindowRect(0, 0, 350, 1000), True, False, 0, 0, None)
    w4 = WindowLayerInfo(4, "E", "C", WindowRect(350, 0, 710, 1000), True, False, 0, 0, None)
    assert evaluate_window_occlusion(999, target, [w3, w4])[0] is False

    # Alpha boundary: 29 ignored, 30 substantive
    a29 = WindowLayerInfo(5, "A29", "C", WindowRect(0, 0, 1000, 1000), True, False, 0, WS_EX_LAYERED, 29)
    a30 = WindowLayerInfo(6, "A30", "C", WindowRect(0, 0, 1000, 1000), True, False, 0, WS_EX_LAYERED, 30)
    assert evaluate_window_occlusion(999, target, [a29])[0] is True
    assert evaluate_window_occlusion(999, target, [a30])[0] is False

    # Dark mode #191919 right-avatar + green bubble anchor
    layout = VisualLayoutConfig()
    dark_img = Image.new("RGB", (650, 480), (25, 25, 25))
    draw = ImageDraw.Draw(dark_img)
    draw.rectangle([585, 105, 625, 145], fill=(70, 140, 200))  # right avatar
    assert 144 <= find_last_my_right_avatar_bottom(dark_img, layout) <= 150

    dark_green = Image.new("RGB", (650, 480), (25, 25, 25))
    dg_draw = ImageDraw.Draw(dark_green)
    dg_draw.rounded_rectangle([380, 120, 560, 166], radius=8, fill=(62, 181, 117))  # #3EB575
    assert 164 <= find_last_my_green_bubble_bottom(dark_green, layout) <= 170

    class _BarOCR(LocalOCR):
        def recognize(self, image):
            return [
                OCRLine("18：30", 0.99, (300, 10, 350, 30)),
                OCRLine("2026年12月12日 09:30", 0.99, (240, 40, 410, 60)),
                OCRLine("阿哲撤回了一条消息", 0.99, (240, 70, 410, 90)),
                OCRLine("你已添加了阿哲，现在可以开始聊天了", 0.99, (180, 100, 470, 120)),
                OCRLine("真消息内容", 0.99, (80, 150, 200, 175)),
            ]

    txt, mtype, _ = extract_incoming_below_my_bubble(dark_img, layout, _BarOCR())
    assert txt == "真消息内容" and mtype == "文本"
