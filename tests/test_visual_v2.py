"""Tests for Milestone M2: Win32 & Visual Adapter v2 robustness and safety upgrades."""

from __future__ import annotations

import ctypes
import time
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from src.config import AppConfig, ContactConfig, LOCKED_MODE, SafetyLockError, VisualLayoutConfig, load_config
from src.db import Database
from src.visual_adapter import (
    LocalOCR,
    OCRLine,
    SegmentedSendResult,
    VisualWeChatAdapter,
    WS_EX_LAYERED,
    WS_EX_TRANSPARENT,
    WindowLayerInfo,
    WindowRect,
    evaluate_window_occlusion,
    extract_incoming_below_my_bubble,
    find_last_my_green_bubble_bottom,
    find_last_my_message_bottom,
    find_last_my_right_avatar_bottom,
    get_user_idle_seconds,
    is_substantive_occluding_window,
    rel_to_crop_box,
    verify_title_ocr,
)
from src.wechat_adapter import (
    PyWeixinAdapter,
    SimulatedWeChatAdapter,
    UserBusyDeferredError,
    WindowOccludedError,
)


def _load_cn_font(size: int = 22):
    for candidate in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_auto_send_config(
    *,
    allow_auto_send: bool = True,
    azhe_auto_send: bool = True,
    emergency_stop: bool = False,
) -> AppConfig:
    base = load_config()
    contacts = dict(base.contacts)
    contacts["阿哲"] = ContactConfig(
        name="阿哲",
        enabled=True,
        pinned=True,
        relationship="死党",
        profile="阿哲.yaml",
        debounce_seconds=10.0,
        allow_meme=True,
        auto_send=azhe_auto_send,
    )
    return replace(
        base,
        mode=LOCKED_MODE,
        contacts=contacts,
        allow_auto_send=allow_auto_send,
        emergency_stop=emergency_stop,
    )


def _make_window_with_slots(
    *,
    title_text: str = "阿哲",
    slots: dict[int, str] | None = None,
    red_slots: tuple[int, ...] = (),
    chat_lines: list[tuple[str, str]] | None = None,
    chat_top_offset: int = 20,
    width: int = 1000,
    height: int = 750,
    layout: VisualLayoutConfig | None = None,
) -> Image.Image:
    """Build synthetic WeChat window image with optional pinned slots, red dots, and chat lines."""
    cfg_layout = layout or VisualLayoutConfig()
    img = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    font = _load_cn_font(22)

    sx1, sy1, sx2, sy2 = rel_to_crop_box(width, height, cfg_layout.session_list)
    draw.rectangle([sx1, sy1, sx2, sy2], fill=(235, 235, 235))
    slot_h = int(round(height * cfg_layout.slot_height_ratio))
    for slot_idx, label in (slots or {}).items():
        top = sy1 + slot_idx * slot_h
        draw.text((sx1 + 65, top + 14), label, fill=(20, 20, 20), font=font)
    for slot in red_slots:
        top = sy1 + slot * slot_h
        bx, by = sx1 + 42, top + 12
        draw.ellipse([bx, by, bx + 14, by + 14], fill=(250, 81, 81))

    tx1, ty1, tx2, ty2 = rel_to_crop_box(width, height, cfg_layout.chat_title)
    draw.rectangle([tx1, ty1, tx2, ty2], fill=(245, 245, 245))
    if title_text:
        draw.text((tx1 + 16, ty1 + 10), title_text, fill=(20, 20, 20), font=font)

    cx1, cy1, cx2, cy2 = rel_to_crop_box(width, height, cfg_layout.chat_history)
    y_cursor = cy1 + chat_top_offset
    for who, txt in (chat_lines or []):
        if who == "me":
            draw.rounded_rectangle([cx2 - 260, y_cursor, cx2 - 60, y_cursor + 46], radius=8, fill=(149, 236, 105))
            draw.text((cx2 - 245, y_cursor + 10), txt, fill=(20, 20, 20), font=font)
            draw.rectangle([cx2 - 48, y_cursor, cx2 - 14, y_cursor + 34], fill=(60, 120, 210))
        else:
            draw.rectangle([cx1 + 14, y_cursor, cx1 + 48, y_cursor + 34], fill=(200, 110, 60))
            draw.rounded_rectangle([cx1 + 60, y_cursor, cx1 + 360, y_cursor + 46], radius=8, fill=(255, 255, 255))
            draw.text((cx1 + 75, y_cursor + 10), txt, fill=(20, 20, 20), font=font)
        y_cursor += 64

    return img


def test_get_user_idle_seconds_dword_wraparound(monkeypatch) -> None:
    class _FakeUser32:
        @staticmethod
        def GetLastInputInfo(ptr):
            lii = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint * 2)).contents
            lii[1] = 0xFFFFFF00  # 256ms before 32-bit wraparound
            return 1

    class _FakeKernel32:
        @staticmethod
        def GetTickCount():
            return 1000  # Wrapped past 0xFFFFFFFF -> total 1256ms elapsed

    class _FakeWindll:
        user32 = _FakeUser32()
        kernel32 = _FakeKernel32()

    monkeypatch.setattr(ctypes, "windll", _FakeWindll())
    idle = get_user_idle_seconds()
    assert abs(idle - 1.256) < 0.01


def test_idle_guard_blocks_poll_click_and_auto_send_but_allows_copilot_approved(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    db = Database(tmp_path / "idle.db")
    ocr = LocalOCR()

    win_img = _make_window_with_slots(
        title_text="文件传输助手",
        slots={0: "阿哲"},
        red_slots=(0,),
        layout=cfg.visual_layout,
    )
    azhe_img = _make_window_with_slots(
        title_text="阿哲",
        slots={0: "阿哲"},
        layout=cfg.visual_layout,
    )

    clicks: list[tuple[int, int]] = []
    focus_calls: list[int] = []
    clipboard_writes: list[str] = []
    idle_val = [2.0]

    monkeypatch.setattr("src.visual_adapter.read_clipboard_text", lambda: None)
    monkeypatch.setattr("src.visual_adapter.write_clipboard_text", lambda t: clipboard_writes.append(t))
    monkeypatch.setattr("pyautogui.hotkey", lambda *_a, **_k: None)
    monkeypatch.setattr("pyautogui.press", lambda *_a, **_k: None)

    current_img = [win_img]
    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, 1000, 750)),
        window_capturer=lambda _r: current_img[0],
        click_fn=lambda x, y: clicks.append((x, y)),
        idle_seconds_fn=lambda: idle_val[0],
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )
    monkeypatch.setattr(adapter, "_focus_window", lambda hwnd: focus_calls.append(hwnd))

    # 1. Busy user (idle 2.0s < 8.0s): poll skips clicking & focusing
    msgs = adapter.poll_unread_messages({"阿哲"})
    assert msgs == []
    assert clicks == []
    assert focus_calls == []
    assert adapter.last_defer_reason == "user_active_idle_guard"

    # 2. Busy user (idle 2.0s < 8.0s): auto_send raises UserBusyDeferredError without clicking/clipboard
    with pytest.raises(UserBusyDeferredError):
        adapter.send_text("阿哲", "自动回复测试", copilot_approved=False)
    assert clicks == []
    assert focus_calls == []
    assert clipboard_writes == []

    # 3. Busy user (idle 2.0s < 8.0s): explicit copilot_approved=True bypasses Idle Guard!
    current_img[0] = azhe_img
    assert adapter.send_text("阿哲", "人工点批准发送", copilot_approved=True) is True
    assert clipboard_writes == ["人工点批准发送"]
    assert len(clicks) == 1

    # 4. Idle user (idle 10.0s >= 8.0s): auto_send proceeds normally
    idle_val[0] = 10.0
    assert adapter.send_text("阿哲", "空闲自动放行", copilot_approved=False) is True
    assert clipboard_writes[-1] == "空闲自动放行"


def test_clipboard_backup_and_restore_normal_and_on_error(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    db = Database(tmp_path / "clip.db")
    ocr = LocalOCR()
    azhe_img = _make_window_with_slots(title_text="阿哲", layout=cfg.visual_layout)

    events: list[tuple[str, object]] = []
    sleeps: list[float] = []

    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr("src.visual_adapter.read_clipboard_text", lambda: "用户原有剪贴板文本")
    monkeypatch.setattr(
        "src.visual_adapter.write_clipboard_text",
        lambda txt: events.append(("write_text", txt)),
    )
    monkeypatch.setattr(
        "src.visual_adapter.write_clipboard_image",
        lambda p: events.append(("write_image", str(p))),
    )
    monkeypatch.setattr(
        "src.visual_adapter.restore_clipboard_text",
        lambda backup: events.append(("restore", backup)),
    )
    monkeypatch.setattr("pyautogui.hotkey", lambda *args: events.append(("hotkey", args)))
    monkeypatch.setattr("pyautogui.press", lambda key: events.append(("press", key)))

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, 1000, 750)),
        window_capturer=lambda _r: azhe_img,
        click_fn=lambda x, y: events.append(("click", (x, y))),
        idle_seconds_fn=lambda: 12.0,
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )

    assert adapter.send_text("阿哲", "发出去的话", copilot_approved=True) is True
    assert ("write_text", "发出去的话") in events
    assert ("restore", "用户原有剪贴板文本") in events
    assert cfg.wechat.clipboard_restore_delay_seconds in sleeps
    assert events.index(("press", "enter")) < events.index(("restore", "用户原有剪贴板文本"))

    # Image send also backs up & restores clipboard
    events.clear()
    sleeps.clear()
    fake_img = tmp_path / "meme.png"
    Image.new("RGB", (20, 20), (100, 180, 240)).save(fake_img)
    assert adapter.send_image("阿哲", fake_img, copilot_approved=True) is True
    assert ("write_image", str(fake_img)) in events
    assert ("restore", "用户原有剪贴板文本") in events
    assert cfg.wechat.clipboard_restore_delay_seconds in sleeps

    # Even if hotkey fails mid-send, original clipboard text is STILL restored after 0.3s sleep
    events.clear()
    sleeps.clear()

    def _boom_hotkey(*_a, **_k):
        raise RuntimeError("hotkey interrupted")

    monkeypatch.setattr("pyautogui.hotkey", _boom_hotkey)
    with pytest.raises(RuntimeError, match="hotkey interrupted"):
        adapter.send_text("阿哲", "会中途报错的话", copilot_approved=True)
    assert ("restore", "用户原有剪贴板文本") in events
    assert cfg.wechat.clipboard_restore_delay_seconds in sleeps


def test_right_avatar_anchor_truncation_without_green_bubble() -> None:
    layout = VisualLayoutConfig()
    ocr = LocalOCR()
    font = _load_cn_font(22)

    chat_img = Image.new("RGB", (650, 480), (245, 245, 245))
    draw = ImageDraw.Draw(chat_img)

    # 1. Old incoming friend message at top (left avatar + white bubble)
    draw.rectangle([16, 20, 52, 56], fill=(210, 120, 70))
    draw.rounded_rectangle([65, 20, 320, 70], radius=8, fill=(255, 255, 255))
    draw.text((80, 32), "旧消息别读进去", fill=(20, 20, 20), font=font)

    # 2. Pure sticker/image sent by ME (NO green pixels anywhere, only colorful sticker + right-side avatar!)
    draw.rectangle([380, 105, 530, 185], fill=(80, 130, 220))
    draw.ellipse([410, 120, 490, 170], fill=(245, 190, 60))
    # Right-side self avatar inside x=[0.88..0.99] -> [572..643]
    draw.rectangle([585, 105, 625, 145], fill=(50, 100, 190))

    # 3. New incoming friend message BELOW my right-side avatar
    draw.rectangle([16, 220, 52, 256], fill=(210, 120, 70))
    draw.rounded_rectangle([65, 220, 340, 275], radius=8, fill=(255, 255, 255))
    draw.text((80, 232), "哈哈这张图真绝", fill=(20, 20, 20), font=font)

    assert find_last_my_green_bubble_bottom(chat_img, layout) == 0
    avatar_bottom = find_last_my_right_avatar_bottom(chat_img, layout)
    assert 142 <= avatar_bottom <= 152
    assert find_last_my_message_bottom(chat_img, layout) == avatar_bottom

    text, msg_type, _ = extract_incoming_below_my_bubble(chat_img, layout, ocr)
    assert msg_type == "文本"
    assert "哈哈" in text or "真绝" in text
    assert "旧消息" not in text


def test_centered_timestamp_system_bar_filtering_and_special_tags() -> None:
    layout = VisualLayoutConfig()
    font = _load_cn_font(20)

    chat_img = Image.new("RGB", (650, 520), (245, 245, 245))
    draw = ImageDraw.Draw(chat_img)

    # Draw real left-aligned friend bubble
    draw.rounded_rectangle([65, 380, 330, 430], radius=8, fill=(255, 255, 255))
    draw.text((80, 392), "周末去爬山吗", fill=(20, 20, 20), font=font)

    # Fake OCR returning timestamps, system gray bars (centered), and the real friend message
    class _FakeBarOCR(LocalOCR):
        def recognize(self, image):
            return [
                OCRLine("18:30", 0.99, (295, 20, 355, 42)),
                OCRLine("昨天 12:23", 0.99, (270, 60, 380, 82)),
                OCRLine("星期三", 0.99, (290, 100, 360, 122)),
                OCRLine("11月20日", 0.99, (280, 140, 370, 162)),
                OCRLine("对方撤回了一条消息", 0.99, (230, 180, 420, 204)),
                OCRLine("朋友拍了拍你", 0.99, (255, 220, 395, 244)),
                OCRLine("以上是打招呼的内容", 0.99, (235, 260, 415, 284)),
                OCRLine("周末去爬山吗", 0.99, (80, 392, 230, 420)),
            ]

    text, msg_type, _ = extract_incoming_below_my_bubble(chat_img, layout, _FakeBarOCR())
    assert msg_type == "文本"
    assert text == "周末去爬山吗"

    # Special tag preservation even when card thumbnail block exists in region
    card_img = Image.new("RGB", (650, 240), (245, 245, 245))
    cdraw = ImageDraw.Draw(card_img)
    cdraw.rectangle([100, 60, 240, 180], fill=(70, 150, 220))  # Non-text card graphic

    for raw_tag, expected_type in (
        ("[文件] 报价单.pdf", "文件"),
        ("[位置] 望京SOHO", "位置"),
        ("[视频号] 搞笑集锦", "视频号"),
        ("未接语音通话", "语音通话"),
        ("视频通话已取消", "视频通话"),
        ("[语音] 5\"", "语音"),
    ):
        class _TagOCR(LocalOCR):
            def __init__(self, line_text: str):
                super().__init__(engine=None)
                self._line_text = line_text

            def recognize(self, image):
                return [OCRLine(self._line_text, 0.99, (80, 20, 260, 46))]

        out_text, out_type, _ = extract_incoming_below_my_bubble(card_img, layout, _TagOCR(raw_tag))
        assert out_text == raw_tag
        assert out_type == expected_type


def test_window_occlusion_and_dwmwa_cloaked_filtering(tmp_path: Path, monkeypatch) -> None:
    target_rect = WindowRect(100, 100, 1100, 850)  # 1000x750

    # 1. Windows 11 hidden UWP ghost window (cloaked != 0) covering 100% -> MUST be ignored
    ghost = WindowLayerInfo(
        hwnd=9001,
        title="Microsoft Text Input Application",
        class_name="Windows.UI.Core.CoreWindow",
        rect=WindowRect(0, 0, 1920, 1080),
        visible=True,
        iconic=False,
        cloaked=1,
        ex_style=0,
        alpha=None,
    )
    assert is_substantive_occluding_window(ghost) is False
    ok, reason = evaluate_window_occlusion(1234, target_rect, [ghost])
    assert ok is True and reason == ""

    # 2. Click-through transparent overlay & low-alpha layered overlay -> ignored
    transparent = WindowLayerInfo(
        hwnd=9002,
        title="Overlay",
        class_name="OverlayWnd",
        rect=WindowRect(0, 0, 1920, 1080),
        visible=True,
        iconic=False,
        cloaked=0,
        ex_style=WS_EX_TRANSPARENT,
        alpha=None,
    )
    low_alpha = WindowLayerInfo(
        hwnd=9003,
        title="Hud",
        class_name="HudWnd",
        rect=WindowRect(0, 0, 1920, 1080),
        visible=True,
        iconic=False,
        cloaked=0,
        ex_style=WS_EX_LAYERED,
        alpha=15,
    )
    assert is_substantive_occluding_window(transparent) is False
    assert is_substantive_occluding_window(low_alpha) is False
    assert evaluate_window_occlusion(1234, target_rect, [transparent, low_alpha]) == (True, "")

    # 3. Substantive opaque non-cloaked window covering >= 70% -> blocked!
    blocker = WindowLayerInfo(
        hwnd=9004,
        title="Chrome",
        class_name="Chrome_WidgetWin_1",
        rect=WindowRect(100, 100, 900, 850),  # 80% of 1000px width
        visible=True,
        iconic=False,
        cloaked=0,
        ex_style=0,
        alpha=None,
    )
    assert is_substantive_occluding_window(blocker) is True
    ok_occ, reason_occ = evaluate_window_occlusion(1234, target_rect, [ghost, transparent, blocker])
    assert ok_occ is False
    assert "遮挡" in reason_occ

    # 4. Abnormal tiny window < 300x300
    ok_small, reason_small = evaluate_window_occlusion(1234, WindowRect(0, 0, 200, 200), [])
    assert ok_small is False and "尺寸异常" in reason_small

    # 5. Adapter behavior when occluded: poll skips clicking & updates status; send_text raises WindowOccludedError
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    db = Database(tmp_path / "occ.db")
    clicks: list[tuple[int, int]] = []
    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=LocalOCR(),
        window_finder=lambda: (1234, target_rect),
        window_capturer=lambda _r: _make_window_with_slots(title_text="阿哲", red_slots=(0,)),
        click_fn=lambda x, y: clicks.append((x, y)),
        idle_seconds_fn=lambda: 20.0,
        window_occlusion_checker=lambda _h, _r: (False, "窗口被遮挡(80%)"),
    )
    assert adapter.poll_unread_messages({"阿哲"}) == []
    assert adapter.last_window_status == (False, "窗口被遮挡(80%)")
    assert clicks == []

    with pytest.raises(WindowOccludedError):
        adapter.send_text("阿哲", "被遮挡不该发送", copilot_approved=True)
    assert clicks == []


def test_select_visible_session_and_park_to_safe_session(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    db = Database(tmp_path / "park.db")
    ocr = LocalOCR()

    parked_img = _make_window_with_slots(
        title_text="文件传输助手",
        slots={0: "文件传输助手", 1: "阿哲"},
        chat_lines=[("other", "文件传输助手历史")],
        layout=cfg.visual_layout,
    )
    azhe_img = _make_window_with_slots(
        title_text="阿哲",
        slots={0: "文件传输助手", 1: "阿哲"},
        chat_lines=[("other", "在吗")],
        layout=cfg.visual_layout,
    )

    state = {"img": parked_img}
    clicks: list[tuple[int, int]] = []
    w, h = parked_img.size
    sx1, sy1, _, _ = rel_to_crop_box(w, h, cfg.visual_layout.session_list)
    slot_h = int(round(h * cfg.visual_layout.slot_height_ratio))

    def _click(x: int, y: int) -> None:
        clicks.append((x, y))
        # Slot 0 is 文件传输助手, Slot 1 is 阿哲
        if y < sy1 + slot_h:
            state["img"] = parked_img
        else:
            state["img"] = azhe_img

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr("src.visual_adapter.read_clipboard_text", lambda: None)
    monkeypatch.setattr("src.visual_adapter.write_clipboard_text", lambda _t: None)
    monkeypatch.setattr("pyautogui.hotkey", lambda *_a, **_k: None)
    monkeypatch.setattr("pyautogui.press", lambda *_a, **_k: None)

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, w, h)),
        window_capturer=lambda _r: state["img"],
        click_fn=_click,
        idle_seconds_fn=lambda: 15.0,
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )

    # Starts parked at 文件传输助手 -> select_visible_session clicks 阿哲 -> sends -> parks back at 文件传输助手
    assert adapter.send_text("阿哲", "马上回你", copilot_approved=True) is True
    assert len(clicks) == 3  # select 阿哲 + input box + park 文件传输助手
    assert state["img"] is parked_img
    # Next poll with parked screen unchanged must NOT treat 文件传输助手 as new incoming chat
    assert adapter.poll_unread_messages({"阿哲"}) == []


def test_segmented_send_interruption_aborts_remaining_and_extracts_new_incoming(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    db = Database(tmp_path / "seg.db")
    ocr = LocalOCR()

    # Initial chat screen for 阿哲 (anchored near bottom of chat_history like real WeChat)
    img_before = _make_window_with_slots(
        title_text="阿哲",
        slots={0: "文件传输助手", 1: "阿哲"},
        chat_lines=[("other", "晚上出去吗")],
        chat_top_offset=280,
        layout=cfg.visual_layout,
    )
    # After 1st reply sent: our green bubble appears at bottom
    img_after_first = _make_window_with_slots(
        title_text="阿哲",
        slots={0: "文件传输助手", 1: "阿哲"},
        chat_lines=[("other", "晚上出去吗"), ("me", "第一句")],
        chat_top_offset=280,
        layout=cfg.visual_layout,
    )
    # Friend interrupts during inter-sentence delay before 2nd segment (chat scrolls up, new bubble at bottom)
    img_interrupted = _make_window_with_slots(
        title_text="阿哲",
        slots={0: "文件传输助手", 1: "阿哲"},
        chat_lines=[
            ("other", "晚上出去吗"),
            ("me", "第一句"),
            ("other", "等下先别来"),
        ],
        chat_top_offset=220,
        layout=cfg.visual_layout,
    )

    sent_texts: list[str] = []
    # Capture sequence across send_segments:
    # 1. send_text("第一句") -> _pre_send_verify_visual: verify_title_ocr + capture_window
    # 2. after_img settle capture after segment 0
    # 3. curr_img capture before segment 1 -> friend interrupted!
    frames = [img_before, img_before, img_after_first, img_interrupted]

    def _capture(_r: WindowRect) -> Image.Image:
        return frames.pop(0) if frames else img_interrupted

    monkeypatch.setattr("src.visual_adapter.read_clipboard_text", lambda: None)
    monkeypatch.setattr("src.visual_adapter.write_clipboard_text", lambda t: sent_texts.append(t))
    monkeypatch.setattr("pyautogui.hotkey", lambda *_a, **_k: None)
    monkeypatch.setattr("pyautogui.press", lambda *_a, **_k: None)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, 1000, 750)),
        window_capturer=_capture,
        click_fn=lambda _x, _y: None,
        idle_seconds_fn=lambda: 15.0,
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )

    result: SegmentedSendResult = adapter.send_segments(
        "阿哲",
        ["第一句", "第二句", "第三句"],
        delays=[0.0, 2.0, 2.0],
        copilot_approved=True,
        sleep_fn=lambda _s: None,
    )

    assert result.interrupted is True
    assert result.sent_count == 1
    assert result.remaining_replies == ("第二句", "第三句")
    assert sent_texts == ["第一句"]
    assert result.new_incoming is not None
    assert result.new_incoming.contact == "阿哲"
    assert "等下" in result.new_incoming.content or "别来" in result.new_incoming.content


def test_dual_lock_on_pyweixin_and_simulated_adapters(tmp_path: Path) -> None:
    db = Database(tmp_path / "duallock.db")

    # 1. Missing ALLOW_AUTO_SEND -> blocked even if contact.auto_send=True
    cfg_no_env = _make_auto_send_config(allow_auto_send=False, azhe_auto_send=True)
    sim_no_env = SimulatedWeChatAdapter(cfg_no_env, db)
    pywx_no_env = PyWeixinAdapter(cfg_no_env, db)
    with pytest.raises(SafetyLockError):
        sim_no_env.send_text("阿哲", "无env锁")
    with pytest.raises(SafetyLockError):
        pywx_no_env.send_text("阿哲", "无env锁")

    # 2. ALLOW_AUTO_SEND=true but contact.auto_send=False -> blocked
    cfg_no_contact = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=False)
    sim_no_contact = SimulatedWeChatAdapter(cfg_no_contact, db)
    with pytest.raises(SafetyLockError):
        sim_no_contact.send_text("阿哲", "无联系人锁")

    # 3. Both True -> allowed, until emergency_stop is activated
    cfg_both = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    sim_both = SimulatedWeChatAdapter(cfg_both, db)
    assert sim_both.send_text("阿哲", "双锁放行") is True

    db.set_emergency_stop(True)
    with pytest.raises(SafetyLockError):
        sim_both.send_text("阿哲", "急停后拦截")

    # 4. copilot_approved=True works for enabled whitelist contact, still blocks non-whitelist
    assert sim_no_env.send_text("阿哲", "Web批准发送", copilot_approved=True) is True
    with pytest.raises(SafetyLockError):
        sim_no_env.send_text("陌生人", "非白名单批准", copilot_approved=True)


def test_segmented_send_midstream_exception_preserves_partial_progress(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    db = Database(tmp_path / "seg_err.db")
    img = _make_window_with_slots(title_text="阿哲", layout=cfg.visual_layout)

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=LocalOCR(),
        window_finder=lambda: (1234, WindowRect(0, 0, 1000, 750)),
        window_capturer=lambda _r: img,
        click_fn=lambda _x, _y: None,
        idle_seconds_fn=lambda: 20.0,
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )

    monkeypatch.setattr("src.visual_adapter.read_clipboard_text", lambda: None)
    monkeypatch.setattr("src.visual_adapter.write_clipboard_text", lambda _t: None)
    monkeypatch.setattr("pyautogui.press", lambda *_a, **_k: None)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    # 1. Segment 0 failure -> raises normally (sent_count == 0)
    monkeypatch.setattr(
        "pyautogui.hotkey",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom seg 0")),
    )
    with pytest.raises(RuntimeError, match="boom seg 0"):
        adapter.send_segments(
            "阿哲", ["句A", "句B"], copilot_approved=True, sleep_fn=lambda _s: None
        )

    # 2. Segment 1 failure after Segment 0 succeeded -> returns partial SegmentedSendResult
    calls = {"n": 0}

    def _boom_second(*_a, **_k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise WindowOccludedError("occluded midstream")

    monkeypatch.setattr("pyautogui.hotkey", _boom_second)
    res_mid = adapter.send_segments(
        "阿哲", ["句1", "句2", "句3"], copilot_approved=True, sleep_fn=lambda _s: None
    )
    assert res_mid.sent_count == 1
    assert res_mid.interrupted is True
    assert res_mid.remaining_replies == ("句2", "句3")
    assert res_mid.new_incoming is None

    # 3. Trailing meme failure after all text segments succeeded -> returns partial SegmentedSendResult
    meme_file = tmp_path / "m.png"
    Image.new("RGB", (10, 10), (10, 20, 30)).save(meme_file)
    monkeypatch.setattr("pyautogui.hotkey", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "src.visual_adapter.write_clipboard_image",
        lambda _p: (_ for _ in ()).throw(RuntimeError("clipboard image fail")),
    )
    res_meme = adapter.send_segments(
        "阿哲",
        ["完整一句"],
        meme_path=meme_file,
        copilot_approved=True,
        sleep_fn=lambda _s: None,
    )
    assert res_meme.sent_count == 1
    assert res_meme.interrupted is True
    assert res_meme.remaining_replies == ()
    assert res_meme.new_incoming is None


def test_single_char_contact_ocr_title_and_slot_fallback(tmp_path: Path) -> None:
    cfg = load_config()
    db = Database(tmp_path / "single_char.db")
    ocr = LocalOCR()
    layout = cfg.visual_layout

    w, h = 865, 598
    win_img = Image.new("RGB", (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(win_img)
    font_title = _load_cn_font(15)
    font_preview = _load_cn_font(13)

    tx1, ty1, _, _ = rel_to_crop_box(w, h, layout.chat_title)
    draw.text((tx1 + 14, ty1 + 10), "爸", fill=(20, 20, 20), font=font_title)

    sx1, sy1, sx2, _ = rel_to_crop_box(w, h, layout.session_list)
    slot_h = int(round(h * layout.slot_height_ratio))
    # Slot 0: 文件传输助手; Slot 1: single-char '爸' with preview snippet below it
    draw.text((sx1 + 60, sy1 + 10), "文件传输助手", fill=(20, 20, 20), font=font_title)
    draw.text((sx1 + 60, sy1 + slot_h + 10), "爸", fill=(20, 20, 20), font=font_title)
    draw.text(
        (sx1 + 60, sy1 + slot_h + int(slot_h * 0.62)),
        "晚上回家吃饭吗",
        fill=(120, 120, 120),
        font=font_preview,
    )

    assert verify_title_ocr(win_img, layout, ocr) == "爸"

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, w, h)),
        window_capturer=lambda _r: win_img,
        click_fn=lambda _x, _y: None,
    )
    slot_crop = win_img.crop((sx1, sy1 + slot_h, sx2, sy1 + 2 * slot_h))
    slot_texts = [ln.text for ln in adapter._recognize_slot_lines(slot_crop)]
    assert "爸" in slot_texts

    # Blank title crop must still return empty string safely
    blank = Image.new("RGB", (w, h), (250, 250, 250))
    assert verify_title_ocr(blank, layout, ocr) == ""


def test_recognize_short_label_ignores_divider_line() -> None:
    ocr = LocalOCR()
    font = _load_cn_font(15)
    img = Image.new("RGB", (432, 34), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.text((14, 10), "爸", fill=(20, 20, 20), font=font)
    # Full-width horizontal divider at bottom row must not defeat tight-cropping
    draw.line([(0, 32), (431, 32)], fill=(180, 180, 180), width=2)

    lines = ocr.recognize_short_label(img)
    assert [ln.text for ln in lines] == ["爸"]


def test_write_clipboard_text_sets_unicode_and_zh_cn_locale(monkeypatch) -> None:
    import builtins
    import struct
    from src.visual_adapter import write_clipboard_text

    recorded: list[tuple[str, object]] = []

    class _FakeWin32Clipboard:
        CF_UNICODETEXT = 13
        CF_LOCALE = 16

        @staticmethod
        def OpenClipboard():
            recorded.append(("open", None))

        @staticmethod
        def EmptyClipboard():
            recorded.append(("empty", None))

        @staticmethod
        def SetClipboardData(fmt, data):
            recorded.append(("set", (fmt, data)))

        @staticmethod
        def CloseClipboard():
            recorded.append(("close", None))

    real_import = builtins.__import__

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "win32clipboard":
            return _FakeWin32Clipboard
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    write_clipboard_text("刚准备吃 并线得看电流多大")

    assert ("set", (13, "刚准备吃 并线得看电流多大")) in recorded
    assert ("set", (16, struct.pack("<I", 0x0804))) in recorded
    assert recorded[0][0] == "open"
    assert recorded[-1][0] == "close"


def test_session_reorder_below_pinned_slots_still_selected_and_parked(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    db = Database(tmp_path / "reorder.db")
    ocr = LocalOCR()

    # Place 阿哲 at slot 5 and 文件传输助手 at slot 6 (both beyond pinned_slots=5, still inside visible session_list)
    img_pushed = _make_window_with_slots(
        title_text="妈",
        slots={0: "妈", 1: "工作群", 2: "通知", 3: "同学", 4: "新闻", 5: "阿哲", 6: "文件传输助手"},
        chat_lines=[("other", "在吗")],
        layout=cfg.visual_layout,
    )
    img_azhe = _make_window_with_slots(
        title_text="阿哲",
        slots={0: "阿哲", 1: "妈", 2: "工作群", 3: "通知", 4: "同学", 5: "新闻", 6: "文件传输助手"},
        chat_lines=[("other", "在吗")],
        layout=cfg.visual_layout,
    )
    img_parked = _make_window_with_slots(
        title_text="文件传输助手",
        slots={0: "阿哲", 1: "妈", 2: "工作群", 3: "通知", 4: "同学", 5: "新闻", 6: "文件传输助手"},
        chat_lines=[("other", "停泊")],
        layout=cfg.visual_layout,
    )

    state = {"img": img_pushed}
    clicks: list[tuple[int, int]] = []
    w, h = img_pushed.size
    _, sy1, _, _ = rel_to_crop_box(w, h, cfg.visual_layout.session_list)
    slot_h = int(round(h * cfg.visual_layout.slot_height_ratio))

    def _click(x: int, y: int) -> None:
        clicks.append((x, y))
        if x < w * 0.35:
            slot_idx = max(0, int((y - sy1) // slot_h))
            if slot_idx == 5:
                state["img"] = img_azhe
            elif slot_idx == 6:
                state["img"] = img_parked

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr("src.visual_adapter.read_clipboard_text", lambda: None)
    monkeypatch.setattr("src.visual_adapter.write_clipboard_text", lambda _t: None)
    monkeypatch.setattr("pyautogui.hotkey", lambda *_a, **_k: None)
    monkeypatch.setattr("pyautogui.press", lambda *_a, **_k: None)

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, w, h)),
        window_capturer=lambda _r: state["img"],
        click_fn=_click,
        idle_seconds_fn=lambda: 15.0,
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )

    assert adapter.send_text("阿哲", "刚看到消息", copilot_approved=True) is True
    assert state["img"] is img_parked
    assert len(clicks) == 3  # select slot 5 -> input_click -> park slot 6


def test_send_clicks_wechat_send_button_and_idle_guard_can_be_disabled(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _make_auto_send_config(allow_auto_send=True, azhe_auto_send=True)
    cfg = replace(cfg, wechat=replace(cfg.wechat, idle_guard_enabled=False))
    db = Database(tmp_path / "app.db")
    ocr = LocalOCR()

    img = _make_window_with_slots(
        title_text="阿哲",
        slots={0: "文件传输助手", 1: "阿哲"},
        chat_lines=[("other", "在吗")],
        layout=cfg.visual_layout,
    )
    draw = ImageDraw.Draw(img)
    w, h = img.size
    ix1, iy1, ix2, iy2 = rel_to_crop_box(w, h, cfg.visual_layout.input_area)
    # Draw realistic WeChat Send button in bottom-right corner of input_area
    btn_box = (ix2 - 86, iy2 - 40, ix2 - 12, iy2 - 8)
    draw.rounded_rectangle(btn_box, radius=6, fill=(225, 225, 225))
    draw.text((btn_box[0] + 18, btn_box[1] + 7), "发送", fill=(110, 110, 110), font=_load_cn_font(16))

    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr("src.visual_adapter.read_clipboard_text", lambda: None)
    monkeypatch.setattr("src.visual_adapter.write_clipboard_text", lambda t: events.append(("write", t)))
    monkeypatch.setattr("pyautogui.hotkey", lambda *args: events.append(("hotkey", args)))
    monkeypatch.setattr("pyautogui.press", lambda key: events.append(("press", key)))

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, w, h)),
        window_capturer=lambda _r: img,
        click_fn=lambda x, y: events.append(("click", (x, y))),
        idle_seconds_fn=lambda: 0.1,  # User actively moving mouse, but idle_guard_enabled=False
        window_occlusion_checker=lambda _h, _r: (True, ""),
    )

    # Should send directly without UserBusyDeferredError and click the green/gray 发送 button
    assert adapter.send_text("阿哲", "在的", copilot_approved=False) is True
    click_pts = [val for kind, val in events if kind == "click"]
    assert len(click_pts) == 3  # input_click -> Send button -> park_to_safe_session
    send_click = click_pts[1]
    assert btn_box[0] - 8 <= send_click[0] <= btn_box[2] + 8
    assert btn_box[1] - 8 <= send_click[1] <= btn_box[3] + 8
    assert ("press", "enter") not in events  # Clicked 发送 button directly instead of fragile Enter key
    assert events.index(("hotkey", ("ctrl", "v"))) < events.index(("click", send_click))
