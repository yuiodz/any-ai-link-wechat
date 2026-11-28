"""Unit tests for VisualWeChatAdapter: red dot scan, green bubble cutoff, multiselect OCR block, title mismatch abort, and debug_regions."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from src.config import SafetyLockError, VisualLayoutConfig, load_config
from src.db import Database
from src.tools.check_env import dump_regions_from_image
from src.vision import SAFE_MEDIA_FALLBACK, VisionService
from src.visual_adapter import (
    LocalOCR,
    VisualWeChatAdapter,
    WindowRect,
    check_and_clear_multiselect_ocr,
    detect_unread_red_dots,
    extract_incoming_below_my_bubble,
    find_last_my_green_bubble_bottom,
    rel_to_crop_box,
    verify_title_ocr,
)
from src.wechat_adapter import MultiSelectBlockedError, WindowTitleMismatchError


def _load_cn_font(size: int = 24):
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


def _make_mock_window_image(
    title_text: str = "阿哲",
    input_bar_text: str = "",
    red_slots: tuple[int, ...] = (),
    width: int = 1000,
    height: int = 750,
    layout: VisualLayoutConfig | None = None,
) -> Image.Image:
    cfg_layout = layout or VisualLayoutConfig()
    img = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    font = _load_cn_font(24)

    # Session list background
    sx1, sy1, sx2, sy2 = rel_to_crop_box(width, height, cfg_layout.session_list)
    draw.rectangle([sx1, sy1, sx2, sy2], fill=(235, 235, 235))
    slot_h = int(round(height * cfg_layout.slot_height_ratio))
    for slot in red_slots:
        top = sy1 + slot * slot_h
        # Draw WeChat unread red badge on top-right of avatar inside slot
        bx, by = sx1 + 42, top + 12
        draw.ellipse([bx, by, bx + 14, by + 14], fill=(250, 81, 81))
    # Draw colorful warm-red avatar noise in slot 4 to verify anti-false-positive red filter
    top4 = sy1 + 4 * slot_h
    draw.rectangle([sx1 + 6, top4 + 8, sx1 + 40, top4 + 42], fill=(215, 48, 48))

    # Top title bar
    tx1, ty1, tx2, ty2 = rel_to_crop_box(width, height, cfg_layout.chat_title)
    draw.rectangle([tx1, ty1, tx2, ty2], fill=(245, 245, 245))
    if title_text:
        draw.text((tx1 + 16, ty1 + 10), title_text, fill=(20, 20, 20), font=font)

    # Bottom input area
    ix1, iy1, ix2, iy2 = rel_to_crop_box(width, height, cfg_layout.input_area)
    draw.rectangle([ix1, iy1, ix2, iy2], fill=(245, 245, 245))
    if input_bar_text:
        draw.text((ix1 + 30, iy1 + 40), input_bar_text, fill=(30, 30, 30), font=font)

    return img


def test_config_defaults_to_visual_adapter() -> None:
    cfg = load_config()
    assert cfg.wechat.adapter == "visual"
    assert cfg.visual_layout.pinned_slots == 5


def test_red_dot_pixel_detection_on_top_pinned_slots() -> None:
    layout = VisualLayoutConfig()
    win_img = _make_mock_window_image(red_slots=(0, 3), layout=layout)
    hits = detect_unread_red_dots(win_img, layout)
    assert [h.slot_index for h in hits] == [0, 3]
    assert all(h.red_pixel_count >= layout.min_red_pixels for h in hits)

    empty_img = _make_mock_window_image(red_slots=(), layout=layout)
    assert detect_unread_red_dots(empty_img, layout) == []


def test_green_bubble_cutoff_extracts_only_newer_friend_message() -> None:
    layout = VisualLayoutConfig()
    ocr = LocalOCR()  # Real RapidOCR engine
    font = _load_cn_font(22)

    chat_img = Image.new("RGB", (650, 480), (245, 245, 245))
    draw = ImageDraw.Draw(chat_img)

    # 1. Old friend message ABOVE our green bubble (must be excluded!)
    draw.rounded_rectangle([65, 20, 320, 70], radius=8, fill=(255, 255, 255))
    draw.text((80, 32), "旧消息不要读", fill=(20, 20, 20), font=font)

    # 2. Our green bubble on the right (#95EC69)
    draw.rounded_rectangle([350, 100, 585, 155], radius=8, fill=(149, 236, 105))
    draw.text((370, 114), "我发过的话", fill=(20, 20, 20), font=font)

    # 3. New friend message BELOW our green bubble (must be extracted!)
    draw.rounded_rectangle([65, 190, 360, 245], radius=8, fill=(255, 255, 255))
    draw.text((80, 202), "晚上去吃烧烤不", fill=(20, 20, 20), font=font)

    cutoff_y = find_last_my_green_bubble_bottom(chat_img, layout)
    assert 150 <= cutoff_y <= 165

    text, msg_type, _ = extract_incoming_below_my_bubble(chat_img, layout, ocr)
    assert msg_type == "文本"
    assert "晚上" in text or "烧烤" in text
    assert "旧消息" not in text
    assert "我发过的话" not in text


def test_non_text_meme_block_degrades_safely_below_green_bubble() -> None:
    layout = VisualLayoutConfig()
    ocr = LocalOCR()
    cfg = load_config()
    vision = VisionService(cfg.llm)

    chat_img = Image.new("RGB", (650, 460), (245, 245, 245))
    draw = ImageDraw.Draw(chat_img)
    # Our green bubble
    draw.rounded_rectangle([360, 40, 580, 90], radius=8, fill=(149, 236, 105))
    # Colorful non-text sticker/meme block below green bubble on the left message column
    draw.rectangle([90, 140, 190, 240], fill=(70, 130, 230))
    draw.ellipse([110, 160, 170, 220], fill=(245, 210, 60))

    text, msg_type, _ = extract_incoming_below_my_bubble(chat_img, layout, ocr, vision)
    assert msg_type == "图片"
    assert text == SAFE_MEDIA_FALLBACK


def test_multiselect_ocr_interception_and_recovery(tmp_path: Path) -> None:
    layout = VisualLayoutConfig()

    class _FakeMultiOCR(LocalOCR):
        def __init__(self, texts_sequence: list[str]) -> None:
            super().__init__(engine=None)
            self._seq = list(texts_sequence)

        def recognize(self, image):
            from src.visual_adapter import OCRLine

            txt = self._seq.pop(0) if self._seq else ""
            if not txt:
                return []
            return [OCRLine(text=txt, score=0.99, bbox=(10, 10, 180, 40))]

    img_blocked = _make_mock_window_image(title_text="文件传输助手", input_bar_text="逐条转发 合并转发")
    img_clean = _make_mock_window_image(title_text="文件传输助手", input_bar_text="")

    # Case 1: Esc clears multi-select bar -> recovered
    esc_called = {"n": 0}
    ok_recovered, attempted = check_and_clear_multiselect_ocr(
        img_blocked,
        layout,
        _FakeMultiOCR(["逐条转发 合并转发", ""]),
        recapture_fn=lambda: img_clean,
        send_esc_fn=lambda: esc_called.__setitem__("n", esc_called["n"] + 1),
    )
    assert ok_recovered is True
    assert attempted is True
    assert esc_called["n"] == 1

    # Case 2: Real RapidOCR check + failure to clear aborts send_text
    cfg = load_config()
    db = Database(tmp_path / "visual_ms.db")
    real_ocr = LocalOCR()
    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=real_ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, 1000, 750)),
        window_capturer=lambda _r: img_blocked,
    )
    # Bypass pyautogui Esc failure inside non-interactive sandbox by monkeypatching Esc cleanly
    import pyautogui

    original_press = pyautogui.press
    pyautogui.press = lambda *_args, **_kwargs: None
    try:
        with pytest.raises(MultiSelectBlockedError):
            adapter.send_text("文件传输助手", "[Self-Test] check", is_self_test=True)
    finally:
        pyautogui.press = original_press


def test_title_mismatch_aborts_send_and_copilot_lock(tmp_path: Path) -> None:
    cfg = load_config()
    db = Database(tmp_path / "visual_title.db")
    ocr = LocalOCR()
    wrong_title_img = _make_mock_window_image(title_text="张三", input_bar_text="")

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, 1000, 750)),
        window_capturer=lambda _r: wrong_title_img,
    )

    # Copilot lock blocks real contacts immediately
    with pytest.raises(SafetyLockError):
        adapter.send_text("阿哲", "测试发送", is_self_test=False)

    # Self-test aborts when OCR title != 文件传输助手
    with pytest.raises(WindowTitleMismatchError):
        adapter.send_text("文件传输助手", "[Self-Test] hello", is_self_test=True)


def test_dump_regions_with_real_ocr_reads_title_and_saves_png(tmp_path: Path) -> None:
    layout = VisualLayoutConfig()
    ocr = LocalOCR()
    win_img = _make_mock_window_image(title_text="文件传输助手", red_slots=(0,), layout=layout)
    out_png = tmp_path / "debug_regions.png"

    title, saved = dump_regions_from_image(win_img, layout, ocr, out_png)
    assert saved.exists()
    assert title == "文件传输助手"
    assert verify_title_ocr(win_img, layout, ocr) == "文件传输助手"


def test_poll_idle_updates_cache_and_skips_non_whitelist_red_dots(tmp_path: Path) -> None:
    cfg = load_config()
    db = Database(tmp_path / "visual_poll.db")
    ocr = LocalOCR()
    font = _load_cn_font(22)

    win_img = _make_mock_window_image(
        title_text="文件传输助手",
        red_slots=(0, 1),
        layout=cfg.visual_layout,
    )
    draw = ImageDraw.Draw(win_img)
    w, h = win_img.size
    sx1, sy1, _, _ = rel_to_crop_box(w, h, cfg.visual_layout.session_list)
    slot_h = int(round(h * cfg.visual_layout.slot_height_ratio))
    # Slot 0 is non-whitelisted '公众号', Slot 1 is whitelisted '阿哲'
    draw.text((sx1 + 65, sy1 + 14), "公众号", fill=(20, 20, 20), font=font)
    draw.text((sx1 + 65, sy1 + slot_h + 14), "阿哲", fill=(20, 20, 20), font=font)

    opened_azhe_img = _make_mock_window_image(
        title_text="阿哲",
        red_slots=(),
        layout=cfg.visual_layout,
    )
    draw2 = ImageDraw.Draw(opened_azhe_img)
    cx1, cy1, _, _ = rel_to_crop_box(w, h, cfg.visual_layout.chat_history)
    draw2.text((cx1 + 80, cy1 + 40), "今晚吃烧烤吗", fill=(20, 20, 20), font=font)

    clicked: list[tuple[int, int]] = []
    frames = [win_img, opened_azhe_img]

    def _capture(_r: WindowRect) -> Image.Image:
        return frames.pop(0) if frames else opened_azhe_img

    adapter = VisualWeChatAdapter(
        cfg=cfg,
        db=db,
        ocr=ocr,
        window_finder=lambda: (1234, WindowRect(0, 0, w, h)),
        window_capturer=_capture,
        click_fn=lambda x, y: clicked.append((x, y)),
    )

    msgs = adapter.poll_unread_messages({"阿哲"})
    # Must click ONLY slot 1 ('阿哲'), never slot 0 ('公众号')
    assert len(clicked) == 1
    assert clicked[0][1] > sy1 + slot_h
    assert len(msgs) == 1
    assert msgs[0].contact == "阿哲"
    assert "烧烤" in msgs[0].content

    # Subsequent idle poll with unchanged frame must not spin OCR or click
    class _ForbiddenOCR(LocalOCR):
        def recognize(self, image):
            raise AssertionError("Idle poll should not invoke OCR")

    adapter.ocr = _ForbiddenOCR()
    assert adapter.poll_unread_messages({"阿哲"}) == []
