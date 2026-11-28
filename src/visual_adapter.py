"""Pure visual WeChat 4.2 adapter using Win32 rects, mss, pixel heuristics, RapidOCR, and clipboard paste."""

from __future__ import annotations

import ctypes
import io
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from src.config import (
    AppConfig,
    LOCKED_MODE,
    RelativeRect,
    SafetyLockError,
    VisualLayoutConfig,
)
from src.db import Database
from src.vision import SAFE_MEDIA_FALLBACK, VisionService
from src.wechat_adapter import (
    DuplicateOrSelfError,
    IncomingMessage,
    MultiSelectBlockedError,
    SELF_TEST_PREFIX,
    SELF_TEST_TARGET,
    WindowTitleMismatchError,
)

logger = logging.getLogger(__name__)

_TIMESTAMP_LINE_RE = re.compile(
    r"^(?:(?:\d{4}[年/-])?\d{1,2}[月/-]\d{1,2}[日]?\s*)?(?:昨天|今天|星期[一二三四五六日]|上午|下午|晚上)?\s*\d{1,2}:\d{2}$"
)
_WECHAT_TITLES = ("微信", "Weixin", "WeChat")


@dataclass(frozen=True)
class WindowRect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    def crop_box(self, rel: RelativeRect) -> tuple[int, int, int, int]:
        """Convert relative ratios into local pixel coordinates (x1, y1, x2, y2) inside window image."""
        return rel_to_crop_box(self.width, self.height, rel)

    def screen_point(self, rel_x: float, rel_y: float) -> tuple[int, int]:
        """Convert relative ratios into absolute physical screen coordinates."""
        return (
            self.left + int(round(self.width * rel_x)),
            self.top + int(round(self.height * rel_y)),
        )


@dataclass(frozen=True)
class OCRLine:
    text: str
    score: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class RedDotHit:
    slot_index: int
    red_pixel_count: int
    click_rel_x: float
    click_rel_y: float
    slot_box: tuple[int, int, int, int] = (0, 0, 0, 0)


def rel_to_crop_box(width: int, height: int, rel: RelativeRect) -> tuple[int, int, int, int]:
    """Map relative box ratios to integer pixel crop box (x1, y1, x2, y2)."""
    x1 = max(0, min(width - 1, int(round(width * rel.x1))))
    y1 = max(0, min(height - 1, int(round(height * rel.y1))))
    x2 = max(x1 + 1, min(width, int(round(width * rel.x2))))
    y2 = max(y1 + 1, min(height, int(round(height * rel.y2))))
    return (x1, y1, x2, y2)


def enable_dpi_awareness() -> None:
    """Ensure GetWindowRect matches physical pixels returned by mss under DPI scaling."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def find_wechat_window() -> tuple[int, WindowRect] | None:
    """Locate visible WeChat Win32 window (class containing 'Qt', title '微信'/'Weixin')."""
    enable_dpi_awareness()
    try:
        import win32gui  # type: ignore
    except Exception:
        return None

    candidates: list[tuple[int, int, WindowRect]] = []

    def _cb(hwnd: int, _lparam: Any) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            cls = win32gui.GetClassName(hwnd)
            title = win32gui.GetWindowText(hwnd)
            if "Qt" in cls and title in _WECHAT_TITLES:
                l, t, r, b = win32gui.GetWindowRect(hwnd)
                rect = WindowRect(left=int(l), top=int(t), right=int(r), bottom=int(b))
                if rect.width >= 300 and rect.height >= 300:
                    candidates.append((rect.width * rect.height, int(hwnd), rect))
        except Exception:
            pass
        return True

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        for cls_name in ("Qt51514QWindowIcon",):
            for title_name in _WECHAT_TITLES:
                hwnd = int(win32gui.FindWindow(cls_name, title_name) or 0)
                if hwnd and win32gui.IsWindowVisible(hwnd):
                    l, t, r, b = win32gui.GetWindowRect(hwnd)
                    rect = WindowRect(left=int(l), top=int(t), right=int(r), bottom=int(b))
                    if rect.width >= 300 and rect.height >= 300:
                        candidates.append((rect.width * rect.height, hwnd, rect))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_hwnd, best_rect = candidates[0]
    return best_hwnd, best_rect


def capture_window_image(rect: WindowRect) -> Image.Image:
    """Capture exact WeChat window rectangle via mss (DPI-aware, supports multi-monitor)."""
    enable_dpi_awareness()
    import mss  # type: ignore

    mss_cls = getattr(mss, "MSS", mss.mss)
    region = {
        "left": rect.left,
        "top": rect.top,
        "width": rect.width,
        "height": rect.height,
    }
    with mss_cls() as sct:
        raw = sct.grab(region)
        return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")


class LocalOCR:
    """Offline Chinese OCR wrapper backed by rapidocr-onnxruntime."""

    def __init__(self, engine: Any = None) -> None:
        self._engine = engine

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image: Image.Image | np.ndarray) -> list[OCRLine]:
        arr = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else image
        if arr.size == 0 or arr.shape[0] < 4 or arr.shape[1] < 4:
            return []
        engine = self._get_engine()
        result, _ = engine(arr)
        if not result:
            return []

        lines: list[OCRLine] = []
        for item in result:
            if not item or len(item) < 2:
                continue
            pts = item[0]
            text = str(item[1]).strip()
            score = float(item[2]) if len(item) > 2 else 1.0
            if not text:
                continue
            xs = [int(round(p[0])) for p in pts]
            ys = [int(round(p[1])) for p in pts]
            lines.append(
                OCRLine(
                    text=text,
                    score=score,
                    bbox=(min(xs), min(ys), max(xs), max(ys)),
                )
            )
        lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
        return lines

    def recognize_text(self, image: Image.Image | np.ndarray, sep: str = "\n") -> str:
        return sep.join(line.text for line in self.recognize(image))


def detect_unread_red_dots(
    window_img: Image.Image,
    layout: VisualLayoutConfig,
) -> list[RedDotHit]:
    """Scan ONLY the top N pinned session slots for WeChat unread red badge pixel clusters."""
    w, h = window_img.size
    sx1, sy1, sx2, sy2 = rel_to_crop_box(w, h, layout.session_list)
    slot_h = max(12, int(round(h * layout.slot_height_ratio)))
    arr = np.array(window_img.convert("RGB"), dtype=np.int16)

    hits: list[RedDotHit] = []
    for idx in range(layout.pinned_slots):
        top = sy1 + idx * slot_h
        bottom = min(sy2, top + slot_h)
        if bottom - top < 10:
            break
        # Scan left avatar/badge sub-region (first 45% of session item width)
        badge_right = min(sx2, sx1 + max(20, int((sx2 - sx1) * 0.45)))
        patch = arr[top:bottom, sx1:badge_right]
        r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        # Match WeChat uniform #FA5151 unread badge (rejects warm/red avatar photos)
        red_mask = (
            (r >= 230)
            & (g >= 62)
            & (g <= 104)
            & (b >= 62)
            & (b <= 104)
            & (np.abs(g - b) <= 14)
        )
        count = int(np.count_nonzero(red_mask))
        if count >= layout.min_red_pixels:
            click_x = (sx1 + sx2) / 2.0 / max(1, w)
            click_y = (top + bottom) / 2.0 / max(1, h)
            hits.append(
                RedDotHit(
                    slot_index=idx,
                    red_pixel_count=count,
                    click_rel_x=click_x,
                    click_rel_y=click_y,
                    slot_box=(sx1, top, sx2, bottom),
                )
            )
    return hits


def slot_matches_whitelist(
    slot_lines: list[OCRLine],
    whitelist: set[str],
    never_reply_names: tuple[str, ...] | set[str],
) -> bool:
    """Verify via slot OCR that a red-dot row belongs to an enabled whitelist contact before clicking."""
    if not slot_lines:
        return False

    def _norm(val: str) -> str:
        return unicodedata.normalize("NFKC", val).strip()

    norm_never = {_norm(n) for n in never_reply_names if _norm(n)}
    norm_wl = {_norm(n) for n in whitelist if _norm(n)}
    texts = [_norm(line.text) for line in slot_lines if _norm(line.text)]

    for t in texts:
        if t in norm_never:
            return False

    for t in texts:
        if t in norm_wl:
            return True
        if t.endswith("...") and len(t) >= 4:
            prefix = t[:-3]
            if any(w.startswith(prefix) for w in norm_wl):
                return True
    return False


def compute_chat_diff(prev_crop: Image.Image | None, curr_crop: Image.Image) -> float:
    """Zero-cost pixel difference check on right chat_history crop."""
    if prev_crop is None:
        return 255.0
    a = np.array(prev_crop.convert("L").resize((64, 64)), dtype=np.float32)
    b = np.array(curr_crop.convert("L").resize((64, 64)), dtype=np.float32)
    return float(np.mean(np.abs(a - b)))


def verify_title_ocr(
    window_img: Image.Image,
    layout: VisualLayoutConfig,
    ocr: LocalOCR,
) -> str:
    """OCR top-right chat title bar and return normalized primary title string."""
    w, h = window_img.size
    box = rel_to_crop_box(w, h, layout.chat_title)
    title_crop = window_img.crop(box)
    lines = ocr.recognize(title_crop)
    if not lines:
        return ""
    return lines[0].text.strip()


def check_and_clear_multiselect_ocr(
    window_img: Image.Image,
    layout: VisualLayoutConfig,
    ocr: LocalOCR,
    recapture_fn: Callable[[], Image.Image] | None = None,
    send_esc_fn: Callable[[], None] | None = None,
) -> tuple[bool, bool]:
    """OCR bottom input_area for multi-select keywords ('逐条转发'/'合并转发'); attempt Esc exit if hit."""
    def _has_multiselect(img: Image.Image) -> bool:
        w, h = img.size
        crop = img.crop(rel_to_crop_box(w, h, layout.input_area))
        txt = ocr.recognize_text(crop, sep=" ")
        return any(kw in txt for kw in layout.multiselect_keywords)

    if not _has_multiselect(window_img):
        return True, False

    if send_esc_fn is not None:
        send_esc_fn()
    else:
        import pyautogui  # type: ignore

        pyautogui.press("esc")
        time.sleep(0.25)

    next_img = recapture_fn() if recapture_fn is not None else window_img
    return (not _has_multiselect(next_img)), True


def find_last_my_green_bubble_bottom(
    chat_img: Image.Image,
    layout: VisualLayoutConfig,
) -> int:
    """Locate Y-bottom of the bottom-most right-side green bubble (our own sent message)."""
    arr = np.array(chat_img.convert("RGB"), dtype=np.int16)
    h, w, _ = arr.shape
    start_x = min(w - 1, max(0, int(w * layout.green_scan_start_x_ratio)))
    right_slice = arr[:, start_x:]

    r, g, b = right_slice[:, :, 0], right_slice[:, :, 1], right_slice[:, :, 2]
    green_mask = (
        (g >= layout.green_min_g)
        & ((g - r) >= layout.green_min_g_minus_r)
        & ((g - b) >= layout.green_min_g_minus_b)
    )
    row_counts = np.count_nonzero(green_mask, axis=1)
    green_rows = np.where(row_counts >= layout.green_min_row_pixels)[0]
    if green_rows.size == 0:
        return 0

    spans: list[tuple[int, int]] = []
    span_start = int(green_rows[0])
    prev_y = span_start
    for y in green_rows[1:]:
        yi = int(y)
        if yi - prev_y <= 6:
            prev_y = yi
        else:
            if prev_y - span_start >= 10:
                spans.append((span_start, prev_y))
            span_start = yi
            prev_y = yi
    if prev_y - span_start >= 10:
        spans.append((span_start, prev_y))

    if not spans:
        return 0
    return min(h, spans[-1][1] + 2)


def has_non_text_image_block(
    region_img: Image.Image,
    ocr_lines: list[OCRLine],
    layout: VisualLayoutConfig,
    bg_rgb: tuple[int, int, int] | None = None,
) -> bool:
    """Detect whether left message column contains a sizable non-text image/meme block."""
    arr = np.array(region_img.convert("RGB"), dtype=np.int16)
    h, w, _ = arr.shape
    if h < layout.image_block_min_height or w < layout.image_block_min_width:
        return False

    if bg_rgb is None:
        # Estimate chat background from right-most margin strip
        margin = arr[:, max(0, w - 10) :]
        med = np.median(margin.reshape(-1, 3), axis=0)
        bg = med.astype(np.int16)
    else:
        bg = np.array(bg_rgb, dtype=np.int16)

    diff = np.max(np.abs(arr - bg.reshape(1, 1, 3)), axis=2)
    fg_mask = diff > layout.bg_color_tolerance

    # Restrict to left/middle message column (exclude left avatar strip and far-right margin)
    col_x1 = int(w * layout.image_scan_x1_ratio)
    col_x2 = int(w * layout.image_scan_x2_ratio)
    fg_mask[:, :col_x1] = False
    fg_mask[:, col_x2:] = False

    # Mask out OCR text boxes (plus small padding) so normal text bubbles don't trigger image detection
    for line in ocr_lines:
        bx1, by1, bx2, by2 = line.bbox
        px1 = max(0, bx1 - 10)
        py1 = max(0, by1 - 10)
        px2 = min(w, bx2 + 10)
        py2 = min(h, by2 + 10)
        fg_mask[py1:py2, px1:px2] = False

    ys, xs = np.where(fg_mask)
    if xs.size == 0:
        return False

    span_w = int(xs.max() - xs.min() + 1)
    span_h = int(ys.max() - ys.min() + 1)
    min_area = layout.image_block_min_width * layout.image_block_min_height * 0.25
    return (
        span_w >= layout.image_block_min_width
        and span_h >= layout.image_block_min_height
        and xs.size >= min_area
    )


def extract_incoming_below_my_bubble(
    chat_img: Image.Image,
    layout: VisualLayoutConfig,
    ocr: LocalOCR,
    vision: VisionService | None = None,
) -> tuple[str, str, Image.Image | None]:
    """Extract only friend messages strictly below the bottom-most green bubble."""
    w, h = chat_img.size
    cutoff_y = find_last_my_green_bubble_bottom(chat_img, layout)
    if h - cutoff_y < 14:
        return "", "文本", None

    new_region = chat_img.crop((0, cutoff_y, w, h))
    # Estimate background color from full chat_img right margin for accuracy
    chat_arr = np.array(chat_img.convert("RGB"), dtype=np.int16)
    bg_med = tuple(int(v) for v in np.median(chat_arr[:, max(0, w - 10) :].reshape(-1, 3), axis=0))

    ocr_lines = ocr.recognize(new_region)
    text_lines: list[str] = []
    for line in ocr_lines:
        cx = (line.bbox[0] + line.bbox[2]) / 2.0
        # Ignore centered time dividers and far-left avatar text noise
        if _TIMESTAMP_LINE_RE.match(line.text):
            continue
        if cx < w * 0.09 or cx > w * 0.85:
            continue
        text_lines.append(line.text)

    has_img = has_non_text_image_block(new_region, ocr_lines, layout, bg_rgb=bg_med)
    merged_text = "\n".join(text_lines).strip()

    if has_img:
        if vision is not None and vision.llm_cfg.has_vision:
            buf = io.BytesIO()
            new_region.save(buf, format="PNG")
            media_desc = vision.describe_image_bytes(buf.getvalue(), mime_suffix="png")
        else:
            media_desc = SAFE_MEDIA_FALLBACK
        if merged_text:
            return f"{merged_text}\n{media_desc}", "图片", new_region
        return media_desc, "图片", new_region

    return merged_text, "文本", new_region


def draw_debug_regions(
    window_img: Image.Image,
    layout: VisualLayoutConfig,
    title_text: str = "",
) -> Image.Image:
    """Annotate relative detection regions (red/green/blue boxes) onto debug_regions image."""
    annotated = window_img.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size

    specs = (
        ("session_list", layout.session_list, (235, 50, 50)),
        ("chat_title", layout.chat_title, (40, 120, 255)),
        ("chat_history", layout.chat_history, (30, 195, 85)),
        ("input_area", layout.input_area, (235, 130, 30)),
    )
    for name, rel, color in specs:
        x1, y1, x2, y2 = rel_to_crop_box(w, h, rel)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{name}" + (f": {title_text}" if name == "chat_title" and title_text else "")
        draw.text((x1 + 6, y1 + 4), label, fill=color)

    # Draw pinned slots inside session_list in thin red
    sx1, sy1, sx2, sy2 = rel_to_crop_box(w, h, layout.session_list)
    slot_h = max(12, int(round(h * layout.slot_height_ratio)))
    for i in range(layout.pinned_slots):
        t = sy1 + i * slot_h
        b = min(sy2, t + slot_h)
        if b - t < 10:
            break
        draw.rectangle([sx1 + 2, t + 1, sx2 - 2, b - 1], outline=(255, 110, 110), width=1)

    # Crosshair at input_click
    cx = int(round(w * layout.input_click_x))
    cy = int(round(h * layout.input_click_y))
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=(40, 120, 255), width=2)
    return annotated


def write_clipboard_text(text: str) -> None:
    """Write Unicode text into Windows clipboard with retry."""
    import win32clipboard  # type: ignore

    for attempt in range(5):
        try:
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
                return
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(0.05)


def write_clipboard_image(image_path: Path) -> None:
    """Write image bytes as CF_DIB bitmap into Windows clipboard."""
    import win32clipboard  # type: ignore

    img = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    dib_data = buf.getvalue()[14:]  # Strip 14-byte BITMAPFILEHEADER -> BITMAPINFOHEADER + pixels

    for attempt in range(5):
        try:
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32clipboard.CF_DIB, dib_data)
                return
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(0.05)


class VisualWeChatAdapter:
    """Pure visual + local OCR WeChat 4.2 adapter bypassing UIA restrictions."""

    def __init__(
        self,
        cfg: AppConfig,
        db: Database,
        ocr: LocalOCR | None = None,
        vision: VisionService | None = None,
        window_finder: Callable[[], tuple[int, WindowRect] | None] | None = None,
        window_capturer: Callable[[WindowRect], Image.Image] | None = None,
        click_fn: Callable[[int, int], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.layout = cfg.visual_layout
        self.ocr = ocr or LocalOCR()
        self.vision = vision or VisionService(cfg.llm)
        self._find_window = window_finder or find_wechat_window
        self._capture_window = window_capturer or capture_window_image
        self._click_fn = click_fn
        self._last_chat_crop: Image.Image | None = None
        self._self_test_sent_count = 0

    def _click_point(self, x: int, y: int) -> None:
        if self._click_fn is not None:
            self._click_fn(x, y)
            return
        import pyautogui  # type: ignore

        pyautogui.click(x, y)

    def _focus_window(self, hwnd: int) -> None:
        try:
            import win32con  # type: ignore
            import win32gui  # type: ignore

            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
            time.sleep(0.1)
        except Exception as exc:
            logger.debug("SetForegroundWindow skipped: %s", exc)

    def _read_verified_chat(
        self,
        hwnd: int,
        rect: WindowRect,
        win_img: Image.Image,
        whitelist: set[str],
    ) -> IncomingMessage | None:
        w, h = win_img.size
        chat_crop = win_img.crop(rel_to_crop_box(w, h, self.layout.chat_history))
        self._last_chat_crop = chat_crop

        title = verify_title_ocr(win_img, self.layout, self.ocr)
        if not title or title not in whitelist or title in self.cfg.wechat.never_reply_names:
            logger.debug("Visual title %r not in enabled whitelist; skipping.", title)
            return None

        is_clear, _ = check_and_clear_multiselect_ocr(
            win_img,
            self.layout,
            self.ocr,
            recapture_fn=lambda: self._capture_window(rect),
        )
        if not is_clear:
            logger.warning("Multi-select mode still occluding input_area for %r; aborting read.", title)
            return None

        text, msg_type, _ = extract_incoming_below_my_bubble(
            chat_crop, self.layout, self.ocr, self.vision
        )
        if not text:
            return None

        return IncomingMessage(
            contact=title,
            sender=title,
            content=text,
            msg_type=msg_type,
            is_self=False,
        )

    def poll_unread_messages(self, whitelist: set[str]) -> list[IncomingMessage]:
        """Zero-cost pixel scan -> slot whitelist OCR -> title check -> green-bubble-cutoff."""
        located = self._find_window()
        if not located:
            return []
        hwnd, rect = located
        win_img = self._capture_window(rect)
        w, h = win_img.size

        collected: list[IncomingMessage] = []
        curr_chat_crop = win_img.crop(rel_to_crop_box(w, h, self.layout.chat_history))
        chat_changed = compute_chat_diff(self._last_chat_crop, curr_chat_crop) >= self.layout.chat_diff_threshold
        red_dots = detect_unread_red_dots(win_img, self.layout)

        if not chat_changed and not red_dots:
            self._last_chat_crop = curr_chat_crop
            return []

        if chat_changed:
            msg = self._read_verified_chat(hwnd, rect, win_img, whitelist)
            if msg is not None:
                collected.append(msg)

        whitelist_hits: list[RedDotHit] = []
        for hit in red_dots:
            if hit.slot_box[2] > hit.slot_box[0] and hit.slot_box[3] > hit.slot_box[1]:
                slot_crop = win_img.crop(hit.slot_box)
                slot_lines = self.ocr.recognize(slot_crop)
                if not slot_matches_whitelist(slot_lines, whitelist, self.cfg.wechat.never_reply_names):
                    logger.debug(
                        "Skipping red dot at slot %d (not in whitelist: %s)",
                        hit.slot_index,
                        [l.text for l in slot_lines],
                    )
                    continue
            whitelist_hits.append(hit)

        if whitelist_hits:
            if self._click_fn is None:
                self._focus_window(hwnd)
            for hit in whitelist_hits:
                sx, sy = rect.screen_point(hit.click_rel_x, hit.click_rel_y)
                self._click_point(sx, sy)
                time.sleep(0.25)
                next_img = self._capture_window(rect)
                msg = self._read_verified_chat(hwnd, rect, next_img, whitelist)
                if msg is not None and not any(
                    m.contact == msg.contact and m.content == msg.content for m in collected
                ):
                    collected.append(msg)

        return collected

    def _assert_send_allowed(self, contact: str, text: str, is_self_test: bool) -> None:
        if is_self_test:
            if contact != SELF_TEST_TARGET:
                raise SafetyLockError(f"自检仅允许发送到 {SELF_TEST_TARGET!r}，拒绝 {contact!r}")
            if not text.startswith(SELF_TEST_PREFIX):
                raise SafetyLockError(f"自检消息必须以 {SELF_TEST_PREFIX!r} 开头")
            if self._self_test_sent_count >= 1:
                raise SafetyLockError("单次运行最多允许向文件传输助手发送 1 条自检消息")
            return

        if self.cfg.mode == LOCKED_MODE:
            raise SafetyLockError(
                f"当前处于安全锁定模式 mode={self.cfg.mode!r}，禁止向真实联系人 {contact!r} 发送消息"
            )
        if not self.cfg.is_contact_allowed(contact):
            raise SafetyLockError(f"联系人 {contact!r} 不在启用白名单中，拒绝发送")

    def _pre_send_verify_visual(
        self, expected_contact: str, dedup_key: str
    ) -> tuple[int, WindowRect]:
        located = self._find_window()
        if not located:
            raise RuntimeError("未找到可见的微信窗口，中止发送")
        hwnd, rect = located
        self._focus_window(hwnd)
        win_img = self._capture_window(rect)

        is_clear, _ = check_and_clear_multiselect_ocr(
            win_img,
            self.layout,
            self.ocr,
            recapture_fn=lambda: self._capture_window(rect),
        )
        if not is_clear:
            raise MultiSelectBlockedError("底部输入区仍处于多选遮挡态，中止发送")

        actual_title = verify_title_ocr(win_img, self.layout, self.ocr)
        if actual_title != expected_contact:
            raise WindowTitleMismatchError(
                f"OCR 窗口标题核验失败：期望 {expected_contact!r}，实际 {actual_title!r}"
            )

        if self.db.is_duplicate(
            expected_contact, dedup_key, window_seconds=self.cfg.rate_limit.dedup_window_seconds
        ):
            raise DuplicateOrSelfError(f"命中发送去重窗口，阻止重复发送: {dedup_key!r}")

        return hwnd, rect

    def send_text(
        self,
        contact: str,
        text: str,
        *,
        is_self_test: bool = False,
    ) -> bool:
        """Send UTF-8 text via OCR verification + clipboard Ctrl+V + Enter."""
        self._assert_send_allowed(contact, text, is_self_test)
        _, rect = self._pre_send_verify_visual(contact, text)

        import pyautogui  # type: ignore

        sx, sy = rect.screen_point(self.layout.input_click_x, self.layout.input_click_y)
        pyautogui.click(sx, sy)
        time.sleep(0.08)
        write_clipboard_text(text)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(self.cfg.wechat.send_delay_seconds)
        pyautogui.press("enter")

        self.db.record_dedup(contact, text)
        if is_self_test:
            self._self_test_sent_count += 1
        return True

    def send_image(self, contact: str, image_path: Path) -> bool:
        """Send image via OCR verification + CF_DIB clipboard Ctrl+V + Enter."""
        if self.cfg.mode == LOCKED_MODE:
            raise SafetyLockError(
                f"当前处于安全锁定模式 mode={self.cfg.mode!r}，禁止向真实联系人 {contact!r} 发送图片"
            )
        if not self.cfg.is_contact_allowed(contact):
            raise SafetyLockError(f"联系人 {contact!r} 不在启用白名单中，拒绝发送图片")

        dedup_key = f"[meme:{image_path.name}]"
        _, rect = self._pre_send_verify_visual(contact, dedup_key)

        import pyautogui  # type: ignore

        sx, sy = rect.screen_point(self.layout.input_click_x, self.layout.input_click_y)
        pyautogui.click(sx, sy)
        time.sleep(0.08)
        write_clipboard_image(image_path)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(self.cfg.wechat.send_delay_seconds)
        pyautogui.press("enter")

        self.db.record_dedup(contact, dedup_key)
        return True
