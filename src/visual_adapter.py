"""Pure visual WeChat 4.2 adapter using Win32 rects, mss, pixel heuristics, RapidOCR, and clipboard paste."""

from __future__ import annotations

import ctypes
import io
import logging
import os
import re
import struct
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.config import (
    AppConfig,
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
    UserBusyDeferredError,
    WindowOccludedError,
    WindowTitleMismatchError,
)

logger = logging.getLogger(__name__)

_TIMESTAMP_LINE_RE = re.compile(
    r"^(?:"
    r"(?:\d{4}[年/-]\d{1,2}[月/-]\d{1,2}日?|\d{1,2}月\d{1,2}日)(?:\s*(?:上午|下午|晚上|凌晨)?\s*\d{1,2}[:：]\d{2})?"
    r"|(?:昨天|今天|前天)\s*(?:上午|下午|晚上|凌晨)?\s*\d{1,2}[:：]\d{2}"
    r"|(?:星期|周)[一二三四五六日天](?:\s*(?:上午|下午|晚上|凌晨)?\s*\d{1,2}[:：]\d{2})?"
    r"|(?:上午|下午|晚上|凌晨)?\s*\d{1,2}[:：]\d{2}"
    r")$"
)
_SYSTEM_BAR_KEYWORDS: tuple[str, ...] = (
    "撤回了一条消息",
    "拍了拍",
    "以上是打招呼的内容",
    "你已添加了",
    "现在可以开始聊天了",
    "以下为新消息",
    "开启了朋友验证",
    "消息已发出，但被对方拒收了",
)
_SPECIAL_TAG_TYPES: tuple[tuple[str, str], ...] = (
    ("[文件]", "文件"),
    ("[位置]", "位置"),
    ("[视频号]", "视频号"),
    ("语音通话", "语音通话"),
    ("视频通话", "视频通话"),
    ("[语音]", "语音"),
)
_WECHAT_TITLES = ("微信", "Weixin", "WeChat")

DWMWA_CLOAKED = 14
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080
LWA_ALPHA = 0x00000002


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


@dataclass(frozen=True)
class WindowLayerInfo:
    hwnd: int
    title: str
    class_name: str
    rect: WindowRect
    visible: bool
    iconic: bool
    cloaked: int
    ex_style: int
    alpha: int | None


@dataclass(frozen=True)
class SegmentedSendResult:
    sent_count: int
    interrupted: bool
    remaining_replies: tuple[str, ...]
    new_incoming: IncomingMessage | None = None


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def get_user_idle_seconds() -> float:
    """Return seconds elapsed since the last keyboard/mouse input via Win32 GetLastInputInfo."""
    try:
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        ok = ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii))
        if not ok:
            return float("inf")
        tick32 = int(ctypes.windll.kernel32.GetTickCount()) & 0xFFFFFFFF
        elapsed_ms = (tick32 - int(lii.dwTime)) & 0xFFFFFFFF
        return float(elapsed_ms) / 1000.0
    except Exception as exc:
        logger.debug("GetLastInputInfo unavailable: %s", exc)
        return float("inf")


def _get_dwm_cloaked(hwnd: int) -> int:
    try:
        cloaked = ctypes.c_int(0)
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            ctypes.c_void_p(hwnd),
            ctypes.c_uint(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        if hr == 0:
            return int(cloaked.value)
    except Exception:
        pass
    return 0


def _get_layered_alpha(hwnd: int, ex_style: int) -> int | None:
    if not (ex_style & WS_EX_LAYERED):
        return None
    try:
        alpha = ctypes.c_ubyte(255)
        flags = ctypes.c_uint(0)
        ok = ctypes.windll.user32.GetLayeredWindowAttributes(
            ctypes.c_void_p(hwnd),
            None,
            ctypes.byref(alpha),
            ctypes.byref(flags),
        )
        if ok and (flags.value & LWA_ALPHA):
            return int(alpha.value)
    except Exception:
        pass
    return None


def is_substantive_occluding_window(layer: WindowLayerInfo) -> bool:
    """Filter out hidden, cloaked (Win11 UWP ghost), 1px, or transparent overlay windows."""
    if not layer.visible or layer.iconic:
        return False
    if layer.cloaked != 0:
        return False
    if layer.rect.width <= 1 or layer.rect.height <= 1:
        return False
    if bool(layer.ex_style & WS_EX_TRANSPARENT):
        return False
    if layer.alpha is not None and layer.alpha < 30:
        return False
    return True


def evaluate_window_occlusion(
    target_hwnd: int,
    target_rect: WindowRect,
    upper_layers: list[WindowLayerInfo],
    threshold: float = 0.70,
) -> tuple[bool, str]:
    """Check whether target_rect is valid size and not covered >= threshold by substantive upper windows."""
    if target_rect.width < 300 or target_rect.height < 300:
        return False, "窗口尺寸异常"

    clipped: list[tuple[int, int, int, int]] = []
    for layer in upper_layers:
        if layer.hwnd == target_hwnd:
            continue
        if not is_substantive_occluding_window(layer):
            continue
        ix1 = max(target_rect.left, layer.rect.left)
        iy1 = max(target_rect.top, layer.rect.top)
        ix2 = min(target_rect.right, layer.rect.right)
        iy2 = min(target_rect.bottom, layer.rect.bottom)
        if ix2 > ix1 and iy2 > iy1:
            clipped.append((ix1, iy1, ix2, iy2))

    if not clipped:
        return True, ""

    xs = sorted({x for r in clipped for x in (r[0], r[2])})
    ys = sorted({y for r in clipped for y in (r[1], r[3])})
    covered_area = 0
    for xi in range(len(xs) - 1):
        dx = xs[xi + 1] - xs[xi]
        if dx <= 0:
            continue
        mx = (xs[xi] + xs[xi + 1]) * 0.5
        for yj in range(len(ys) - 1):
            dy = ys[yj + 1] - ys[yj]
            if dy <= 0:
                continue
            my = (ys[yj] + ys[yj + 1]) * 0.5
            if any(rx1 <= mx <= rx2 and ry1 <= my <= ry2 for rx1, ry1, rx2, ry2 in clipped):
                covered_area += dx * dy

    target_area = max(1, target_rect.width * target_rect.height)
    covered = covered_area / float(target_area)
    if covered >= threshold:
        return False, f"窗口被遮挡({covered:.0%})"
    return True, ""


def check_window_usable_and_unoccluded(hwnd: int, rect: WindowRect) -> tuple[bool, str]:
    """Verify Win32 window is valid, visible, unminimized, uncloaked, and not substantially occluded."""
    try:
        import win32gui  # type: ignore
    except Exception:
        return True, ""

    try:
        if not win32gui.IsWindow(hwnd):
            return False, "窗口句柄无效"
        if not win32gui.IsWindowVisible(hwnd):
            return False, "窗口不可见"
        if win32gui.IsIconic(hwnd):
            return False, "窗口已最小化"
        if _get_dwm_cloaked(hwnd) != 0:
            return False, "窗口被系统隐藏(Cloaked)"
    except Exception as exc:
        return False, f"窗口状态检查失败: {exc}"

    if rect.width < 300 or rect.height < 300:
        return False, "窗口尺寸异常"

    upper_layers: list[WindowLayerInfo] = []
    reached_target = [False]

    def _cb(enum_hwnd: int, _lparam: Any) -> bool:
        if reached_target[0]:
            return True
        if int(enum_hwnd) == int(hwnd):
            reached_target[0] = True
            return True
        try:
            visible = bool(win32gui.IsWindowVisible(enum_hwnd))
            iconic = bool(win32gui.IsIconic(enum_hwnd))
            if not visible or iconic:
                return True
            l, t, r, b = win32gui.GetWindowRect(enum_hwnd)
            layer_rect = WindowRect(left=int(l), top=int(t), right=int(r), bottom=int(b))
            ex_style = int(win32gui.GetWindowLong(enum_hwnd, GWL_EXSTYLE))
            cloaked = _get_dwm_cloaked(int(enum_hwnd))
            alpha = _get_layered_alpha(int(enum_hwnd), ex_style)
            title = str(win32gui.GetWindowText(enum_hwnd) or "")
            cls_name = str(win32gui.GetClassName(enum_hwnd) or "")
            upper_layers.append(
                WindowLayerInfo(
                    hwnd=int(enum_hwnd),
                    title=title,
                    class_name=cls_name,
                    rect=layer_rect,
                    visible=visible,
                    iconic=iconic,
                    cloaked=cloaked,
                    ex_style=ex_style,
                    alpha=alpha,
                )
            )
        except Exception:
            pass
        return True

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception as exc:
        logger.debug("EnumWindows occlusion probe failed: %s", exc)
        return True, ""

    return evaluate_window_occlusion(hwnd, rect, upper_layers)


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

    def __init__(self, engine: Any = None, short_engine: Any = None) -> None:
        self._engine = engine
        self._short_engine = short_engine
        self._custom_engine = engine is not None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
        return self._engine

    def _get_short_engine(self) -> Any:
        if self._custom_engine:
            return self._engine
        if self._short_engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._short_engine = RapidOCR(text_score=0.25, box_thresh=0.2, thresh=0.2)
        return self._short_engine

    @staticmethod
    def _parse_ocr_result(result: Any) -> list[OCRLine]:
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

    def recognize(self, image: Image.Image | np.ndarray) -> list[OCRLine]:
        arr = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else image
        if arr.size == 0 or arr.shape[0] < 4 or arr.shape[1] < 4:
            return []
        engine = self._get_engine()
        result, _ = engine(arr)
        return self._parse_ocr_result(result)

    def recognize_short_label(self, image: Image.Image | np.ndarray) -> list[OCRLine]:
        """Fallback OCR for 1-2 character titles/contact names missed at 1x default thresholds."""
        lines = self.recognize(image)
        if lines or type(self).recognize is not LocalOCR.recognize:
            return lines

        pil_img = (
            image.convert("RGB")
            if isinstance(image, Image.Image)
            else Image.fromarray(image).convert("RGB")
        )
        arr = np.array(pil_img, dtype=np.int16)
        if arr.size == 0 or arr.shape[0] < 4 or arr.shape[1] < 4:
            return []
        bg = np.median(arr.reshape(-1, 3), axis=0).astype(np.int16)
        fg = np.max(np.abs(arr - bg), axis=2) > 22
        # Suppress full-span horizontal/vertical divider or border lines so tight crop stays on the character
        h_rows, w_cols = fg.shape
        if w_cols > 20:
            fg[fg.sum(axis=1) > int(w_cols * 0.60), :] = False
        if h_rows > 20:
            fg[:, fg.sum(axis=0) > int(h_rows * 0.80)] = False
        ys, xs = np.where(fg)
        if xs.size == 0:
            return []

        x1 = max(0, int(xs.min()) - 6)
        y1 = max(0, int(ys.min()) - 4)
        x2 = min(arr.shape[1], int(xs.max()) + 7)
        y2 = min(arr.shape[0], int(ys.max()) + 5)
        tight = pil_img.crop((x1, y1, x2, y2))
        if tight.width < 2 or tight.height < 2:
            return []
        upscaled = tight.resize((tight.width * 2, tight.height * 2), Image.Resampling.BICUBIC)
        bg_rgb = tuple(int(v) for v in bg)
        padded = ImageOps.expand(upscaled, border=20, fill=bg_rgb)
        engine = self._get_short_engine()
        result, _ = engine(np.array(padded))
        return self._parse_ocr_result(result)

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
    if (
        not lines
        and type(ocr).recognize is LocalOCR.recognize
        and hasattr(ocr, "recognize_short_label")
    ):
        lines = ocr.recognize_short_label(title_crop)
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


def find_last_my_right_avatar_bottom(
    chat_img: Image.Image,
    layout: VisualLayoutConfig,
) -> int:
    """Locate Y-bottom of the bottom-most right-side self avatar (pure images/stickers/cards)."""
    arr = np.array(chat_img.convert("RGB"), dtype=np.int16)
    h, w, _ = arr.shape
    if h == 0 or w == 0:
        return 0

    sample = arr[::4, ::4].reshape(-1, 3)
    if sample.size == 0:
        sample = arr.reshape(-1, 3)
    bg = np.median(sample, axis=0).astype(np.int16)

    x1 = max(0, min(w - 1, int(w * layout.right_avatar_x1_ratio)))
    x2 = max(x1 + 1, min(w, int(w * layout.right_avatar_x2_ratio)))
    right_col = arr[:, x1:x2]

    diff = np.max(np.abs(right_col - bg.reshape(1, 1, 3)), axis=2)
    row_counts = np.count_nonzero(diff > layout.bg_color_tolerance, axis=1)
    fg_rows = np.where(row_counts >= layout.right_avatar_min_width)[0]
    if fg_rows.size == 0:
        return 0

    spans: list[tuple[int, int]] = []
    span_start = int(fg_rows[0])
    prev_y = span_start
    for y in fg_rows[1:]:
        yi = int(y)
        if yi - prev_y <= 4:
            prev_y = yi
        else:
            if (prev_y - span_start + 1) >= layout.right_avatar_min_size:
                spans.append((span_start, prev_y))
            span_start = yi
            prev_y = yi
    if (prev_y - span_start + 1) >= layout.right_avatar_min_size:
        spans.append((span_start, prev_y))

    if not spans:
        return 0
    return min(h, spans[-1][1] + 2)


def find_last_my_message_bottom(
    chat_img: Image.Image,
    layout: VisualLayoutConfig,
) -> int:
    """Return bottom Y anchor combining right-side green bubble and right-side self avatar."""
    return max(
        find_last_my_green_bubble_bottom(chat_img, layout),
        find_last_my_right_avatar_bottom(chat_img, layout),
    )


def _is_system_bar_line(
    text: str, cx: float, width: int, layout: VisualLayoutConfig
) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if _TIMESTAMP_LINE_RE.match(cleaned):
        return True
    if any(kw in cleaned for kw in _SYSTEM_BAR_KEYWORDS):
        centered = (
            width * layout.system_bar_x_center_min_ratio
            <= cx
            <= width * layout.system_bar_x_center_max_ratio
        )
        unambiguous = any(
            cleaned.startswith(prefix) or cleaned == prefix
            for prefix in (
                "以上是打招呼的内容",
                "你已添加了",
                "现在可以开始聊天了",
                "以下为新消息",
                "开启了朋友验证",
                "消息已发出，但被对方拒收了",
            )
        ) or cleaned.endswith("撤回了一条消息")
        if centered or unambiguous:
            return True
    return False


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
    """Extract only friend messages strictly below the bottom-most self bubble or right avatar."""
    w, h = chat_img.size
    cutoff_y = find_last_my_message_bottom(chat_img, layout)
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
        # Ignore centered time dividers, system gray bars, and far-left/far-right avatar noise
        if _is_system_bar_line(line.text, cx, w, layout):
            continue
        if cx < w * 0.09 or cx > w * 0.85:
            continue
        text_lines.append(line.text)

    merged_text = "\n".join(text_lines).strip()
    for tag, detected_type in _SPECIAL_TAG_TYPES:
        if tag in merged_text:
            return merged_text, detected_type, new_region

    has_img = has_non_text_image_block(new_region, ocr_lines, layout, bg_rgb=bg_med)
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


def _load_debug_font(size: int = 13) -> Any:
    """Load a CJK-capable Windows font for debug annotations with safe fallback."""
    from PIL import ImageFont

    for font_path in (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ):
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_debug_regions(
    window_img: Image.Image,
    layout: VisualLayoutConfig,
    title_text: str = "",
) -> Image.Image:
    """Annotate relative detection regions (red/green/blue boxes) onto debug_regions image."""
    annotated = window_img.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    font = _load_debug_font(13)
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
        draw.text((x1 + 6, y1 + 4), label, fill=color, font=font)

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


def read_clipboard_text() -> str | None:
    """Read current CF_UNICODETEXT from Windows clipboard with retry; returns None if non-text or unavailable."""
    try:
        import win32clipboard  # type: ignore
    except Exception:
        return None

    for attempt in range(5):
        try:
            win32clipboard.OpenClipboard()
            try:
                if not win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_UNICODETEXT):
                    return None
                data = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
                return str(data) if data is not None else None
            finally:
                win32clipboard.CloseClipboard()
        except Exception as exc:
            if attempt == 4:
                logger.debug("read_clipboard_text failed after retries: %s", exc)
                return None
            time.sleep(0.05)
    return None


def restore_clipboard_text(backup: str | None) -> None:
    """Restore backed-up CF_UNICODETEXT clipboard content if present."""
    if backup is not None:
        write_clipboard_text(backup)


def write_clipboard_text(text: str) -> None:
    """Write Unicode text + zh-CN CF_LOCALE into Windows clipboard with retry."""
    import win32clipboard  # type: ignore

    locale_bytes = struct.pack("<I", 0x0804)
    for attempt in range(10):
        try:
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, text)
                try:
                    win32clipboard.SetClipboardData(win32clipboard.CF_LOCALE, locale_bytes)
                except Exception:
                    pass
                return
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            if attempt == 9:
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


def _send_return_key() -> None:
    """Press Enter cleanly; uses Win32 SendInput hardware scancode when unmocked on Windows."""
    import pyautogui  # type: ignore

    press_mod = getattr(pyautogui.press, "__module__", "")
    if os.name != "nt" or not press_mod.startswith("pyautogui"):
        pyautogui.press("enter")
        return

    try:
        vk_return = 0x0D
        scan = ctypes.windll.user32.MapVirtualKeyW(vk_return, 0) or 0x1C

        class _MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class _KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class _HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", ctypes.c_ulong),
                ("wParamL", ctypes.c_ushort),
                ("wParamH", ctypes.c_ushort),
            ]

        class _INPUT_UNION(ctypes.Union):
            _fields_ = [
                ("mi", _MOUSEINPUT),
                ("ki", _KEYBDINPUT),
                ("hi", _HARDWAREINPUT),
            ]

        class _INPUT(ctypes.Structure):
            _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]

        inp_down = _INPUT(
            type=1,
            union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk_return, wScan=scan, dwFlags=0, time=0, dwExtraInfo=0)),
        )
        inp_up = _INPUT(
            type=1,
            union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk_return, wScan=scan, dwFlags=2, time=0, dwExtraInfo=0)),
        )
        arr = (_INPUT * 2)(inp_down, inp_up)
        sent = ctypes.windll.user32.SendInput(2, arr, ctypes.sizeof(_INPUT))
        if sent == 2:
            return
    except Exception:
        pass
    pyautogui.press("enter")


def find_send_button_point(
    win_img: Image.Image,
    rect: WindowRect,
    layout: VisualLayoutConfig,
    ocr: LocalOCR,
) -> tuple[int, int] | None:
    """Locate WeChat '发送'/'Send' button center inside bottom-right of input_area."""
    w, h = win_img.size
    ix1, iy1, ix2, iy2 = rel_to_crop_box(w, h, layout.input_area)
    bw = max(1, ix2 - ix1)
    bh = max(1, iy2 - iy1)
    sub_x1 = ix1 + int(bw * 0.65)
    sub_y1 = iy1 + int(bh * 0.45)
    if ix2 - sub_x1 < 20 or iy2 - sub_y1 < 14:
        return None
    sub = win_img.crop((sub_x1, sub_y1, ix2, iy2))
    arr = np.array(sub.convert("L"))
    if int(np.ptp(arr)) < 15:
        return None

    def _match(lines: list[OCRLine], scale: float = 1.0) -> tuple[int, int] | None:
        for ln in lines:
            cleaned = re.sub(r"\s+", "", ln.text).lower()
            if "发送" in cleaned or cleaned == "send":
                cx = sub_x1 + ((ln.bbox[0] + ln.bbox[2]) * 0.5) / scale
                cy = sub_y1 + ((ln.bbox[1] + ln.bbox[3]) * 0.5) / scale
                return rect.screen_point(cx / max(1, w), cy / max(1, h))
        return None

    hit = _match(ocr.recognize(sub), scale=1.0)
    if hit is not None:
        return hit

    boosted = ImageOps.autocontrast(sub.convert("RGB")).resize(
        (sub.width * 2, sub.height * 2), Image.Resampling.BICUBIC
    )
    return _match(ocr.recognize(boosted), scale=2.0)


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
        idle_seconds_fn: Callable[[], float] | None = None,
        window_occlusion_checker: Callable[[int, WindowRect], tuple[bool, str]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.layout = cfg.visual_layout
        self.ocr = ocr or LocalOCR()
        self.vision = vision or VisionService(cfg.llm)
        self._find_window = window_finder or find_wechat_window
        self._capture_window = window_capturer or capture_window_image
        self._click_fn = click_fn
        using_test_doubles = window_finder is not None or window_capturer is not None
        if idle_seconds_fn is not None:
            self._get_idle_seconds = idle_seconds_fn
        elif using_test_doubles:
            self._get_idle_seconds = lambda: float("inf")
        else:
            self._get_idle_seconds = get_user_idle_seconds

        if window_occlusion_checker is not None:
            self._check_window_usable = window_occlusion_checker
        elif using_test_doubles:
            self._check_window_usable = lambda _hwnd, _rect: (True, "")
        else:
            self._check_window_usable = check_window_usable_and_unoccluded

        self._ui_lock = threading.RLock()
        self._last_chat_crop: Image.Image | None = None
        self._self_test_sent_count = 0
        self.last_defer_reason: str = ""
        self.last_window_status: tuple[bool, str] = (True, "")
        self.last_hwnd: int = 0
        self.last_rect: WindowRect | None = None
        self.last_scan_time: float = 0.0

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
        *,
        allow_esc: bool = True,
    ) -> IncomingMessage | None:
        w, h = win_img.size
        chat_crop = win_img.crop(rel_to_crop_box(w, h, self.layout.chat_history))
        self._last_chat_crop = chat_crop

        title = verify_title_ocr(win_img, self.layout, self.ocr)
        if not title or title not in whitelist or title in self.cfg.wechat.never_reply_names:
            logger.debug("Visual title %r not in enabled whitelist; skipping.", title)
            return None

        if allow_esc:
            is_clear, _ = check_and_clear_multiselect_ocr(
                win_img,
                self.layout,
                self.ocr,
                recapture_fn=lambda: self._capture_window(rect),
            )
        else:
            input_crop = win_img.crop(rel_to_crop_box(w, h, self.layout.input_area))
            input_txt = self.ocr.recognize_text(input_crop, sep=" ")
            is_clear = not any(kw in input_txt for kw in self.layout.multiselect_keywords)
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

    def _recognize_slot_lines(self, slot_crop: Image.Image) -> list[OCRLine]:
        lines = self.ocr.recognize(slot_crop)
        if type(self.ocr).recognize is not LocalOCR.recognize or not hasattr(
            self.ocr, "recognize_short_label"
        ):
            return lines
        sw, sh = slot_crop.size
        has_name_line = any(
            ((ln.bbox[0] + ln.bbox[2]) * 0.5 < sw * 0.78)
            and ((ln.bbox[1] + ln.bbox[3]) * 0.5 < sh * 0.55)
            for ln in lines
        )
        if has_name_line:
            return lines
        name_band = slot_crop.crop(
            (int(sw * 0.22), int(sh * 0.06), int(sw * 0.78), int(sh * 0.56))
        )
        name_lines = self.ocr.recognize_short_label(name_band)
        return [*name_lines, *lines] if name_lines else lines

    def _find_visible_session_slot(
        self,
        win_img: Image.Image,
        target_name: str,
        *,
        respect_never_reply: bool = True,
    ) -> tuple[float, float] | None:
        w, h = win_img.size
        sx1, sy1, sx2, sy2 = rel_to_crop_box(w, h, self.layout.session_list)
        slot_h = max(12, int(round(h * self.layout.slot_height_ratio)))
        never_names: tuple[str, ...] = (
            self.cfg.wechat.never_reply_names if respect_never_reply else ()
        )
        # Scan pinned slots first, then any remaining visible rows in session_list (in case WeChat reordered sessions)
        min_slot_h = max(12, int(round(slot_h * 0.6)))
        top = sy1
        while top < sy2:
            bottom = min(sy2, top + slot_h)
            if bottom - top < min_slot_h:
                break
            slot_crop = win_img.crop((sx1, top, sx2, bottom))
            slot_lines = self._recognize_slot_lines(slot_crop)
            if slot_matches_whitelist(slot_lines, {target_name}, never_names):
                click_x = (sx1 + sx2) / 2.0 / max(1, w)
                click_y = (top + bottom) / 2.0 / max(1, h)
                return click_x, click_y
            top += slot_h
        return None

    def _select_slot_by_name(
        self,
        target_name: str,
        rect: WindowRect,
        *,
        respect_never_reply: bool,
        settle_seconds: float,
    ) -> tuple[bool, Image.Image | None]:
        for _attempt in range(2):
            win_img = self._capture_window(rect)
            if verify_title_ocr(win_img, self.layout, self.ocr) == target_name:
                return True, win_img
            hit_rel = self._find_visible_session_slot(
                win_img, target_name, respect_never_reply=respect_never_reply
            )
            if hit_rel is None:
                return False, None
            px, py = rect.screen_point(hit_rel[0], hit_rel[1])
            self._click_point(px, py)
            time.sleep(settle_seconds)
            if self._click_fn is not None:
                return True, self._capture_window(rect)
            verify_img = self._capture_window(rect)
            if verify_title_ocr(verify_img, self.layout, self.ocr) == target_name:
                return True, verify_img
        return False, None

    def select_visible_session(self, contact: str, hwnd: int, rect: WindowRect) -> bool:
        """Select visible session slot matching contact if not already active (retries once on reorder)."""
        with self._ui_lock:
            ok, _ = self._select_slot_by_name(
                contact, rect, respect_never_reply=True, settle_seconds=0.25
            )
            return ok

    def _effective_idle_guard_seconds(self) -> float:
        if not getattr(self.cfg.wechat, "idle_guard_enabled", True):
            return 0.0
        return max(0.0, float(self.cfg.wechat.idle_guard_seconds))

    def park_to_safe_session(
        self, hwnd: int, rect: WindowRect, *, bypass_idle_guard: bool = False
    ) -> bool:
        """Switch chat back to safe park_session (default 文件传输助手) and refresh _last_chat_crop."""
        with self._ui_lock:
            park_target = self.cfg.wechat.park_session.strip()
            if not park_target:
                return False
            idle_limit = self._effective_idle_guard_seconds()
            if (
                not bypass_idle_guard
                and idle_limit > 0.0
                and self._get_idle_seconds() < idle_limit
            ):
                return False

            ok, parked_img = self._select_slot_by_name(
                park_target, rect, respect_never_reply=False, settle_seconds=0.2
            )
            if not ok or parked_img is None:
                return False
            pw, ph = parked_img.size
            self._last_chat_crop = parked_img.crop(
                rel_to_crop_box(pw, ph, self.layout.chat_history)
            )
            return True

    def poll_unread_messages(self, whitelist: set[str]) -> list[IncomingMessage]:
        """Zero-cost pixel scan -> occlusion/idle guard -> slot whitelist OCR -> title check -> cutoff."""
        with self._ui_lock:
            located = self._find_window()
            if not located:
                self.last_window_status = (False, "未找到可见的微信窗口")
                return []
            hwnd, rect = located
            self.last_hwnd = hwnd
            self.last_rect = rect

            win_ok, win_reason = self._check_window_usable(hwnd, rect)
            self.last_window_status = (win_ok, win_reason)
            if not win_ok:
                logger.warning("WeChat window unusable (%s); skipping poll.", win_reason)
                return []

            win_img = self._capture_window(rect)
            self.last_scan_time = time.time()
            w, h = win_img.size

            collected: list[IncomingMessage] = []
            curr_chat_crop = win_img.crop(rel_to_crop_box(w, h, self.layout.chat_history))
            chat_changed = (
                compute_chat_diff(self._last_chat_crop, curr_chat_crop)
                >= self.layout.chat_diff_threshold
            )
            red_dots = detect_unread_red_dots(win_img, self.layout)

            if not chat_changed and not red_dots:
                self._last_chat_crop = curr_chat_crop
                return []

            idle_secs = self._get_idle_seconds()
            idle_limit = self._effective_idle_guard_seconds()
            user_active = idle_limit > 0.0 and idle_secs < idle_limit

            if chat_changed:
                msg = self._read_verified_chat(
                    hwnd, rect, win_img, whitelist, allow_esc=not user_active
                )
                if msg is not None:
                    collected.append(msg)

            whitelist_hits: list[tuple[RedDotHit, str | None]] = []
            for hit in red_dots:
                matched_name: str | None = None
                if hit.slot_box[2] > hit.slot_box[0] and hit.slot_box[3] > hit.slot_box[1]:
                    slot_crop = win_img.crop(hit.slot_box)
                    slot_lines = self._recognize_slot_lines(slot_crop)
                    if not slot_matches_whitelist(
                        slot_lines, whitelist, self.cfg.wechat.never_reply_names
                    ):
                        logger.debug(
                            "Skipping red dot at slot %d (not in whitelist: %s)",
                            hit.slot_index,
                            [l.text for l in slot_lines],
                        )
                        continue
                    for candidate in whitelist:
                        if slot_matches_whitelist(
                            slot_lines, {candidate}, self.cfg.wechat.never_reply_names
                        ):
                            matched_name = candidate
                            break
                whitelist_hits.append((hit, matched_name))

            if whitelist_hits and user_active:
                self.last_defer_reason = "user_active_idle_guard"
                logger.info(
                    "User active (idle %.1fs < %.1fs); deferring red-dot click(s).",
                    idle_secs,
                    idle_limit,
                )
                return collected

            if whitelist_hits:
                self.last_defer_reason = ""
                if self._click_fn is None:
                    self._focus_window(hwnd)
                for hit, matched_name in whitelist_hits:
                    sx, sy = rect.screen_point(hit.click_rel_x, hit.click_rel_y)
                    self._click_point(sx, sy)
                    time.sleep(0.25)
                    next_img = self._capture_window(rect)
                    msg = self._read_verified_chat(hwnd, rect, next_img, whitelist)
                    if msg is None and matched_name is not None and self._click_fn is None:
                        opened_title = verify_title_ocr(next_img, self.layout, self.ocr)
                        if opened_title != matched_name and self.select_visible_session(
                            matched_name, hwnd, rect
                        ):
                            retry_img = self._capture_window(rect)
                            msg = self._read_verified_chat(hwnd, rect, retry_img, whitelist)
                    if msg is not None and not any(
                        m.contact == msg.contact and m.content == msg.content
                        for m in collected
                    ):
                        collected.append(msg)
                self.park_to_safe_session(hwnd, rect)

            return collected

    def _assert_send_allowed(
        self,
        contact: str,
        text: str,
        is_self_test: bool,
        copilot_approved: bool = False,
    ) -> None:
        if is_self_test:
            if contact != SELF_TEST_TARGET:
                raise SafetyLockError(f"自检仅允许发送到 {SELF_TEST_TARGET!r}，拒绝 {contact!r}")
            if not text.startswith(SELF_TEST_PREFIX):
                raise SafetyLockError(f"自检消息必须以 {SELF_TEST_PREFIX!r} 开头")
            if self._self_test_sent_count >= 1:
                raise SafetyLockError("单次运行最多允许向文件传输助手发送 1 条自检消息")
            return

        if copilot_approved:
            if not self.cfg.is_contact_allowed(contact):
                raise SafetyLockError(f"联系人 {contact!r} 不在启用白名单中，拒绝发送")
            return

        if not self.cfg.can_auto_send(contact) or self.db.is_emergency_stopped():
            raise SafetyLockError(
                f"当前处于安全锁定模式 mode={self.cfg.mode!r}，禁止向真实联系人 {contact!r} 发送消息"
            )

    def _pre_send_verify_with_image(
        self,
        expected_contact: str,
        dedup_key: str,
        *,
        is_self_test: bool = False,
        hwnd: int | None = None,
        rect: WindowRect | None = None,
    ) -> tuple[int, WindowRect, Image.Image]:
        if hwnd is None or rect is None:
            located = self._find_window()
            if not located:
                raise RuntimeError("未找到可见的微信窗口，中止发送")
            hwnd, rect = located

        win_ok, win_reason = self._check_window_usable(hwnd, rect)
        self.last_window_status = (win_ok, win_reason)
        if not win_ok:
            raise WindowOccludedError(win_reason)

        self._focus_window(hwnd)
        if not is_self_test:
            self.select_visible_session(expected_contact, hwnd, rect)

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

        return hwnd, rect, win_img

    def _pre_send_verify_visual(
        self,
        expected_contact: str,
        dedup_key: str,
        *,
        is_self_test: bool = False,
        hwnd: int | None = None,
        rect: WindowRect | None = None,
    ) -> tuple[int, WindowRect]:
        hwnd, rect, _win_img = self._pre_send_verify_with_image(
            expected_contact,
            dedup_key,
            is_self_test=is_self_test,
            hwnd=hwnd,
            rect=rect,
        )
        return hwnd, rect

    def _check_idle_before_auto_send(self, action_label: str) -> None:
        idle_limit = self._effective_idle_guard_seconds()
        if idle_limit <= 0.0:
            self.last_defer_reason = ""
            return
        idle_secs = self._get_idle_seconds()
        if idle_secs < idle_limit:
            self.last_defer_reason = "user_active_idle_guard"
            raise UserBusyDeferredError(
                f"用户键鼠活跃 (idle={idle_secs:.1f}s < {idle_limit:.1f}s)，延后{action_label}"
            )
        self.last_defer_reason = ""

    def _paste_and_submit(
        self,
        contact: str,
        dedup_key: str,
        write_clipboard_fn: Callable[[], None],
        *,
        is_self_test: bool = False,
        copilot_approved: bool = False,
        _skip_park: bool = False,
    ) -> bool:
        hwnd, rect, win_img = self._pre_send_verify_with_image(
            contact, dedup_key, is_self_test=is_self_test
        )

        import pyautogui  # type: ignore

        send_btn = find_send_button_point(win_img, rect, self.layout, self.ocr)
        clipboard_backup = read_clipboard_text()
        try:
            sx, sy = rect.screen_point(self.layout.input_click_x, self.layout.input_click_y)
            self._click_point(sx, sy)
            time.sleep(0.08)
            write_clipboard_fn()
            time.sleep(0.05)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(self.cfg.wechat.send_delay_seconds)
            if send_btn is not None:
                self._click_point(send_btn[0], send_btn[1])
                time.sleep(0.15)
            else:
                _send_return_key()
        finally:
            if clipboard_backup is not None:
                time.sleep(self.cfg.wechat.clipboard_restore_delay_seconds)
                restore_clipboard_text(clipboard_backup)

        self.db.record_dedup(contact, dedup_key)
        if is_self_test:
            self._self_test_sent_count += 1
        elif not _skip_park and contact != self.cfg.wechat.park_session:
            self.park_to_safe_session(hwnd, rect, bypass_idle_guard=copilot_approved)
        return True

    def send_text(
        self,
        contact: str,
        text: str,
        *,
        is_self_test: bool = False,
        copilot_approved: bool = False,
        _skip_park: bool = False,
    ) -> bool:
        """Send UTF-8 text via idle/occlusion guards + OCR verification + clipboard Ctrl+V + Send button/Enter + restore."""
        with self._ui_lock:
            self._assert_send_allowed(
                contact, text, is_self_test, copilot_approved=copilot_approved
            )
            if not is_self_test and not copilot_approved:
                self._check_idle_before_auto_send("发送")

            return self._paste_and_submit(
                contact,
                text,
                lambda: write_clipboard_text(text),
                is_self_test=is_self_test,
                copilot_approved=copilot_approved,
                _skip_park=_skip_park,
            )

    def send_image(
        self,
        contact: str,
        image_path: Path,
        *,
        copilot_approved: bool = False,
        _skip_park: bool = False,
    ) -> bool:
        """Send image via idle/occlusion guards + OCR verification + CF_DIB clipboard Ctrl+V + Send button/Enter + restore."""
        with self._ui_lock:
            dedup_key = f"[meme:{image_path.name}]"
            self._assert_send_allowed(
                contact,
                dedup_key,
                is_self_test=False,
                copilot_approved=copilot_approved,
            )
            if not copilot_approved:
                self._check_idle_before_auto_send("发送图片")

            return self._paste_and_submit(
                contact,
                dedup_key,
                lambda: write_clipboard_image(image_path),
                is_self_test=False,
                copilot_approved=copilot_approved,
                _skip_park=_skip_park,
            )

    def _crop_chat_bottom(self, win_img: Image.Image) -> tuple[Image.Image, Image.Image]:
        w, h = win_img.size
        chat_crop = win_img.crop(rel_to_crop_box(w, h, self.layout.chat_history))
        cw, ch = chat_crop.size
        ratio = max(0.05, min(1.0, float(self.layout.segment_interrupt_bottom_ratio)))
        y_start = max(0, min(ch - 1, int(round(ch * (1.0 - ratio)))))
        bottom_crop = chat_crop.crop((0, y_start, cw, ch))
        return chat_crop, bottom_crop

    def send_segments(
        self,
        contact: str,
        replies: list[str],
        delays: list[float] | None = None,
        *,
        meme_path: Path | None = None,
        copilot_approved: bool = False,
        is_self_test: bool = False,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> SegmentedSendResult:
        """Send multi-sentence reply segments, aborting immediately if friend sends a new message mid-send."""
        with self._ui_lock:
            if not is_self_test and not copilot_approved:
                self._check_idle_before_auto_send("分段发送")

            located = self._find_window()
            if not located:
                raise RuntimeError("未找到可见的微信窗口，中止分段发送")
            hwnd, rect = located

            win_ok, win_reason = self._check_window_usable(hwnd, rect)
            self.last_window_status = (win_ok, win_reason)
            if not win_ok:
                raise WindowOccludedError(win_reason)

            _sleep = sleep_fn or time.sleep
            baseline_bottom: Image.Image | None = None
            sent_count = 0

            for idx, text in enumerate(replies):
                try:
                    if idx > 0:
                        delay = (
                            delays[idx]
                            if (delays and idx < len(delays))
                            else self.cfg.typing.inter_sentence_min
                        )
                        _sleep(delay)
                        curr_img = self._capture_window(rect)
                        curr_chat_crop, curr_bottom = self._crop_chat_bottom(curr_img)
                        if (
                            baseline_bottom is not None
                            and compute_chat_diff(baseline_bottom, curr_bottom)
                            >= self.layout.chat_diff_threshold
                        ):
                            new_text, new_type, _ = extract_incoming_below_my_bubble(
                                curr_chat_crop, self.layout, self.ocr, self.vision
                            )
                            new_msg = (
                                IncomingMessage(
                                    contact=contact,
                                    sender=contact,
                                    content=new_text,
                                    msg_type=new_type,
                                )
                                if new_text
                                else None
                            )
                            return SegmentedSendResult(
                                sent_count=sent_count,
                                interrupted=True,
                                remaining_replies=tuple(replies[sent_count:]),
                                new_incoming=new_msg,
                            )

                    self.send_text(
                        contact,
                        text,
                        is_self_test=is_self_test,
                        copilot_approved=copilot_approved,
                        _skip_park=True,
                    )
                    sent_count = idx + 1
                    _sleep(0.30)
                    after_img = self._capture_window(rect)
                    _, baseline_bottom = self._crop_chat_bottom(after_img)
                except Exception as exc:
                    if sent_count > 0:
                        logger.warning(
                            "Mid-stream segment %d failed after %d sent segment(s) for %r: %s",
                            idx,
                            sent_count,
                            contact,
                            exc,
                        )
                        return SegmentedSendResult(
                            sent_count=sent_count,
                            interrupted=True,
                            remaining_replies=tuple(replies[sent_count:]),
                            new_incoming=None,
                        )
                    raise

            if meme_path is not None:
                try:
                    self.send_image(
                        contact,
                        meme_path,
                        copilot_approved=copilot_approved,
                        _skip_park=True,
                    )
                except Exception as exc:
                    if sent_count > 0:
                        logger.warning(
                            "Trailing meme send failed after %d sent segment(s) for %r: %s",
                            sent_count,
                            contact,
                            exc,
                        )
                        return SegmentedSendResult(
                            sent_count=sent_count,
                            interrupted=True,
                            remaining_replies=tuple(replies[sent_count:]),
                            new_incoming=None,
                        )
                    raise

            if not is_self_test and contact != self.cfg.wechat.park_session:
                self.park_to_safe_session(hwnd, rect, bypass_idle_guard=copilot_approved)

            return SegmentedSendResult(
                sent_count=len(replies),
                interrupted=False,
                remaining_replies=(),
            )
