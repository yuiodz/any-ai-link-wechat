"""WeChat 4.x UIA adapter wrapping vendor/pywechat/src/pyweixin strictly by real signatures."""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.config import AppConfig, LOCKED_MODE, PROJECT_ROOT, SafetyLockError
from src.db import Database
from src.guardrail import is_self_message

logger = logging.getLogger(__name__)

SELF_TEST_TARGET = "文件传输助手"
SELF_TEST_PREFIX = "[Self-Test]"

VENDOR_SRC = PROJECT_ROOT / "vendor" / "pywechat" / "src"
if str(VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(VENDOR_SRC))


class MultiSelectBlockedError(RuntimeError):
    """Raised when WeChat multi-select toolbar occludes input and cannot be exited safely."""


class WindowTitleMismatchError(RuntimeError):
    """Raised when active chat window title does not exactly match the target contact."""


class DuplicateOrSelfError(RuntimeError):
    """Raised when outgoing reply fails deduplication or self-reply check."""


class UserBusyDeferredError(RuntimeError):
    """Raised on send_text/send_image when user keyboard/mouse idle < idle_guard_seconds."""


class WindowOccludedError(RuntimeError):
    """Raised on send_text/send_image when WeChat window is minimized, invisible, cloaked, or substantially occluded."""


@dataclass(frozen=True)
class IncomingMessage:
    contact: str
    sender: str
    content: str
    msg_type: str = "文本"
    is_self: bool = False
    media_path: Path | None = None
    msg_time: str = ""


@dataclass(frozen=True)
class PreSendCheckResult:
    ok: bool
    window_title: str = ""
    multi_select_cleared: bool = False
    error_reason: str = ""


class WeChatTransport(Protocol):
    """Protocol implemented by both real pyweixin adapter and offline simulator."""

    def poll_unread_messages(self, whitelist: set[str]) -> list[IncomingMessage]:
        ...

    def send_text(
        self,
        contact: str,
        text: str,
        *,
        is_self_test: bool = False,
        copilot_approved: bool = False,
    ) -> bool:
        ...

    def send_image(
        self,
        contact: str,
        image_path: Path,
        *,
        copilot_approved: bool = False,
    ) -> bool:
        ...


def verify_and_clear_multiselect(window: Any, press_escape: Any = None) -> tuple[bool, bool]:
    """
    Check if chat input area is occluded by multi-select toolbar.
    Returns (is_clear, attempted_exit).
    Verified against vendor/pywechat/src/pyweixin/WeChatAuto.py & Uielements.py:
    - Multi-select mode converts chat items into CheckBox controls and hides/occludes chat_input_field.
    """
    from pyweixin.Uielements import Edits, Lists, Buttons

    def _is_blocked() -> bool:
        try:
            chat_list = window.child_window(**Lists.FriendChatList)
            if chat_list.exists(timeout=0.1) and chat_list.children(control_type="CheckBox"):
                return True
        except Exception:
            pass
        try:
            edit_area = window.child_window(**Edits.CurrentChatEdit)
            if not edit_area.exists(timeout=0.15):
                return True
            if hasattr(edit_area, "is_visible") and not edit_area.is_visible():
                return True
        except Exception:
            return True
        return False

    if not _is_blocked():
        return True, False

    # Try safe exit: click CloseButton/CancelButton if present, else send ESC
    attempted = True
    try:
        for btn_spec in (Buttons.CloseButton, Buttons.CancelButton):
            btn = window.child_window(**btn_spec)
            if btn.exists(timeout=0.1):
                btn.click_input()
                time.sleep(0.15)
                break
        else:
            if press_escape is not None:
                press_escape()
            else:
                import pyautogui

                pyautogui.press("esc")
                time.sleep(0.15)
    except Exception as exc:
        logger.warning("Failed during multi-select safe exit attempt: %s", exc)

    return (not _is_blocked()), attempted


def read_exact_chat_title(window: Any) -> str:
    """
    Read active chat title without mutating pyweixin's global Texts.CurrentChatNameText dict.
    (Note: Navigator.find_friend_in_SessionList mutates Texts.CurrentChatNameText['title'] in place.)
    """
    from pyweixin.Uielements import Texts

    spec = {
        "auto_id": Texts.CurrentChatNameText["auto_id"],
        "control_type": Texts.CurrentChatNameText["control_type"],
    }
    try:
        title_ctrl = window.child_window(**spec)
        if title_ctrl.exists(timeout=0.2):
            return str(title_ctrl.window_text())
    except Exception:
        pass
    try:
        return str(window.window_text())
    except Exception:
        return ""


def run_pre_send_checks(
    window: Any,
    expected_contact: str,
    db: Database,
    outgoing_text: str,
    dedup_window_seconds: float,
    press_escape: Any = None,
) -> PreSendCheckResult:
    """Triple Hard Check before sending:
    1. Multi-select occlusion check + safe exit + re-check
    2. Exact window title equality check
    3. Persistent SQLite deduplication check
    """
    is_clear, attempted_exit = verify_and_clear_multiselect(window, press_escape=press_escape)
    if not is_clear:
        return PreSendCheckResult(
            ok=False,
            multi_select_cleared=False,
            error_reason="输入区处于多选模式遮挡且安全退出失败，中止发送",
        )

    actual_title = read_exact_chat_title(window)
    if actual_title != expected_contact:
        return PreSendCheckResult(
            ok=False,
            window_title=actual_title,
            multi_select_cleared=attempted_exit,
            error_reason=(
                f"窗口标题二次核验失败：期望 {expected_contact!r}，实际 {actual_title!r}"
            ),
        )

    if db.is_duplicate(expected_contact, outgoing_text, window_seconds=dedup_window_seconds):
        return PreSendCheckResult(
            ok=False,
            window_title=actual_title,
            multi_select_cleared=attempted_exit,
            error_reason=f"命中发送去重窗口，阻止重复发送: {outgoing_text!r}",
        )

    return PreSendCheckResult(
        ok=True,
        window_title=actual_title,
        multi_select_cleared=attempted_exit,
    )


class PyWeixinAdapter:
    """Real Windows UIA adapter built strictly on vendor/pywechat/src/pyweixin."""

    def __init__(self, cfg: AppConfig, db: Database) -> None:
        self.cfg = cfg
        self.db = db
        self._self_test_sent_count = 0
        self._seen_runtime_ids: dict[str, set[tuple[int, ...]]] = {}

    def _import_pyweixin(self):
        from pyweixin import Files, Messages, Navigator, Tools
        from pyweixin.Config import GlobalConfig
        from pyweixin.Uielements import Lists, Main_window, Regex_Patterns, Special_Labels
        from pyweixin.utils import get_new_message_num

        GlobalConfig.close_weixin = False
        GlobalConfig.search_pages = self.cfg.wechat.search_pages
        GlobalConfig.send_delay = self.cfg.wechat.send_delay_seconds
        return {
            "Files": Files,
            "Messages": Messages,
            "Navigator": Navigator,
            "Tools": Tools,
            "Lists": Lists,
            "Main_window": Main_window,
            "Regex_Patterns": Regex_Patterns,
            "Special_Labels": Special_Labels,
            "get_new_message_num": get_new_message_num,
        }

    def scan_visible_whitelist_unread(self, whitelist: set[str]) -> dict[str, int]:
        """Scan ONLY visible top/pinned session items without scrolling (maxPages=0)."""
        wx = self._import_pyweixin()
        Navigator = wx["Navigator"]
        Main_window = wx["Main_window"]
        Regex_Patterns = wx["Regex_Patterns"]
        Special_Labels = wx["Special_Labels"]
        get_new_message_num = wx["get_new_message_num"]

        main_window = Navigator.open_weixin(is_maximize=False)
        total_unread = get_new_message_num(main_window=main_window, close_weixin=False)
        if not total_unread:
            return {}

        session_list = main_window.child_window(**Main_window.SessionList)
        new_msg_pattern = Regex_Patterns.newMessage_pattern
        mute_label = Special_Labels.MuteNotifications
        not_care = Special_Labels.NotCare

        unread: dict[str, int] = {}
        # No PGDN scrolling! Only read visible top/pinned sessions.
        for item in session_list.children(control_type="ListItem"):
            aid = item.automation_id()
            if aid in not_care:
                continue
            name = aid.replace("session_item_", "")
            if name not in whitelist or name in self.cfg.wechat.never_reply_names:
                continue
            text = item.window_text()
            if mute_label in text:
                continue
            match = new_msg_pattern.search(text)
            if match:
                unread[name] = int(match.group(1))
        return unread

    def poll_unread_messages(self, whitelist: set[str]) -> list[IncomingMessage]:
        """Read unread messages for whitelisted contacts only, filtering group chats & self."""
        wx = self._import_pyweixin()
        Navigator = wx["Navigator"]
        Tools = wx["Tools"]
        Lists = wx["Lists"]
        Special_Labels = wx["Special_Labels"]

        unread_map = self.scan_visible_whitelist_unread(whitelist)
        if not unread_map:
            return []

        collected: list[IncomingMessage] = []
        for friend, count in unread_map.items():
            # search_pages=0 avoids scrolling the session list
            main_window = Navigator.open_dialog_window(
                friend=friend, is_maximize=False, search_pages=0
            )
            if Tools.is_group_chat(main_window):
                logger.info("Skipping %r: detected as group chat.", friend)
                continue
            if read_exact_chat_title(main_window) != friend:
                logger.warning("Opened chat title does not exactly match %r; skipping.", friend)
                continue

            chat_list = main_window.child_window(**Lists.FriendChatList)
            items = chat_list.children(control_type="ListItem")
            if not items:
                continue

            system_classes = {"mmui::ChatItemView", "mmui::ChatSystemInfoItemView"}
            relevant = [it for it in items if it.class_name() not in system_classes]
            tail = relevant[-max(1, count) :]
            seen = self._seen_runtime_ids.setdefault(friend, set())

            for bubble in tail:
                rid = tuple(bubble.element_info.runtime_id)
                if rid in seen:
                    continue
                seen.add(rid)
                if Tools.is_my_bubble(bubble):
                    continue
                text = bubble.window_text()
                cls = bubble.class_name()
                msg_type = _classify_bubble_type(cls, text, Special_Labels)
                collected.append(
                    IncomingMessage(
                        contact=friend,
                        sender=friend,
                        content=text,
                        msg_type=msg_type,
                        is_self=False,
                    )
                )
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

    def send_text(
        self,
        contact: str,
        text: str,
        *,
        is_self_test: bool = False,
        copilot_approved: bool = False,
    ) -> bool:
        """Send text after safety lock and Triple Hard Check (multiselect, exact title, dedup)."""
        self._assert_send_allowed(contact, text, is_self_test, copilot_approved=copilot_approved)

        wx = self._import_pyweixin()
        Navigator = wx["Navigator"]
        Messages = wx["Messages"]

        main_window = Navigator.open_dialog_window(
            friend=contact,
            is_maximize=False,
            search_pages=self.cfg.wechat.search_pages,
        )
        check = run_pre_send_checks(
            window=main_window,
            expected_contact=contact,
            db=self.db,
            outgoing_text=text,
            dedup_window_seconds=self.cfg.rate_limit.dedup_window_seconds,
        )
        if not check.ok:
            if "多选" in check.error_reason:
                raise MultiSelectBlockedError(check.error_reason)
            if "窗口标题" in check.error_reason:
                raise WindowTitleMismatchError(check.error_reason)
            raise DuplicateOrSelfError(check.error_reason)

        # Matches exact signature in vendor/pywechat/src/pyweixin/WeChatAuto.py:3396
        Messages.send_messages_to_friend(
            friend=contact,
            messages=[text],
            search_pages=self.cfg.wechat.search_pages,
            send_delay=self.cfg.wechat.send_delay_seconds,
            is_maximize=False,
            close_weixin=False,
        )
        self.db.record_dedup(contact, text)
        if is_self_test:
            self._self_test_sent_count += 1
        return True

    def send_image(
        self,
        contact: str,
        image_path: Path,
        *,
        copilot_approved: bool = False,
    ) -> bool:
        """Send meme image strictly respecting copilot safety lock and triple checks."""
        dedup_key = f"[meme:{image_path.name}]"
        self._assert_send_allowed(
            contact,
            dedup_key,
            is_self_test=False,
            copilot_approved=copilot_approved,
        )

        wx = self._import_pyweixin()
        Navigator = wx["Navigator"]
        Files = wx["Files"]

        main_window = Navigator.open_dialog_window(
            friend=contact,
            is_maximize=False,
            search_pages=self.cfg.wechat.search_pages,
        )
        check = run_pre_send_checks(
            window=main_window,
            expected_contact=contact,
            db=self.db,
            outgoing_text=dedup_key,
            dedup_window_seconds=self.cfg.rate_limit.dedup_window_seconds,
        )
        if not check.ok:
            raise RuntimeError(check.error_reason)

        # Matches exact signature in vendor/pywechat/src/pyweixin/WeChatAuto.py:2293
        # Note: Files.send_files_to_friend does NOT take search_pages or clear in WeChatAuto.py!
        Files.send_files_to_friend(
            friend=contact,
            files=[str(image_path)],
            with_messages=False,
            send_delay=self.cfg.wechat.send_delay_seconds,
            is_maximize=False,
            close_weixin=False,
        )
        self.db.record_dedup(contact, dedup_key)
        return True


def _classify_bubble_type(cls: str, text: str, labels: Any) -> str:
    if cls == "mmui::ChatTextItemView":
        return "文本"
    if cls == "mmui::ChatImageItemView":
        return "图片"
    if cls == "mmui::ChatVoiceItemView":
        return "语音"
    if cls == "mmui::ChatBubbleReferItemView":
        if text.startswith(labels.Emoji):
            return "动画表情"
        if text.startswith(labels.Image):
            return "图片"
        if text.startswith(labels.Video):
            return "视频"
    if cls == "mmui::ChatBubbleItemView":
        if text.endswith(labels.Transfer):
            return "微信转账"
        if text.endswith(labels.RedPacket):
            return "微信红包"
        if text.startswith(labels.File):
            return "文件"
        if text.startswith(labels.Link):
            return "链接"
    return "文本"


@dataclass
class SimulatedSentRecord:
    contact: str
    kind: str  # "text" | "image" | "copilot_draft"
    payload: str


class SimulatedWeChatAdapter:
    """In-memory adapter for offline simulation and unit tests; never touches desktop UI."""

    def __init__(self, cfg: AppConfig, db: Database) -> None:
        self.cfg = cfg
        self.db = db
        self.inbox: list[IncomingMessage] = []
        self.sent_records: list[SimulatedSentRecord] = []
        self.active_window_title: str = ""
        self.multi_select_active: bool = False

    def enqueue_incoming(self, msg: IncomingMessage) -> None:
        self.inbox.append(msg)

    def poll_unread_messages(self, whitelist: set[str]) -> list[IncomingMessage]:
        items: list[IncomingMessage] = []
        remaining: list[IncomingMessage] = []
        for msg in self.inbox:
            if is_self_message(msg.sender, is_self=msg.is_self):
                continue
            if msg.contact in whitelist and msg.contact not in self.cfg.wechat.never_reply_names:
                items.append(msg)
            else:
                remaining.append(msg)
        self.inbox = remaining
        return items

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
            return

        if copilot_approved:
            if not self.cfg.is_contact_allowed(contact):
                raise SafetyLockError(
                    f"Simulated real send blocked: {contact!r} not in enabled whitelist"
                )
            return

        if not self.cfg.can_auto_send(contact) or self.db.is_emergency_stopped():
            raise SafetyLockError("Simulated real send blocked under copilot mode")

    def send_text(
        self,
        contact: str,
        text: str,
        *,
        is_self_test: bool = False,
        copilot_approved: bool = False,
    ) -> bool:
        self._assert_send_allowed(contact, text, is_self_test, copilot_approved=copilot_approved)
        if self.multi_select_active:
            raise MultiSelectBlockedError("模拟多选态遮挡")
        if self.active_window_title and self.active_window_title != contact:
            raise WindowTitleMismatchError(
                f"窗口标题不匹配: {self.active_window_title} != {contact}"
            )
        if self.db.check_and_record_dedup(contact, text, self.cfg.rate_limit.dedup_window_seconds):
            raise DuplicateOrSelfError("命中去重窗口")
        self.sent_records.append(SimulatedSentRecord(contact=contact, kind="text", payload=text))
        return True

    def send_image(
        self,
        contact: str,
        image_path: Path,
        *,
        copilot_approved: bool = False,
    ) -> bool:
        dedup_key = f"[meme:{image_path.name}]"
        self._assert_send_allowed(
            contact,
            dedup_key,
            is_self_test=False,
            copilot_approved=copilot_approved,
        )
        if self.multi_select_active:
            raise MultiSelectBlockedError("模拟多选态遮挡")
        if self.active_window_title and self.active_window_title != contact:
            raise WindowTitleMismatchError(
                f"窗口标题不匹配: {self.active_window_title} != {contact}"
            )
        self.sent_records.append(
            SimulatedSentRecord(contact=contact, kind="image", payload=str(image_path))
        )
        return True
