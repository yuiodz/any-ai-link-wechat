"""Desktop notification service with safe log fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class NotificationRecord:
    title: str
    message: str
    delivered_toast: bool
    contact: str
    layer: str


class Notifier:
    """Send Windows desktop toast alerts via winotify, falling back to log warnings safely."""

    def __init__(self, app_id: str = "WeChat Twin Copilot", enable_toast: bool = True) -> None:
        self.app_id = app_id
        self.enable_toast = enable_toast
        self.history: list[NotificationRecord] = []

    def notify_handoff(self, contact: str, layer: str, reason: str, snippet: str) -> NotificationRecord:
        title = f"[人工接管告警/{layer}] {contact}"
        short_snippet = snippet.strip().replace("\n", " ")[:60]
        message = f"原因: {reason} | 内容: {short_snippet}"
        delivered = False

        if self.enable_toast:
            try:
                from winotify import Notification  # type: ignore

                toast = Notification(app_id=self.app_id, title=title, msg=message)
                toast.show()
                delivered = True
            except Exception as exc:
                logger.warning("Desktop toast unavailable (%s); falling back to log alert.", exc)

        logger.warning("%s -> %s", title, message)
        record = NotificationRecord(
            title=title,
            message=message,
            delivered_toast=delivered,
            contact=contact,
            layer=layer,
        )
        self.history.append(record)
        return record
