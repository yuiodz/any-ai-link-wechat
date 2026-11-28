"""Per-contact message debounce aggregator (8-15s configurable countdown)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class IncomingFragment:
    text: str
    msg_type: str = "文本"
    timestamp: float = 0.0
    sender: str = ""


@dataclass(frozen=True)
class AggregatedBatch:
    contact: str
    fragments: tuple[IncomingFragment, ...]
    merged_text: str
    first_timestamp: float
    last_timestamp: float


@dataclass
class _ContactBuffer:
    window_seconds: float
    fragments: list[IncomingFragment] = field(default_factory=list)
    deadline: float = 0.0
    timer: threading.Timer | None = None


class MessageDebouncer:
    """Aggregate rapid consecutive messages from the same contact with isolated timers."""

    def __init__(
        self,
        default_window: float = 10.0,
        clock: Callable[[], float] | None = None,
        use_timers: bool = False,
        on_flush: Callable[[AggregatedBatch], None] | None = None,
    ) -> None:
        self.default_window = default_window
        self._clock = clock or time.monotonic
        self._use_timers = use_timers
        self._on_flush = on_flush
        self._lock = threading.RLock()
        self._buffers: dict[str, _ContactBuffer] = {}

    def push(
        self,
        contact: str,
        text: str,
        msg_type: str = "文本",
        sender: str = "",
        window_seconds: float | None = None,
        now: float | None = None,
    ) -> None:
        """Add a fragment for contact and reset that contact's debounce countdown."""
        ts = self._clock() if now is None else now
        win = self.default_window if window_seconds is None else window_seconds
        frag = IncomingFragment(
            text=text.strip(),
            msg_type=msg_type,
            timestamp=ts,
            sender=sender or contact,
        )
        with self._lock:
            buf = self._buffers.get(contact)
            if buf is None:
                buf = _ContactBuffer(window_seconds=win)
                self._buffers[contact] = buf
            else:
                buf.window_seconds = win
                if buf.timer is not None:
                    buf.timer.cancel()
                    buf.timer = None

            buf.fragments.append(frag)
            buf.deadline = ts + win

            if self._use_timers and self._on_flush is not None:
                timer = threading.Timer(win, self._timer_fire, args=(contact, buf.deadline))
                timer.daemon = True
                buf.timer = timer
                timer.start()

    def _timer_fire(self, contact: str, expected_deadline: float) -> None:
        batch: AggregatedBatch | None = None
        with self._lock:
            buf = self._buffers.get(contact)
            if buf is None or buf.deadline != expected_deadline:
                return
            batch = self._drain_buffer(contact)
        if batch is not None and self._on_flush is not None:
            self._on_flush(batch)

    def _drain_buffer(self, contact: str) -> AggregatedBatch | None:
        buf = self._buffers.pop(contact, None)
        if buf is None or not buf.fragments:
            return None
        if buf.timer is not None:
            buf.timer.cancel()
        merged_lines = [f.text for f in buf.fragments if f.text]
        return AggregatedBatch(
            contact=contact,
            fragments=tuple(buf.fragments),
            merged_text="\n".join(merged_lines),
            first_timestamp=buf.fragments[0].timestamp,
            last_timestamp=buf.fragments[-1].timestamp,
        )

    def pop_ready(self, now: float | None = None) -> list[AggregatedBatch]:
        """Pop all contact batches whose countdown deadline has elapsed."""
        ts = self._clock() if now is None else now
        ready: list[AggregatedBatch] = []
        with self._lock:
            due_contacts = [
                contact for contact, buf in self._buffers.items() if ts >= buf.deadline
            ]
            for contact in due_contacts:
                batch = self._drain_buffer(contact)
                if batch is not None:
                    ready.append(batch)
        return ready

    def flush_all(self) -> list[AggregatedBatch]:
        """Force-flush all buffered contacts (used in simulation or shutdown)."""
        with self._lock:
            contacts = list(self._buffers.keys())
            batches: list[AggregatedBatch] = []
            for contact in contacts:
                batch = self._drain_buffer(contact)
                if batch is not None:
                    batches.append(batch)
            return batches

    def pending_contacts(self) -> list[str]:
        with self._lock:
            return list(self._buffers.keys())

    def cancel_all(self) -> None:
        with self._lock:
            for buf in self._buffers.values():
                if buf.timer is not None:
                    buf.timer.cancel()
            self._buffers.clear()
