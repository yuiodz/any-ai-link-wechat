"""Tests for MessageDebouncer: 10s multi-message merge and contact isolation."""

from __future__ import annotations

import threading
import time

from src.debounce import AggregatedBatch, MessageDebouncer


def test_merge_three_messages_within_10_seconds() -> None:
    now = [100.0]
    debouncer = MessageDebouncer(default_window=10.0, clock=lambda: now[0])

    # 3 rapid fragments at t=100, 103, 106
    debouncer.push("阿哲", "晚上吃啥", now=100.0)
    debouncer.push("阿哲", "去老王烧烤不", now=103.0)
    debouncer.push("阿哲", "七点半老地方", now=106.0)

    # Countdown was reset at t=106 -> deadline is 116.0
    assert debouncer.pop_ready(now=110.0) == []
    assert debouncer.pop_ready(now=115.9) == []

    ready = debouncer.pop_ready(now=116.0)
    assert len(ready) == 1
    batch = ready[0]
    assert batch.contact == "阿哲"
    assert len(batch.fragments) == 3
    assert batch.merged_text == "晚上吃啥\n去老王烧烤不\n七点半老地方"
    assert debouncer.pending_contacts() == []


def test_contacts_are_isolated_and_do_not_interfere() -> None:
    debouncer = MessageDebouncer(default_window=10.0)

    debouncer.push("阿哲", "今晚打游戏？", now=10.0)
    debouncer.push("小李", "周末去爬山吗", now=14.0)
    debouncer.push("阿哲", "等你十分钟", now=15.0)

    # At t=24.0: 小李 deadline (14+10=24) is due; 阿哲 deadline (15+10=25) is NOT yet due
    ready_at_24 = debouncer.pop_ready(now=24.0)
    assert [b.contact for b in ready_at_24] == ["小李"]
    assert ready_at_24[0].merged_text == "周末去爬山吗"
    assert debouncer.pending_contacts() == ["阿哲"]

    # At t=25.0: 阿哲 is due with both fragments merged
    ready_at_25 = debouncer.pop_ready(now=25.0)
    assert [b.contact for b in ready_at_25] == ["阿哲"]
    assert ready_at_25[0].merged_text == "今晚打游戏？\n等你十分钟"


def test_timer_mode_resets_and_flushes() -> None:
    results: list[AggregatedBatch] = []
    done = threading.Event()

    def _on_flush(batch: AggregatedBatch) -> None:
        results.append(batch)
        done.set()

    debouncer = MessageDebouncer(default_window=0.08, use_timers=True, on_flush=_on_flush)
    debouncer.push("阿哲", "第一句")
    time.sleep(0.03)
    debouncer.push("阿哲", "第二句")
    assert done.wait(timeout=1.0)
    assert len(results) == 1
    assert results[0].merged_text == "第一句\n第二句"
    debouncer.cancel_all()
