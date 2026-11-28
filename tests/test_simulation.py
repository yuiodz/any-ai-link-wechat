"""Tests for end-to-end simulation pipeline and copilot loop error backoff."""

from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.db import Database
from src.main import TwinAgent, run_simulation
from src.wechat_adapter import SimulatedWeChatAdapter


def test_e2e_simulation_generates_report(tmp_path: Path) -> None:
    cfg = load_config()
    report_file = tmp_path / "simulation_report.log"
    text = run_simulation(cfg=cfg, log_path=report_file)

    assert report_file.exists()
    assert "mode='copilot'" in text
    assert "[场景 1]" in text
    assert "[场景 2]" in text
    assert "[场景 3]" in text
    assert "[场景 4]" in text
    assert "状态=handoff" in text
    assert "真实消息外发数=0" in text


def test_copilot_loop_catches_errors_without_crashing(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config()
    db = Database(tmp_path / "loop.db")
    transport = SimulatedWeChatAdapter(cfg, db)
    agent = TwinAgent(cfg=cfg, db=db, transport=transport)

    calls = {"n": 0}

    def _boom(_whitelist):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient UIA hiccup")
        return []

    monkeypatch.setattr(transport, "poll_unread_messages", _boom)
    monkeypatch.setattr("time.sleep", lambda _secs: None)

    agent.run_copilot_loop(max_cycles=2)
    assert calls["n"] == 2
