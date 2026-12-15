"""Pytest session isolation so local .env API secrets never trigger live LLM calls during tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_tests_from_local_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_MODEL", "deepseek-chat")
    monkeypatch.setenv("VISION_MODEL", "")
    monkeypatch.setenv("WECHAT_TWIN_IGNORE_LOCAL_CONFIG", "1")
