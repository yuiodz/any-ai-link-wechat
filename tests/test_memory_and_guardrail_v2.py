"""Tests for v2 memory evolution (style_feedback, async LLM fact extraction), special routing, and regenerate instruction."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from src.config import GuardrailConfig, LLMConfig, MemoryConfig
from src.db import Database
from src.guardrail import SpecialRouteResult, check_special_message
from src.llm_client import LLMClient, MockLLMClient, parse_llm_decision
from src.memory import MemoryManager
from src.prompt_builder import build_messages


def test_style_feedback_few_shot_injection_isolation_and_limit(tmp_path: Path) -> None:
    db = Database(tmp_path / "style_fb.db")
    mem = MemoryManager(
        db=db,
        profiles_dir=tmp_path,
        cfg=MemoryConfig(style_feedback_limit=5),
    )

    for idx in range(7):
        db.add_style_feedback(
            contact="阿哲",
            incoming_text=f"阿哲消息{idx} 手机号13812345678",
            original_replies=[f"原回复{idx}"],
            final_replies=[f"改稿回复{idx} 花了200元"],
            now=100.0 + idx,
        )

    db.add_style_feedback(
        contact="小李",
        incoming_text="小李的私人提问",
        original_replies=["好的"],
        final_replies=["小李专属回复"],
        now=200.0,
    )

    ctx_azhe = mem.build_context("阿哲", query="吃啥")
    ctx_xiaoli = mem.build_context("小李", query="吃啥")

    assert len(ctx_azhe.style_feedbacks) == 5
    assert [fb["assistant"] for fb in ctx_azhe.style_feedbacks] == [
        f"改稿回复{idx} 花了[金额]" for idx in range(2, 7)
    ]
    assert all("13812345678" not in fb["user"] and "[手机号]" in fb["user"] for fb in ctx_azhe.style_feedbacks)
    assert all("小李" not in str(fb) for fb in ctx_azhe.style_feedbacks)

    assert len(ctx_xiaoli.style_feedbacks) == 1
    assert ctx_xiaoli.style_feedbacks[0]["assistant"] == "小李专属回复"

    msgs = build_messages(ctx_azhe, incoming_text="晚上吃啥")
    sys_prompt = msgs[0]["content"]
    high_weight_header = "【最高权重：机主最近亲自改稿确认的真实回复样本（仅限阿哲，必须优先模仿）】"
    track_a_header = "【轨道A：对话风格样本（仅限阿哲）】"
    assert high_weight_header in sys_prompt
    assert track_a_header in sys_prompt
    assert sys_prompt.index(high_weight_header) < sys_prompt.index(track_a_header)
    assert "改稿回复6 花了[金额]" in sys_prompt
    assert "改稿回复0" not in sys_prompt
    assert "小李专属回复" not in sys_prompt


def test_async_fact_extraction_triggers_at_6_valid_turns_with_dedup_and_redaction(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "async_facts.db")
    captured_calls: list[tuple[str, list[dict[str, Any]], str]] = []

    class _SpyFactLLM:
        def extract_facts(
            self, contact: str, redacted_turns: list[dict[str, Any]]
        ) -> list[dict[str, str]]:
            captured_calls.append((contact, redacted_turns, threading.current_thread().name))
            return [
                {
                    "date_str": "2026-12-05",
                    "fact_text": "约好周日下午打球",
                    "keywords": "周日 打球",
                },
                {
                    "date_str": "2026-12-05",
                    "fact_text": "手机13900001111联系转我500",
                    "keywords": "电话",
                },
            ]

    mem = MemoryManager(
        db=db,
        profiles_dir=tmp_path,
        cfg=MemoryConfig(
            async_fact_extraction=True,
            fact_extract_trigger_turns=6,
        ),
        fact_llm_client=_SpyFactLLM(),
    )

    try:
        # Pre-seed duplicate fact to verify deduplication
        mem.add_fact("阿哲", "约好周日下午打球", date_str="2026-12-05")

        # Invalid turns (empty or non-in/out direction) must not count toward 6 turns
        mem.record_turn("阿哲", "系统", "system", "系统", "系统提示", msg_time="2026-12-05 10:00")
        mem.record_turn("阿哲", "阿哲", "in", "文本", "   ", msg_time="2026-12-05 10:01")

        # Record 5 valid turns -> must NOT trigger yet
        for i in range(5):
            mem.record_turn(
                "阿哲",
                "阿哲" if i % 2 == 0 else "我",
                "in" if i % 2 == 0 else "out",
                "文本",
                f"周日下午打球第{i}句 电话13812345678",
                msg_time="2026-12-05 10:02",
            )
        assert len(captured_calls) == 0

        # 6th valid turn triggers async extraction on background thread
        mem.record_turn(
            "阿哲",
            "阿哲",
            "in",
            "文本",
            "老地方球馆见 转我300元AA",
            msg_time="2026-12-05 10:03",
        )
        assert mem.wait_async_tasks(timeout=5.0) is True
        assert len(captured_calls) == 1

        call_contact, call_turns, thread_name = captured_calls[0]
        assert call_contact == "阿哲"
        assert "fact-extractor" in thread_name
        assert len(call_turns) == 6
        for turn in call_turns:
            assert "13812345678" not in turn["content"]
            assert "300元" not in turn["content"]

        facts = db.get_all_facts("阿哲")
        # 1 pre-seeded + 1 new redacted fact (duplicate "约好周日下午打球" skipped)
        assert len(facts) == 2
        fact_texts = [f["fact_text"] for f in facts]
        assert "[2026-12-05] 约好周日下午打球" in fact_texts
        redacted_facts = [t for t in fact_texts if "13900001111" not in t and "[手机号]" in t]
        assert len(redacted_facts) == 1
        assert "[金额]" in redacted_facts[0]
        assert db.get_all_facts("小李") == []
    finally:
        mem.shutdown(wait=True)


def test_async_fact_extraction_fallback_when_llm_returns_empty(tmp_path: Path) -> None:
    db = Database(tmp_path / "fallback_facts.db")

    class _EmptyLLM:
        def extract_facts(
            self, contact: str, redacted_turns: list[dict[str, Any]]
        ) -> list[dict[str, str]]:
            return []

    mem = MemoryManager(
        db=db,
        profiles_dir=tmp_path,
        cfg=MemoryConfig(async_fact_extraction=True, fact_extract_trigger_turns=6),
        fact_llm_client=_EmptyLLM(),
    )
    try:
        for i in range(6):
            content = "周五晚上去老王烧烤摊" if i == 5 else f"闲聊第{i}句"
            mem.record_turn("阿哲", "阿哲", "in", "文本", content, msg_time="2026-12-05 19:00")
        assert mem.wait_async_tasks(timeout=5.0) is True
        facts = db.get_all_facts("阿哲")
        assert len(facts) == 1
        assert "老王烧烤摊" in facts[0]["fact_text"]
    finally:
        mem.shutdown(wait=True)


def test_llm_client_extract_facts_mock_and_remote(monkeypatch) -> None:
    # 1. Mock mode makes zero network calls
    mock_client = LLMClient(LLMConfig(api_key="", model="deepseek-chat"))
    turns = [
        {"direction": "in", "content": "周日去打球，手机号13812345678", "msg_time": "2026-12-05 12:00"},
        {"direction": "in", "content": "ok", "msg_time": "2026-12-05 12:01"},
    ]
    mock_facts = mock_client.extract_facts("阿哲", turns)
    assert len(mock_facts) == 1
    assert mock_facts[0]["date_str"] == "2026-12-05"
    assert "13812345678" not in mock_facts[0]["fact_text"]
    assert "[手机号]" in mock_facts[0]["fact_text"]

    # 2. Remote mode strips code fences & redacts any leaked PII
    remote_client = LLMClient(LLMConfig(api_key="sk-test", model="deepseek-chat"))

    def _fake_remote(messages: list[dict[str, str]]) -> str:
        # Ensure incoming turns were already redacted before sending to remote LLM
        assert "13812345678" not in messages[-1]["content"]
        return """```json
[
  {"date_str": "2026-12-05", "fact_text": "周日下午打球，联系13911112222花了180元", "keywords": "打球 13911112222"}
]
```"""

    monkeypatch.setattr(remote_client, "_call_remote", _fake_remote)
    remote_facts = remote_client.extract_facts("阿哲", turns)
    assert len(remote_facts) == 1
    assert remote_facts[0]["date_str"] == "2026-12-05"
    assert "13911112222" not in remote_facts[0]["fact_text"]
    assert "[手机号]" in remote_facts[0]["fact_text"]
    assert "[金额]" in remote_facts[0]["fact_text"]
    assert "13911112222" not in remote_facts[0]["keywords"]


def test_special_message_routing_and_voice_policies() -> None:
    cfg = GuardrailConfig()

    for msg_text, msg_type in (
        ("未接语音通话", "文本"),
        ("语音通话已取消", "文本"),
        ("语音通话", "语音通话"),
        ("视频通话", "文本"),
        ("发来视频", "视频通话"),
        ("[文件] 报价单.pdf", "文本"),
        ("合同", "文件"),
        ("[位置] 北京市朝阳区", "文本"),
        ("共享位置", "位置"),
        ("[视频号] 搞笑视频", "文本"),
        ("转发视频", "视频号"),
    ):
        res = check_special_message(msg_text, msg_type, cfg)
        assert isinstance(res, SpecialRouteResult)
        assert res.matched is True
        assert res.action == "handoff"

    # Pure [语音] with default ask_followup
    for voice_text, voice_type in (
        ("[语音]", "文本"),
        ("[语音] 8\"", "文本"),
        ("[语音] 12秒", "语音"),
        ("[语音]\n[语音] 5\"", "文本"),
    ):
        res_ask = check_special_message(voice_text, voice_type, cfg)
        assert res_ask.matched is True
        assert res_ask.action == "ask_followup"
        assert res_ask.rule == "voice:ask_followup"

        # Per-contact override to handoff
        res_handoff = check_special_message(
            voice_text, voice_type, cfg, contact_voice_policy="handoff"
        )
        assert res_handoff.matched is True
        assert res_handoff.action == "handoff"
        assert res_handoff.rule == "voice:handoff"

    # Normal text does not match special router
    normal_res = check_special_message("今晚去吃烧烤不", "文本", cfg)
    assert normal_res.matched is False
    assert normal_res.action == ""


def test_pure_voice_prompt_anti_hallucination_and_mock_reply(tmp_path: Path) -> None:
    db = Database(tmp_path / "voice_prompt.db")
    mem = MemoryManager(db=db, profiles_dir=tmp_path, cfg=MemoryConfig())
    ctx = mem.build_context("阿哲", query="[语音]")

    msgs = build_messages(ctx, incoming_text="[语音]", voice_policy="ask_followup")
    sys_prompt = msgs[0]["content"]
    assert "严禁脑补或编造语音里的内容" in sys_prompt
    assert "刚没方便听 打字说" in sys_prompt

    msgs_handoff = build_messages(ctx, incoming_text="[语音]", voice_policy="handoff")
    assert '"action": "handoff"' in msgs_handoff[0]["content"]

    mock = MockLLMClient()
    dec = parse_llm_decision(mock.complete(msgs))
    assert dec.action == "reply"
    assert dec.replies == ["刚没方便听 打字说"]
    assert "禁止脑补" in dec.reason


def test_regenerate_instruction_in_prompt_and_mock_llm(tmp_path: Path) -> None:
    db = Database(tmp_path / "regen.db")
    mem = MemoryManager(db=db, profiles_dir=tmp_path, cfg=MemoryConfig())
    ctx = mem.build_context("阿哲", query="吃啥")

    base_msgs = build_messages(ctx, incoming_text="晚上吃啥")
    casual_msgs = build_messages(
        ctx, incoming_text="晚上吃啥", regenerate_instruction="语气更随意一点"
    )
    short_msgs = build_messages(
        ctx, incoming_text="晚上吃啥", regenerate_instruction="简短一点"
    )

    assert "【机主本次重新生成指引】" not in base_msgs[1]["content"]
    assert "【机主本次重新生成指引】语气更随意一点" in casual_msgs[1]["content"]
    assert "【机主本次重新生成指引】简短一点" in short_msgs[1]["content"]

    mock = MockLLMClient()
    base_dec = parse_llm_decision(mock.complete(base_msgs))
    casual_dec = parse_llm_decision(mock.complete(casual_msgs))
    short_dec = parse_llm_decision(mock.complete(short_msgs))

    assert base_dec.action == "reply"
    assert casual_dec.action == "reply"
    assert short_dec.action == "reply"
    assert casual_dec.replies != base_dec.replies
    assert short_dec.replies != base_dec.replies
    assert "语气更随意一点" in casual_dec.reason
    assert len(short_dec.replies) == 1

    # End phrase still ignored cleanly even when regenerate_instruction is appended
    end_msgs = build_messages(ctx, incoming_text="好嘞", regenerate_instruction="更随意")
    end_dec = parse_llm_decision(mock.complete(end_msgs))
    assert end_dec.action == "ignore"
