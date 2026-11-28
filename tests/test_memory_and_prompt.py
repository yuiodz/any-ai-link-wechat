"""Tests for dual-track contact isolation, anti-AI prompt rules, JSON repair, vision fallback, and typing cadence."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import yaml

from src.config import LLMConfig, MemoryConfig, TypingConfig
from src.db import Database
from src.llm_client import LLMClient, MalformedDecisionError, parse_llm_decision
from src.memory import MemoryManager
from src.prompt_builder import (
    FORBIDDEN_CUSTOMER_SERVICE_PHRASES,
    build_messages,
    compute_typing_delays,
    sanitize_replies,
)
from src.vision import SAFE_MEDIA_FALLBACK, VisionService


def test_dual_track_memory_strict_contact_isolation(tmp_path: Path) -> None:
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()

    # Create profile for 阿哲 ONLY
    (profiles_dir / "阿哲.yaml").write_text(
        yaml.safe_dump(
            {
                "contact": "阿哲",
                "avg_length": 6.5,
                "punctuation_habits": "不用句号",
                "catchphrases": ["笑死", "老王烧烤"],
                "few_shots": [{"user": "吃啥", "assistant": "整点烧烤"}],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    # Create distinct profile for 小李
    (profiles_dir / "小李.yaml").write_text(
        yaml.safe_dump(
            {
                "contact": "小李",
                "avg_length": 9.0,
                "punctuation_habits": "常用波浪号",
                "catchphrases": ["好的呀"],
                "few_shots": [{"user": "周末干嘛", "assistant": "去爬山呀"}],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    db = Database(tmp_path / "mem.db")
    mem = MemoryManager(db=db, profiles_dir=profiles_dir, cfg=MemoryConfig())

    mem.record_turn("阿哲", "阿哲", "in", "文本", "周五晚上去老王烧烤摊吃烤鸡架", msg_time="2026-11-27 18:00")
    mem.add_fact("阿哲", "约好周五去老王烧烤吃烤鸡架", date_str="2026-11-27")

    mem.record_turn("小李", "小李", "in", "文本", "周六早上八点香山门口集合", msg_time="2026-11-27 19:00")
    mem.add_fact("小李", "约好周六去香山爬山", date_str="2026-11-27")

    ctx_azhe = mem.build_context("阿哲", query="烧烤几点")
    ctx_xiaoli = mem.build_context("小李", query="烧烤几点")

    # Track A strictly isolated
    assert "老王烧烤" in ctx_azhe.style.catchphrases
    assert "老王烧烤" not in ctx_xiaoli.style.catchphrases
    assert "好的呀" in ctx_xiaoli.style.catchphrases

    # Track B facts & recent turns strictly isolated (zero cross-contamination!)
    azhe_fact_texts = " ".join(f.fact_text for f in ctx_azhe.facts)
    xiaoli_fact_texts = " ".join(f.fact_text for f in ctx_xiaoli.facts)
    assert "老王烧烤" in azhe_fact_texts
    assert "香山" not in azhe_fact_texts
    assert "香山" in xiaoli_fact_texts
    assert "老王烧烤" not in xiaoli_fact_texts

    assert all(t["contact"] == "阿哲" for t in ctx_azhe.recent_turns)
    assert all(t["contact"] == "小李" for t in ctx_xiaoli.recent_turns)


def test_prompt_has_no_customer_service_tone_and_sanitizes_replies(tmp_path: Path) -> None:
    db = Database(tmp_path / "prompt.db")
    mem = MemoryManager(db=db, profiles_dir=tmp_path, cfg=MemoryConfig())
    ctx = mem.build_context("阿哲", query="吃啥")

    msgs = build_messages(
        ctx=ctx,
        incoming_text=SAFE_MEDIA_FALLBACK,
        allow_meme=True,
        available_meme_tags=["笑死", "权威"],
    )
    sys_prompt = msgs[0]["content"]
    assert "严禁" in sys_prompt
    assert "绝对禁止客服腔" in sys_prompt
    assert "严禁假装看清图片细节" in sys_prompt

    # Verify sanitize_replies strips trailing '。' and markdown bullets
    cleaned = sanitize_replies(["- 行啊。", "**走起**。", "没问题。", "第四句将被截断"], max_sentences=3)
    assert cleaned == ["行啊", "走起", "没问题"]
    for line in cleaned:
        for bad in FORBIDDEN_CUSTOMER_SERVICE_PHRASES:
            assert bad not in line


def test_json_fault_tolerant_parsing_and_repair() -> None:
    # Dirty output wrapped in markdown code fence + leading chatter + trailing comma
    dirty_fenced = """好的，下面是决策结果：
```json
{
  "action": "reply",
  "reason": "自然回复",
  "replies": ["行啊。", "- 几点见",],
  "meme_tag": null
}
```
请查收。"""
    dec = parse_llm_decision(dirty_fenced)
    assert dec.action == "reply"
    assert dec.replies == ["行啊", "几点见"]
    assert dec.meme_tag == ""

    # Single-quoted Python-dict style output
    dirty_single_quote = "{'action': 'ignore', 'reason': '结束语', 'replies': []}"
    dec2 = parse_llm_decision(dirty_single_quote)
    assert dec2.action == "ignore"
    assert dec2.replies == []

    # Completely invalid output raises MalformedDecisionError
    with pytest.raises(MalformedDecisionError):
        parse_llm_decision("无法输出JSON，随便说两句")

    # Remote retry fallback safely degrades to handoff
    class _AlwaysBadLLM(LLMClient):
        def _call_remote(self, messages):
            return "not json at all"

    client = _AlwaysBadLLM(LLMConfig(api_key="dummy-key", model="dummy"))
    fallback_dec = client.decide([{"role": "user", "content": "hi"}])
    assert fallback_dec.action == "handoff"
    assert fallback_dec.replies == []


def test_vision_safe_fallback_and_typing_delays() -> None:
    vision = VisionService(LLMConfig(api_key="", vision_model=""))
    assert vision.describe_media("动画表情", media_path=None) == SAFE_MEDIA_FALLBACK
    assert vision.describe_media("图片", media_path="non_existent.png") == SAFE_MEDIA_FALLBACK

    delays = compute_typing_delays(
        ["行啊", "七点半老地方见"],
        TypingConfig(base_delay_min=2.0, base_delay_max=5.0, per_char_seconds=0.1, inter_sentence_min=1.5, inter_sentence_max=3.0),
        rng=random.Random(42),
    )
    assert len(delays) == 2
    assert 2.2 <= delays[0] <= 5.2
    assert 2.2 <= delays[1] <= 3.8
