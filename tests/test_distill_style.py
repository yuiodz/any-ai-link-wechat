"""Tests for distill_style.py using data/raw/sample_friend.txt and JSONL exports."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.config import PROJECT_ROOT
from src.tools.distill_style import distill_profile, parse_chat_export


def test_distill_style_with_sample_friend_txt(tmp_path: Path) -> None:
    sample_path = PROJECT_ROOT / "data" / "raw" / "sample_friend.txt"
    assert sample_path.exists()

    turns = parse_chat_export(sample_path, contact="阿哲")
    assert len(turns) >= 12
    assert any(t.is_self for t in turns)
    assert any(not t.is_self for t in turns)

    # Ensure PII in parsed turns was redacted
    joined = "\n".join(t.content for t in turns)
    assert "13812345678" not in joined
    assert "6222021234567890123" not in joined
    assert "11010119950101123X" not in joined
    assert "350元" not in joined
    assert "[手机号]" in joined
    assert "[银行卡号]" in joined
    assert "[身份证号]" in joined
    assert "[金额]" in joined

    out_yaml = tmp_path / "阿哲.yaml"
    distill_profile(input_path=sample_path, contact="阿哲", output_path=out_yaml)
    assert out_yaml.exists()

    profile = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert profile["contact"] == "阿哲"
    assert isinstance(profile["avg_length"], float)
    assert profile["punctuation_habits"]
    assert len(profile["catchphrases"]) >= 3
    assert 3 <= len(profile["few_shots"]) <= 8

    # Ensure zero leaked PII in serialized YAML
    yaml_text = out_yaml.read_text(encoding="utf-8")
    assert "13812345678" not in yaml_text
    assert "6222021234567890123" not in yaml_text
    assert "11010119950101123X" not in yaml_text


def test_distill_style_jsonl_support(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "chat.jsonl"
    rows = [
        {"sender": "小王", "content": "今晚吃啥", "timestamp": "2026-11-20 18:00"},
        {"sender": "我", "content": "吃烤鱼吧", "timestamp": "2026-11-20 18:01"},
        {"sender": "小王", "content": "手机13900001111联系", "timestamp": "2026-11-20 18:02"},
        {"sender": "我", "content": "收到 没问题", "timestamp": "2026-11-20 18:03"},
    ]
    jsonl_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    out_yaml = tmp_path / "小王.yaml"
    distill_profile(input_path=jsonl_file, contact="小王", output_path=out_yaml)
    yaml_text = out_yaml.read_text(encoding="utf-8")
    assert "13900001111" not in yaml_text
    profile = yaml.safe_load(yaml_text)
    assert profile["contact"] == "小王"
    assert len(profile["few_shots"]) >= 3
