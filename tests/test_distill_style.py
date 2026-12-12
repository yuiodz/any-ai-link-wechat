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


def test_distill_wechat_desktop_two_line_and_self_names(tmp_path: Path) -> None:
    export_file = tmp_path / "classmate.txt"
    export_file.write_text(
        "\n".join(
            [
                "同学A",
                "2026年11月25日 22:35",
                "9.71 复制打开视频 https://example.com/share/1",
                "",
                "同学A",
                "2026年11月25日 22:36",
                "明天早八好困啊[流泪]",
                "",
                "我的昵称",
                "2026年11月25日 22:37",
                "同感",
                "",
                "同学A",
                "2026年12月03日  0:30",
                "刚看完作业",
                "",
                "同学A",
                "2026年12月03日  0:30",
                "准备睡了",
                "",
                "我的昵称",
                "2026年12月03日  0:31",
                "[图片] 微信图片_20261203003100_101.dat",
                "",
                "我的昵称",
                "2026年12月03日  0:31",
                "晚安",
                "",
                "同学A",
                "2026年12月12日 20:43",
                "明晚自习不",
                "",
                "我的昵称",
                "2026年12月12日 20:43",
                "去",
            ]
        ),
        encoding="utf-8",
    )

    turns = parse_chat_export(export_file, contact="林同学", self_names=["我的昵称"])
    assert len(turns) == 9
    assert sum(1 for t in turns if t.is_self) == 4
    assert any(t.content == "[图片]" for t in turns if t.is_self)

    out_yaml = tmp_path / "林同学.yaml"
    distill_profile(
        input_path=export_file,
        contact="林同学",
        output_path=out_yaml,
        self_names=["我的昵称"],
        relationship="同班同学",
    )
    profile = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert profile["contact"] == "林同学"
    assert profile["avg_length"] == 1.7
    assert "同班同学" in profile["tone_notes"]
    shots = profile["few_shots"]
    assert len(shots) == 3
    assert shots[0]["assistant"] == "同感"
    assert shots[1]["assistant"] == "晚安"
    assert shots[2]["assistant"] == "去"
    assert "example.com" not in shots[0]["user"]
    assert ".dat" not in yaml.safe_dump(profile, allow_unicode=True)


def test_local_yaml_overrides_and_profile_loading(tmp_path: Path) -> None:
    from src.config import load_config
    from src.db import Database
    from src.memory import MemoryManager
    from src.prompt_builder import build_messages

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    profiles_dir = tmp_path / "data" / "profiles"
    profiles_dir.mkdir(parents=True)

    (cfg_dir / "settings.yaml").write_text(
        "mode: copilot\nwechat:\n  self_names: []\n",
        encoding="utf-8",
    )
    (cfg_dir / "settings.local.yaml").write_text(
        "wechat:\n  self_names:\n    - 我的昵称\n",
        encoding="utf-8",
    )
    (cfg_dir / "contacts.yaml").write_text(
        "contacts:\n  阿哲:\n    enabled: true\n    profile: 阿哲.yaml\n",
        encoding="utf-8",
    )
    (cfg_dir / "contacts.local.yaml").write_text(
        "\n".join(
            [
                "contacts:",
                "  林同学:",
                "    enabled: true",
                "    pinned: true",
                "    auto_send: false",
                "    relationship: 同班同学",
                "    profile: 林同学.yaml",
                "    allow_meme: true",
                "    notes: 吐槽日常，回复简短",
            ]
        ),
        encoding="utf-8",
    )
    (profiles_dir / "林同学.yaml").write_text(
        "\n".join(
            [
                "contact: 林同学",
                "avg_length: 2.0",
                "punctuation_habits: 极少用句号",
                "catchphrases: [行, 晚安]",
                "tone_notes: 同学口语简短风",
                "few_shots:",
                "  - user: 明天去不去",
                "    assistant: 去",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(project_root=tmp_path)
    assert "我的昵称" in cfg.wechat.self_names
    assert cfg.is_contact_allowed("阿哲") is True
    assert cfg.is_contact_allowed("林同学") is True
    assert cfg.contacts["林同学"].relationship == "同班同学"
    assert cfg.contacts["林同学"].auto_send is False

    db = Database(tmp_path / "app.db")
    mm = MemoryManager(db=db, profiles_dir=cfg.paths.profiles_dir, cfg=cfg.memory)
    try:
        ctx = mm.build_context(
            contact="林同学",
            query="自习",
            profile_filename=cfg.contacts["林同学"].profile,
        )
        assert ctx.style.contact == "林同学"
        assert len(ctx.style.few_shots) == 1

        msgs = build_messages(
            ctx=ctx,
            incoming_text="去不去图书馆",
            allow_meme=cfg.contacts["林同学"].allow_meme,
            relationship=cfg.contacts["林同学"].relationship,
            contact_notes=cfg.contacts["林同学"].notes,
        )
        assert "同班同学" in msgs[0]["content"]
        assert "联系人备注" in msgs[0]["content"]
    finally:
        mm.shutdown()
