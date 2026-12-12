"""Distill per-contact chat style profile YAML from WeChat multi-select .txt or .jsonl logs."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.config import LLMConfig, PROJECT_ROOT, load_config
from src.privacy import redact_sensitive_text

# Format 1: "阿哲 2026/11/18 19:12" or "阿哲 2026-11-18 19:12:30" or "阿哲 2026年10月04日 22:24"
_HEADER_LINE_RE = re.compile(
    r"^(?P<sender>.+?)\s+(?P<ts>(?:\d{4}(?:[-/]\d{1,2}[-/]\d{1,2}|年\d{1,2}月\d{1,2}日)\s+)?\d{1,2}:\d{2}(?::\d{2})?)$"
)
# Standalone timestamp line in WeChat Desktop copy-paste exports:
# Line 1: Sender
# Line 2: "2026年10月04日 22:24" (or "2026年12月03日  0:30" / "2026/10/04 22:24")
_TIMESTAMP_ONLY_RE = re.compile(
    r"^(?:\d{4}(?:[-/]\d{1,2}[-/]\d{1,2}|年\d{1,2}月\d{1,2}日)\s+)?\d{1,2}:\d{2}(?::\d{2})?$"
)
# Format 2: "[2026-11-18 19:12] 阿哲: 消息"
_BRACKET_LINE_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\]\s*(?P<sender>[^:：]+)[:：]\s*(?P<content>.*)$"
)
# Format 3: "阿哲: 消息"
_COLON_LINE_RE = re.compile(r"^(?P<sender>[^:：\s][^:：]{0,24})[:：]\s+(?P<content>.+)$")

_WECHAT_MEDIA_FILE_RE = re.compile(
    r"^(\[(?:图片|视频|语音|文件)\])\s+微信(?:图片|视频|文件)_[0-9A-Za-z_-]+\.[A-Za-z0-9]{2,5}$"
)
_PURE_MEDIA_STUB_RE = re.compile(
    r"^(?:\[(?:图片|视频|语音|文件|转账|链接|动画表情|视频号|位置|合并转发的聊天记录)\](?:\s+|\n)*)+$"
)
_TRIVIAL_NUMERIC_PING_RE = re.compile(r"^\d{1,2}$")
_URL_SHARE_RE = re.compile(r"https?://\S+|复制打开\S*", re.IGNORECASE)
_UNSAFE_SAMPLE_KEYWORDS = ("色情", "他妈", "妈的", "操你")

_SELF_ALIASES = frozenset({"我", "me", "self", "本人", "我自己"})

_CANDIDATE_CATCHPHRASES = (
    "笑死",
    "666",
    "确实",
    "行",
    "行啊",
    "妥",
    "离谱",
    "收到",
    "来",
    "走起",
    "冲",
    "哈哈",
    "哈哈哈",
    "牛",
    "ok",
    "OK",
    "还好",
    "整点",
    "老地方",
    "没事",
    "没问题",
    "可以",
)


@dataclass(frozen=True)
class ParsedTurn:
    sender: str
    content: str
    timestamp: str
    is_self: bool


def _normalize_turn_text(text: str) -> str:
    """Normalize WeChat export attachment filenames and redact sensitive PII."""
    normalized_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = _WECHAT_MEDIA_FILE_RE.sub(r"\1", line)
        normalized_lines.append(line)
    joined = "\n".join(normalized_lines).strip()
    return redact_sensitive_text(joined)


def _is_pure_media_stub(text: str) -> bool:
    cleaned = text.strip()
    return not cleaned or bool(_PURE_MEDIA_STUB_RE.match(cleaned))


def _looks_like_two_line_sender(line: str, next_line: str) -> bool:
    """Detect WeChat Desktop 2-line header: `<sender>\\n<timestamp>`."""
    if not line or not next_line:
        return False
    if len(line) > 40 or line.startswith("[") or line.startswith(("http://", "https://")):
        return False
    if _TIMESTAMP_ONLY_RE.match(line):
        return False
    return bool(_TIMESTAMP_ONLY_RE.match(next_line))


def parse_chat_export(
    file_path: Path,
    contact: str,
    self_names: Iterable[str] | None = None,
) -> list[ParsedTurn]:
    """Parse WeChat multi-select copy plain text (.txt) or JSONL (.jsonl) with PII redaction."""
    effective_self = _SELF_ALIASES | {
        s.strip() for s in (self_names or ()) if str(s).strip()
    }
    raw_text = Path(file_path).read_text(encoding="utf-8")
    if Path(file_path).suffix.lower() == ".jsonl":
        return _parse_jsonl(raw_text, contact=contact, self_names=effective_self)
    return _parse_plain_text(raw_text, contact=contact, self_names=effective_self)


def _is_self_sender(sender: str, self_names: set[str] | frozenset[str]) -> bool:
    s = sender.strip()
    return s in self_names or s.lower() in {x.lower() for x in self_names}


def _parse_jsonl(
    raw_text: str, contact: str, self_names: set[str] | frozenset[str]
) -> list[ParsedTurn]:
    turns: list[ParsedTurn] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        sender = str(
            obj.get("sender") or obj.get("消息发送人") or obj.get("role") or ""
        ).strip()
        content = str(
            obj.get("content") or obj.get("消息内容") or obj.get("text") or ""
        ).strip()
        ts = str(obj.get("timestamp") or obj.get("消息发送时间") or obj.get("time") or "")
        is_self_flag = obj.get("is_self")
        if is_self_flag is None:
            is_self = _is_self_sender(sender or ("我" if obj.get("role") == "assistant" else contact), self_names)
        else:
            is_self = bool(is_self_flag)
        if not sender:
            sender = "我" if is_self else contact
        cleaned = _normalize_turn_text(content)
        if cleaned:
            turns.append(ParsedTurn(sender=sender, content=cleaned, timestamp=ts, is_self=is_self))
    return turns


def _parse_plain_text(
    raw_text: str, contact: str, self_names: set[str] | frozenset[str]
) -> list[ParsedTurn]:
    turns: list[ParsedTurn] = []
    lines = raw_text.splitlines()
    current_sender: str | None = None
    current_ts: str = ""
    buffer: list[str] = []

    def _flush() -> None:
        nonlocal current_sender, current_ts, buffer
        if current_sender is not None and buffer:
            joined = "\n".join(line for line in buffer if line.strip()).strip()
            cleaned = _normalize_turn_text(joined)
            if cleaned:
                turns.append(
                    ParsedTurn(
                        sender=current_sender,
                        content=cleaned,
                        timestamp=current_ts,
                        is_self=_is_self_sender(current_sender, self_names),
                    )
                )
        current_sender = None
        current_ts = ""
        buffer = []

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            _flush()
            i += 1
            continue

        if i + 1 < len(lines):
            next_stripped = lines[i + 1].strip()
            if _looks_like_two_line_sender(stripped, next_stripped):
                _flush()
                current_sender = stripped
                current_ts = next_stripped
                i += 2
                continue

        header_m = _HEADER_LINE_RE.match(stripped)
        if header_m:
            _flush()
            current_sender = header_m.group("sender").strip()
            current_ts = header_m.group("ts").strip()
            i += 1
            continue

        bracket_m = _BRACKET_LINE_RE.match(stripped)
        if bracket_m:
            _flush()
            sender = bracket_m.group("sender").strip()
            ts = bracket_m.group("ts").strip()
            cleaned = _normalize_turn_text(bracket_m.group("content").strip())
            if cleaned:
                turns.append(
                    ParsedTurn(
                        sender=sender,
                        content=cleaned,
                        timestamp=ts,
                        is_self=_is_self_sender(sender, self_names),
                    )
                )
            i += 1
            continue

        if current_sender is not None:
            buffer.append(stripped)
            i += 1
            continue

        colon_m = _COLON_LINE_RE.match(stripped)
        if colon_m:
            sender = colon_m.group("sender").strip()
            cleaned = _normalize_turn_text(colon_m.group("content").strip())
            if cleaned:
                turns.append(
                    ParsedTurn(
                        sender=sender,
                        content=cleaned,
                        timestamp="",
                        is_self=_is_self_sender(sender, self_names),
                    )
                )
        i += 1

    _flush()
    return turns


def _clean_burst_texts(texts: list[str], is_self: bool) -> str:
    """Join consecutive messages from one speaker while filtering noisy stubs/URLs."""
    kept: list[str] = []
    for raw in texts:
        text = redact_sensitive_text(raw.strip())
        if not text:
            continue
        if any(bad in text for bad in _UNSAFE_SAMPLE_KEYWORDS):
            continue
        if _URL_SHARE_RE.search(text):
            continue
        if _is_pure_media_stub(text):
            continue
        if _TRIVIAL_NUMERIC_PING_RE.match(text):
            continue
        kept.append(text)
    if not kept:
        # Preserve single-turn sticker/emoji cue on incoming user side when no text in burst
        if not is_self:
            for raw in texts:
                text = raw.strip()
                if text and text not in ("[动画表情]", "[图片]", "[视频]", "[转账]", "[链接]"):
                    return redact_sensitive_text(text)
        return ""
    if is_self:
        return " ".join(kept[:3]).strip()
    return " ".join(kept[-3:]).strip()


def _fallback_shots_for(contact: str, relationship: str) -> tuple[tuple[str, str], ...]:
    rel = f"{contact} {relationship}"
    if any(k in rel for k in ("父", "母", "爸", "妈", "家")):
        return (
            ("今天练得怎么样", "刚弄完"),
            ("早点休息", "好 知道了"),
            ("周末回来吃饭不", "回 看情况"),
        )
    return (
        ("晚上吃啥", "随便 点个烧烤？"),
        ("太离谱了哈哈", "笑死 确实"),
        ("明天老地方见", "妥 准时到"),
    )


def _analyze_style_offline(
    turns: list[ParsedTurn], contact: str, relationship: str = ""
) -> dict[str, Any]:
    """Deterministic rule-based statistical style extractor (used offline or without API key)."""
    my_msgs = [t.content for t in turns if t.is_self]
    raw_targets = my_msgs if my_msgs else [t.content for t in turns]
    text_targets = [
        m
        for m in raw_targets
        if not _is_pure_media_stub(m) and not _TRIVIAL_NUMERIC_PING_RE.match(m.strip())
    ]
    target_msgs = text_targets if text_targets else [
        m for m in raw_targets if not _is_pure_media_stub(m)
    ] or raw_targets
    if not target_msgs:
        target_msgs = ["行", "收到", "确实"]

    lengths = [len(m.replace("\n", " ")) for m in target_msgs]
    avg_len = round(sum(lengths) / max(1, len(lengths)), 1)

    total = len(target_msgs)
    with_period = sum(1 for m in target_msgs if "。" in m)
    with_space_sep = sum(1 for m in target_msgs if " " in m)
    with_question = sum(1 for m in target_msgs if "?" in m or "？" in m)
    with_exclaim = sum(1 for m in target_msgs if "!" in m or "！" in m)

    habits_parts: list[str] = []
    if with_period / total < 0.15:
        habits_parts.append("极少使用句号。")
    else:
        habits_parts.append("偶尔使用句号。")
    if with_space_sep / total >= 0.3:
        habits_parts.append("习惯用空格代替逗号分句")
    if with_question > 0:
        habits_parts.append("疑问句常简短带问号")
    if with_exclaim == 0:
        habits_parts.append("极少使用感叹号")
    punctuation_habits = "，".join(p.rstrip("。") for p in habits_parts)

    phrase_counts: Counter[str] = Counter()
    for msg in target_msgs:
        low = msg.lower()
        for phrase in _CANDIDATE_CATCHPHRASES:
            if phrase.lower() in low:
                phrase_counts[phrase] += 1
        # Also include very short 1-6 char standalone text replies as catchphrase candidates
        stripped = msg.strip()
        if (
            1 <= len(stripped) <= 6
            and "[" not in stripped
            and not _TRIVIAL_NUMERIC_PING_RE.match(stripped)
            and not any(bad in stripped for bad in _UNSAFE_SAMPLE_KEYWORDS)
        ):
            phrase_counts[stripped] += 1

    catchphrases = [p for p, _ in phrase_counts.most_common(6)]
    if not catchphrases:
        catchphrases = ["行", "好", "知道"]

    # Group consecutive same-speaker bursts and extract clean other -> self few-shot pairs
    bursts: list[tuple[bool, list[str]]] = []
    for turn in turns:
        if bursts and bursts[-1][0] == turn.is_self:
            bursts[-1][1].append(turn.content)
        else:
            bursts.append((turn.is_self, [turn.content]))

    pairs: list[dict[str, str]] = []
    for idx in range(len(bursts) - 1):
        u_is_self, u_lines = bursts[idx]
        a_is_self, a_lines = bursts[idx + 1]
        if not u_is_self and a_is_self:
            u_text = _clean_burst_texts(u_lines, is_self=False)
            a_text = _clean_burst_texts(a_lines, is_self=True)
            if u_text and a_text:
                pairs.append({"user": u_text, "assistant": a_text})

    clean_pairs = [
        p
        for p in pairs
        if "[手机号]" not in p["user"]
        and "[银行卡号]" not in p["user"]
        and "[身份证号]" not in p["user"]
    ]
    selected_pairs = (clean_pairs if len(clean_pairs) >= 3 else pairs)[:8]
    if len(selected_pairs) < 3:
        for fallback_u, fallback_a in _fallback_shots_for(contact, relationship):
            if len(selected_pairs) >= 3:
                break
            selected_pairs.append({"user": fallback_u, "assistant": fallback_a})

    rel_prefix = f"（{relationship}）" if relationship else ""
    return {
        "contact": contact,
        "distilled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_message_count": len(turns),
        "avg_length": avg_len,
        "punctuation_habits": punctuation_habits,
        "catchphrases": catchphrases,
        "tone_notes": f"与「{contact}」{rel_prefix}聊天保持日常口语简短风格，平均{avg_len}字左右，少用标点",
        "few_shots": selected_pairs,
    }


def distill_profile(
    input_path: Path,
    contact: str,
    output_path: Path | None = None,
    llm_cfg: LLMConfig | None = None,
    self_names: Iterable[str] | None = None,
    relationship: str = "",
    notes: str = "",
) -> Path:
    """Distill and persist a privacy-redacted YAML style card for one contact."""
    turns = parse_chat_export(input_path, contact=contact, self_names=self_names)
    profile = _analyze_style_offline(turns, contact=contact, relationship=relationship)

    if llm_cfg and not llm_cfg.is_mock:
        try:
            from openai import OpenAI

            clean_sample_turns = [
                t
                for t in turns
                if not _is_pure_media_stub(t.content)
                and not _URL_SHARE_RE.search(t.content)
                and not any(bad in t.content for bad in _UNSAFE_SAMPLE_KEYWORDS)
                and not _TRIVIAL_NUMERIC_PING_RE.match(t.content.strip())
            ]
            sample_source = clean_sample_turns[:40] if clean_sample_turns else turns[:40]
            sample_lines = "\n".join(
                f"{'我' if t.is_self else contact}: {t.content}" for t in sample_source
            )
            rel_hint = f"关系：{relationship}。" if relationship else ""
            notes_hint = f"备注：{notes}。" if notes else ""
            kwargs: dict[str, Any] = {"api_key": llm_cfg.api_key}
            if llm_cfg.base_url:
                kwargs["base_url"] = llm_cfg.base_url
            client = OpenAI(**kwargs)
            resp = client.chat.completions.create(
                model=llm_cfg.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是微信聊天风格分析器。请根据脱敏后的真实对话样本与联系人关系，"
                            "总结一句简短准确的「我:」（机主本人）说话语气备注(tone_notes)，"
                            "以及最多5个仅从「我:」回复中提炼的常用短表达/口癖(catchphrases，绝不要提取对方的话，也不要数字测试符或[图片]等标签)。"
                            "仅输出合法JSON: {\"tone_notes\": \"...\", \"catchphrases\": [...]}"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"对象：{contact}。{rel_hint}{notes_hint}\n聊天样本：\n{sample_lines}",
                    },
                ],
                max_tokens=256,
            )
            raw = (resp.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                extra = json.loads(match.group(0))
                if extra.get("tone_notes"):
                    profile["tone_notes"] = redact_sensitive_text(str(extra["tone_notes"]))
                if isinstance(extra.get("catchphrases"), list):
                    valid_phrases = [
                        str(x).strip()
                        for x in extra["catchphrases"]
                        if str(x).strip()
                        and "[" not in str(x)
                        and not _TRIVIAL_NUMERIC_PING_RE.match(str(x).strip())
                    ]
                    if valid_phrases:
                        profile["catchphrases"] = valid_phrases[:6]
        except Exception:
            # Deterministic offline profile already computed; ignore optional LLM failure
            pass

    target = output_path or (PROJECT_ROOT / "data" / "profiles" / f"{contact}.yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(profile, fh, allow_unicode=True, sort_keys=False)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distill WeChat contact style YAML.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "sample_friend.txt",
        help="Input .txt or .jsonl chat export path.",
    )
    parser.add_argument(
        "--contact",
        type=str,
        default="阿哲",
        help="Target contact remark name.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output YAML path (defaults to data/profiles/{contact}.yaml).",
    )
    parser.add_argument(
        "--self-name",
        action="append",
        default=[],
        help="Your own WeChat nickname(s) in exports (repeatable, e.g. --self-name '你的微信昵称').",
    )
    parser.add_argument(
        "--relationship",
        type=str,
        default="",
        help="Optional relationship label (defaults to contacts.yaml entry if present).",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    contact_cfg = cfg.contacts.get(args.contact)
    self_names = list(cfg.wechat.self_names) + list(args.self_name or ())
    relationship = args.relationship.strip() or (contact_cfg.relationship if contact_cfg else "")
    notes = contact_cfg.notes if contact_cfg else ""
    out_path = distill_profile(
        input_path=args.input,
        contact=args.contact,
        output_path=args.output,
        llm_cfg=cfg.llm,
        self_names=self_names,
        relationship=relationship,
        notes=notes,
    )
    print(f"风格卡已生成: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
