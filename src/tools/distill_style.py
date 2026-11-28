"""Distill per-contact chat style profile YAML from WeChat multi-select .txt or .jsonl logs."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.config import LLMConfig, PROJECT_ROOT, load_config
from src.privacy import redact_sensitive_text

# Format 1: "阿哲 2026/11/18 19:12" or "阿哲 2026-11-18 19:12:30" or "阿哲 19:12"
_HEADER_LINE_RE = re.compile(
    r"^(?P<sender>.+?)\s+(?P<ts>(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}\s+)?\d{1,2}:\d{2}(?::\d{2})?)$"
)
# Format 2: "[2026-11-18 19:12] 阿哲: 消息"
_BRACKET_LINE_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\]\s*(?P<sender>[^:：]+)[:：]\s*(?P<content>.*)$"
)
# Format 3: "阿哲: 消息"
_COLON_LINE_RE = re.compile(r"^(?P<sender>[^:：\s][^:：]{0,24})[:：]\s+(?P<content>.+)$")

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


def parse_chat_export(
    file_path: Path,
    contact: str,
    self_names: set[str] | frozenset[str] = _SELF_ALIASES,
) -> list[ParsedTurn]:
    """Parse WeChat multi-select copy plain text (.txt) or JSONL (.jsonl) with PII redaction."""
    raw_text = Path(file_path).read_text(encoding="utf-8")
    if Path(file_path).suffix.lower() == ".jsonl":
        return _parse_jsonl(raw_text, contact=contact, self_names=self_names)
    return _parse_plain_text(raw_text, contact=contact, self_names=self_names)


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
        cleaned = redact_sensitive_text(content)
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
            cleaned = redact_sensitive_text(joined)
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

    for line in lines:
        stripped = line.strip()
        if not stripped:
            _flush()
            continue

        header_m = _HEADER_LINE_RE.match(stripped)
        if header_m:
            _flush()
            current_sender = header_m.group("sender").strip()
            current_ts = header_m.group("ts").strip()
            continue

        bracket_m = _BRACKET_LINE_RE.match(stripped)
        if bracket_m:
            _flush()
            sender = bracket_m.group("sender").strip()
            ts = bracket_m.group("ts").strip()
            cleaned = redact_sensitive_text(bracket_m.group("content").strip())
            if cleaned:
                turns.append(
                    ParsedTurn(
                        sender=sender,
                        content=cleaned,
                        timestamp=ts,
                        is_self=_is_self_sender(sender, self_names),
                    )
                )
            continue

        if current_sender is not None:
            buffer.append(stripped)
            continue

        colon_m = _COLON_LINE_RE.match(stripped)
        if colon_m:
            sender = colon_m.group("sender").strip()
            cleaned = redact_sensitive_text(colon_m.group("content").strip())
            if cleaned:
                turns.append(
                    ParsedTurn(
                        sender=sender,
                        content=cleaned,
                        timestamp="",
                        is_self=_is_self_sender(sender, self_names),
                    )
                )

    _flush()
    return turns


def _analyze_style_offline(turns: list[ParsedTurn], contact: str) -> dict[str, Any]:
    """Deterministic rule-based statistical style extractor (used offline or without API key)."""
    my_msgs = [t.content for t in turns if t.is_self]
    target_msgs = my_msgs if my_msgs else [t.content for t in turns]
    if not target_msgs:
        target_msgs = ["行", "笑死", "确实"]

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
        # Also include very short 1-4 char standalone replies as potential catchphrases
        stripped = msg.strip()
        if 1 <= len(stripped) <= 4 and "[" not in stripped:
            phrase_counts[stripped] += 1

    catchphrases = [p for p, _ in phrase_counts.most_common(6)]
    if not catchphrases:
        catchphrases = ["行", "确实", "收到"]

    # Extract 3~8 high-fidelity paired few-shots (contact -> self)
    pairs: list[dict[str, str]] = []
    for i in range(len(turns) - 1):
        u_turn = turns[i]
        a_turn = turns[i + 1]
        if not u_turn.is_self and a_turn.is_self:
            u_text = redact_sensitive_text(u_turn.content)
            a_text = redact_sensitive_text(a_turn.content)
            # Prefer clean conversational pairs without redaction placeholders when possible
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
        for fallback_u, fallback_a in (
            ("晚上吃啥", "随便 点个烧烤？"),
            ("太离谱了哈哈", "笑死 确实"),
            ("明天老地方见", "妥 准时到"),
        ):
            if len(selected_pairs) >= 3:
                break
            selected_pairs.append({"user": fallback_u, "assistant": fallback_a})

    return {
        "contact": contact,
        "distilled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_message_count": len(turns),
        "avg_length": avg_len,
        "punctuation_habits": punctuation_habits,
        "catchphrases": catchphrases,
        "tone_notes": f"与「{contact}」聊天保持熟人极简口语风，平均{avg_len}字左右，少用标点",
        "few_shots": selected_pairs,
    }


def distill_profile(
    input_path: Path,
    contact: str,
    output_path: Path | None = None,
    llm_cfg: LLMConfig | None = None,
) -> Path:
    """Distill and persist a privacy-redacted YAML style card for one contact."""
    turns = parse_chat_export(input_path, contact=contact)
    profile = _analyze_style_offline(turns, contact=contact)

    if llm_cfg and not llm_cfg.is_mock:
        try:
            from openai import OpenAI

            sample_lines = "\n".join(
                f"{'我' if t.is_self else contact}: {t.content}" for t in turns[:40]
            )
            kwargs = {"api_key": llm_cfg.api_key}
            if llm_cfg.base_url:
                kwargs["base_url"] = llm_cfg.base_url
            client = OpenAI(**kwargs)
            resp = client.chat.completions.create(
                model=llm_cfg.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是语言风格分析器，请根据脱敏后的聊天样本，总结一句简短的说话语气备注(tone_notes)和3个常用口癖词(JSON格式: {\"tone_notes\": \"...\", \"catchphrases\": [...]})。",
                    },
                    {"role": "user", "content": sample_lines},
                ],
                max_tokens=150,
            )
            raw = (resp.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                extra = json.loads(match.group(0))
                if extra.get("tone_notes"):
                    profile["tone_notes"] = redact_sensitive_text(str(extra["tone_notes"]))
                if isinstance(extra.get("catchphrases"), list) and extra["catchphrases"]:
                    profile["catchphrases"] = [str(x) for x in extra["catchphrases"][:6]]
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
    args = parser.parse_args(argv)

    cfg = load_config()
    out_path = distill_profile(
        input_path=args.input,
        contact=args.contact,
        output_path=args.output,
        llm_cfg=cfg.llm,
    )
    print(f"风格卡已生成: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
