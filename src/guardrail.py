"""Dual-layer safety guardrails: self-filter, L1 hard rules, rate limit, and handoff."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from src.config import GuardrailConfig, RateLimitConfig
from src.db import Database
from src.notifier import Notifier

DEFAULT_MY_NAMES = frozenset({"我", "本人(MySelf)", "Myself", "Me", "self"})
_PUNCT_STRIP_PATTERN = re.compile(r"[\s。，,！!？?~～.…]+")
_TRANSFER_AMOUNT_PATTERN = re.compile(r"(?:转我|借我|打给我|转给|借点)\s*\d*")
_PURE_VOICE_RE = re.compile(r'^\[语音\](?:\s*\d+\s*["”秒s]*)?$')
_SPECIAL_HANDOFF_PHRASES = (
    "未接语音通话",
    "语音通话已取消",
    "未接视频通话",
    "视频通话已取消",
    "语音通话",
    "视频通话",
    "[文件]",
    "[位置]",
    "[视频号]",
)


@dataclass(frozen=True)
class L1CheckResult:
    blocked: bool
    reason: str = ""
    matched_rule: str = ""


@dataclass(frozen=True)
class SpecialRouteResult:
    matched: bool
    action: str = ""
    reason: str = ""
    rule: str = ""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    reason: str = ""


def is_self_message(
    sender: str,
    my_names: set[str] | frozenset[str] = DEFAULT_MY_NAMES,
    is_self: bool = False,
) -> bool:
    """Return True if a message was sent by ourselves to prevent self-reply loops."""
    if is_self:
        return True
    cleaned = (sender or "").strip()
    return cleaned in my_names


def check_l1(text: str, msg_type: str, cfg: GuardrailConfig) -> L1CheckResult:
    """Evaluate L1 hard blocking rules before invoking any LLM."""
    cleaned_type = (msg_type or "").strip()
    if cleaned_type in cfg.l1_sensitive_types:
        return L1CheckResult(
            blocked=True,
            reason=f"L1命中敏感消息类型: {cleaned_type}",
            matched_rule=f"type:{cleaned_type}",
        )

    raw_text = text or ""
    for tag in cfg.l1_sensitive_tags:
        if tag and tag in raw_text:
            return L1CheckResult(
                blocked=True,
                reason=f"L1命中敏感标签: {tag}",
                matched_rule=f"tag:{tag}",
            )

    for kw in cfg.l1_sensitive_keywords:
        if kw and kw in raw_text:
            return L1CheckResult(
                blocked=True,
                reason=f"L1命中敏感词: {kw}",
                matched_rule=f"keyword:{kw}",
            )

    if _TRANSFER_AMOUNT_PATTERN.search(raw_text):
        return L1CheckResult(
            blocked=True,
            reason="L1命中资金索取句式",
            matched_rule="pattern:transfer_amount",
        )

    return L1CheckResult(blocked=False)


def check_special_message(
    text: str,
    msg_type: str,
    cfg: GuardrailConfig,
    contact_voice_policy: str = "",
) -> SpecialRouteResult:
    """Route special non-plain-text messages (calls, files, location, channels, pure voice)."""
    cleaned_type = (msg_type or "").strip()
    raw_text = (text or "").strip()

    if cleaned_type and cleaned_type in cfg.special_handoff_types:
        return SpecialRouteResult(
            matched=True,
            action="handoff",
            reason=f"收到特殊消息类型({cleaned_type})，默认转人工处理",
            rule=f"special_type:{cleaned_type}",
        )

    for tag in cfg.special_handoff_tags:
        if tag and tag in raw_text:
            return SpecialRouteResult(
                matched=True,
                action="handoff",
                reason=f"收到特殊消息标识({tag})，默认转人工处理",
                rule=f"special_tag:{tag}",
            )

    for phrase in _SPECIAL_HANDOFF_PHRASES:
        if phrase in raw_text:
            return SpecialRouteResult(
                matched=True,
                action="handoff",
                reason=f"收到特殊消息({phrase})，默认转人工处理",
                rule=f"special_phrase:{phrase}",
            )

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    is_pure_voice = cleaned_type == "语音" or (
        bool(lines) and all(_PURE_VOICE_RE.match(line) for line in lines)
    )
    if is_pure_voice:
        effective_policy = (
            contact_voice_policy or cfg.voice_policy or "ask_followup"
        ).strip().lower()
        if effective_policy == "handoff":
            return SpecialRouteResult(
                matched=True,
                action="handoff",
                reason="收到纯语音消息，按联系人策略转人工",
                rule="voice:handoff",
            )
        return SpecialRouteResult(
            matched=True,
            action="ask_followup",
            reason="收到纯语音消息且无法转文字，不脑补并极简追问",
            rule="voice:ask_followup",
        )

    return SpecialRouteResult(matched=False)


def is_natural_end_phrase(text: str, cfg: GuardrailConfig) -> bool:
    """Recognize standalone acknowledgements/closings such as '好嘞', '收到', '[OK]'."""
    raw = (text or "").strip()
    if not raw or "?" in raw or "？" in raw:
        return False

    lowered_raw = raw.lower()
    normalized = _PUNCT_STRIP_PATTERN.sub("", lowered_raw)
    candidates = {p.strip().lower() for p in cfg.end_phrases if p.strip()}
    normalized_candidates = {_PUNCT_STRIP_PATTERN.sub("", c) for c in candidates}
    return lowered_raw in candidates or normalized in normalized_candidates


def check_rate_limit(
    db: Database,
    contact: str,
    cfg: RateLimitConfig,
    now: float | None = None,
) -> RateLimitResult:
    """Enforce per-contact hourly reply cap and cooldown interval."""
    ts = time.time() if now is None else now
    recent_count = db.count_recent_replies(contact, window_seconds=3600.0, now=ts)
    if recent_count >= cfg.max_replies_per_hour:
        return RateLimitResult(
            allowed=False,
            reason=f"触发小时限流({recent_count}/{cfg.max_replies_per_hour})",
        )

    last_ts = db.get_last_reply_time(contact)
    if last_ts is not None:
        elapsed = ts - last_ts
        if elapsed < cfg.cooldown_seconds:
            return RateLimitResult(
                allowed=False,
                reason=f"触发冷却限制({elapsed:.1f}s < {cfg.cooldown_seconds:.1f}s)",
            )

    return RateLimitResult(allowed=True)


def trigger_handoff(
    db: Database,
    notifier: Notifier | None,
    contact: str,
    layer: str,
    reason: str,
    snippet: str,
    now: float | None = None,
) -> int:
    """Silently pause contact auto-reply, queue handoff item, and fire desktop alert."""
    db.pause_contact(contact, reason=f"[{layer}] {reason}")
    queue_id = db.enqueue_handoff(contact, layer=layer, reason=reason, snippet=snippet, now=now)
    if notifier is not None:
        notifier.notify_handoff(contact=contact, layer=layer, reason=reason, snippet=snippet)
    return queue_id
