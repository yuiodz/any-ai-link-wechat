"""Privacy redaction helpers shared across style distillation, memory, and guardrails."""

from __future__ import annotations

import re

# 11-digit mainland mobile numbers, optionally grouped by space or hyphen
_MOBILE_PATTERN = re.compile(
    r"(?<!\d)1[3-9]\d(?:[-\s]?\d{4}){2}(?!\d)"
)

# 18-digit Chinese ID card (or 15-digit legacy ID)
_ID_CARD_PATTERN = re.compile(
    r"(?<!\d)(?:[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]|[1-9]\d{5}\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3})(?!\d)"
)

# Bank card numbers: 16 to 19 digits, optionally grouped by spaces or hyphens
_BANK_CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d{4}[-\s]?){3,4}\d{1,4}(?!\d)"
)

# Concrete monetary amounts (with explicit currency symbol or unit, or transfer verb prefix)
_AMOUNT_PATTERN = re.compile(
    r"(?:"
    r"[￥¥$]\s*\d+(?:\.\d{1,2})?"
    r"|\d+(?:\.\d{1,2})?\s*(?:块钱|元|块|万|RMB|rmb|USD|usd)"
    r"|(?<=转我)\d+(?:\.\d{1,2})?"
    r"|(?<=借我)\d+(?:\.\d{1,2})?"
    r"|(?<=打钱)\d+(?:\.\d{1,2})?"
    r")"
)


def _replace_bank_card(match: re.Match[str]) -> str:
    """Replace candidate digit sequences only when digit count is 16-19."""
    digits = re.sub(r"[-\s]", "", match.group(0))
    if 16 <= len(digits) <= 19:
        return "[银行卡号]"
    return match.group(0)


def redact_sensitive_text(text: str) -> str:
    """Redact phone numbers, ID card numbers, bank card numbers, and monetary amounts."""
    if not text:
        return text
    cleaned = _ID_CARD_PATTERN.sub("[身份证号]", text)
    cleaned = _BANK_CARD_PATTERN.sub(_replace_bank_card, cleaned)
    cleaned = _MOBILE_PATTERN.sub("[手机号]", cleaned)
    cleaned = _AMOUNT_PATTERN.sub("[金额]", cleaned)
    return cleaned
