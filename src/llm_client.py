"""LLM decision client with fault-tolerant JSON repair and offline MockLLM fallback."""

from __future__ import annotations

import ast
import json
import logging
import re
from dataclasses import dataclass, field

from src.config import LLMConfig
from src.guardrail import is_natural_end_phrase
from src.config import GuardrailConfig
from src.prompt_builder import sanitize_replies

logger = logging.getLogger(__name__)

VALID_ACTIONS = frozenset({"reply", "reply_with_meme", "handoff", "ignore"})
_CODE_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class MalformedDecisionError(ValueError):
    """Raised when raw LLM text cannot be repaired into a valid decision JSON."""


@dataclass(frozen=True)
class LLMDecision:
    action: str
    reason: str
    replies: list[str] = field(default_factory=list)
    meme_tag: str = ""
    raw_text: str = ""


def _extract_json_substring(text: str) -> str:
    """Strip markdown code blocks and extract the outermost balanced JSON object."""
    cleaned = text.strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        return cleaned

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]
    return cleaned[start:]


def parse_llm_decision(raw_text: str, max_sentences: int = 3) -> LLMDecision:
    """Parse and repair LLM output into strict LLMDecision."""
    if not raw_text or not raw_text.strip():
        raise MalformedDecisionError("Empty LLM response")

    candidate = _extract_json_substring(raw_text)
    candidate_no_trailing = _TRAILING_COMMA_RE.sub(r"\1", candidate)

    parsed: object = None
    for attempt_text in (candidate, candidate_no_trailing):
        try:
            parsed = json.loads(attempt_text)
            break
        except json.JSONDecodeError:
            pass

    if parsed is None:
        # Fallback for Python-style single-quoted dict output
        try:
            parsed = ast.literal_eval(candidate_no_trailing)
        except Exception as exc:
            raise MalformedDecisionError(f"Cannot parse JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise MalformedDecisionError(f"Expected JSON object, got {type(parsed).__name__}")

    action = str(parsed.get("action", "")).strip().lower()
    if action not in VALID_ACTIONS:
        raise MalformedDecisionError(f"Invalid action: {action!r}")

    reason = str(parsed.get("reason", "")).strip() or "模型决策"
    raw_replies = parsed.get("replies", [])
    if isinstance(raw_replies, str):
        raw_replies = [raw_replies] if raw_replies.strip() else []
    elif not isinstance(raw_replies, list):
        raw_replies = []

    replies = sanitize_replies(raw_replies, max_sentences=max_sentences)
    meme_tag = str(parsed.get("meme_tag") or "").strip()

    if action in {"handoff", "ignore"}:
        replies = []
        meme_tag = ""

    return LLMDecision(
        action=action,
        reason=reason,
        replies=replies,
        meme_tag=meme_tag,
        raw_text=raw_text,
    )


class MockLLMClient:
    """Deterministic offline LLM simulator covering all required conversation flows."""

    def __init__(self, guardrail_cfg: GuardrailConfig | None = None) -> None:
        self.guardrail_cfg = guardrail_cfg or GuardrailConfig(
            end_phrases=("好", "好的", "好嘞", "嗯", "嗯嗯", "收到", "ok", "[ok]")
        )

    def complete(self, messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"] if messages else ""
        # Extract the aggregated incoming section
        marker = "刚刚发来的聚合消息：\n"
        if marker in user_msg:
            incoming = user_msg.split(marker, 1)[1].split("\n\n请严格按", 1)[0].strip()
        else:
            incoming = user_msg.strip()

        lowered = incoming.lower()

        # L2 handoff triggers: anger/conflict, schedule promises, unknown private facts, money
        anger_words = ("生气", "滚", "烦死了", "吵架", "别跟我说话", "拉黑", "有病", "不想理你")
        private_fact_words = ("身份证号", "银行卡号", "住哪", "密码是多少", "家庭住址", "工资多少")
        schedule_promise_words = ("下个月", "签合同", "担保", "帮我垫", "借车")
        finance_words = ("转我", "借钱", "急用钱", "借我", "报销", "预算", "报价", "打款")

        if any(w in incoming for w in anger_words):
            return json.dumps(
                {
                    "action": "handoff",
                    "reason": "检测到对方情绪激动/争吵倾向，需真人介入",
                    "replies": [],
                    "meme_tag": "",
                },
                ensure_ascii=False,
            )
        if any(w in incoming for w in finance_words + schedule_promise_words + private_fact_words):
            return json.dumps(
                {
                    "action": "handoff",
                    "reason": "涉及资金/重要承诺或未知私人事实，触发L2转人工",
                    "replies": [],
                    "meme_tag": "",
                },
                ensure_ascii=False,
            )

        if is_natural_end_phrase(incoming, self.guardrail_cfg):
            return json.dumps(
                {
                    "action": "ignore",
                    "reason": "识别到自然结束语，停止回复以免尬聊",
                    "replies": [],
                    "meme_tag": "",
                },
                ensure_ascii=False,
            )

        if "[对方发了一张" in incoming:
            return json.dumps(
                {
                    "action": "reply_with_meme",
                    "reason": "对方发送梗图占位，结合上下文自然接梗并回表情包",
                    "replies": ["笑死 你哪偷的图"],
                    "meme_tag": "笑死",
                },
                ensure_ascii=False,
            )

        if any(k in incoming for k in ("吃啥", "烧烤", "火锅", "约饭", "几点", "老王")):
            return json.dumps(
                {
                    "action": "reply",
                    "reason": "好友约饭场景，合并多条消息后简短口语回复",
                    "replies": ["走起啊", "七点半老王那见"],
                    "meme_tag": "",
                },
                ensure_ascii=False,
            )

        if any(k in lowered for k in ("游戏", "上号", "开黑")):
            return json.dumps(
                {
                    "action": "reply",
                    "reason": "好友约打游戏，简短回应",
                    "replies": ["等我五分钟", "这就上号"],
                    "meme_tag": "",
                },
                ensure_ascii=False,
            )

        return json.dumps(
            {
                "action": "reply",
                "reason": "日常闲聊，保持极简口语风格",
                "replies": ["确实", "哈哈哈哈"],
                "meme_tag": "",
            },
            ensure_ascii=False,
        )


class LLMClient:
    """OpenAI-compatible decision router with automatic Mock LLM fallback and JSON retry."""

    def __init__(
        self,
        llm_cfg: LLMConfig,
        guardrail_cfg: GuardrailConfig | None = None,
        max_sentences: int = 3,
    ) -> None:
        self.llm_cfg = llm_cfg
        self.max_sentences = max_sentences
        self.mock = MockLLMClient(guardrail_cfg=guardrail_cfg)

    def _call_remote(self, messages: list[dict[str, str]]) -> str:
        from openai import OpenAI

        kwargs = {"api_key": self.llm_cfg.api_key}
        if self.llm_cfg.base_url:
            kwargs["base_url"] = self.llm_cfg.base_url
        client = OpenAI(**kwargs)
        resp = client.chat.completions.create(
            model=self.llm_cfg.model,
            messages=messages,
            temperature=0.6,
            max_tokens=256,
        )
        return resp.choices[0].message.content or ""

    def decide(self, messages: list[dict[str, str]]) -> LLMDecision:
        """Query LLM (or MockLLM) and parse strict JSON decision with automatic repair retry."""
        if self.llm_cfg.is_mock:
            raw = self.mock.complete(messages)
            return parse_llm_decision(raw, max_sentences=self.max_sentences)

        working_messages = list(messages)
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                raw = self._call_remote(working_messages)
                return parse_llm_decision(raw, max_sentences=self.max_sentences)
            except MalformedDecisionError as exc:
                last_error = exc
                logger.warning("Malformed LLM JSON on attempt %d: %s", attempt + 1, exc)
                working_messages.append(
                    {
                        "role": "user",
                        "content": "你刚才的输出不是合法 JSON。请只输出严格 JSON 对象：{\"action\":...,\"reason\":...,\"replies\":[...],\"meme_tag\": \"\"}",
                    }
                )
            except Exception as exc:
                last_error = exc
                logger.error("Remote LLM call failed (%s); falling back to handoff.", exc)
                break

        return LLMDecision(
            action="handoff",
            reason=f"模型决策异常({last_error})，安全转人工",
            replies=[],
            meme_tag="",
        )
