"""LLM decision client with fault-tolerant JSON repair and offline MockLLM fallback."""

from __future__ import annotations

import ast
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from src.config import GuardrailConfig, LLMConfig
from src.guardrail import is_natural_end_phrase
from src.privacy import redact_sensitive_text
from src.prompt_builder import sanitize_replies

logger = logging.getLogger(__name__)

VALID_ACTIONS = frozenset({"reply", "reply_with_meme", "handoff", "ignore"})
_CODE_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_PURE_VOICE_RE = re.compile(r'^\[语音\](?:\s*\d+\s*["”秒s]*)?$')
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]+")
_MOCK_FACT_HINTS = (
    "约",
    "烧烤",
    "火锅",
    "吃饭",
    "电影",
    "打球",
    "周五",
    "周六",
    "周日",
    "周末",
    "今晚",
    "明天",
    "后天",
    "下周",
    "点半",
    "老地方",
    "不吃",
    "喜欢",
    "讨厌",
    "过敏",
    "游戏",
    "上号",
    "开黑",
    "生日",
    "出差",
    "旅游",
    "搬家",
    "换了",
)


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

    @staticmethod
    def _extract_regen_instruction(user_msg: str) -> str:
        regen_marker = "【机主本次重新生成指引】"
        if regen_marker in user_msg:
            return user_msg.split(regen_marker, 1)[1].strip()
        return ""

    @staticmethod
    def _apply_regen_tone(
        base_replies: list[str],
        casual_replies: list[str],
        short_replies: list[str],
        fallback_replies: list[str],
        base_reason: str,
        regen_instruction: str,
    ) -> tuple[list[str], str]:
        if not regen_instruction:
            return base_replies, base_reason
        if any(k in regen_instruction for k in ("简短", "短点", "精简", "少说", "干脆")):
            return short_replies, f"{base_reason}；已按机主指引({regen_instruction})精简回复"
        if any(k in regen_instruction for k in ("随意", "放松", "口语", "熟一点", "自然", "随便")):
            return casual_replies, f"{base_reason}；已按机主指引({regen_instruction})调整为更随意口语"
        return fallback_replies, f"{base_reason}；已按机主指引({regen_instruction})重新生成"

    def complete(self, messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"] if messages else ""
        # Extract the aggregated incoming section
        marker = "刚刚发来的聚合消息：\n"
        if marker in user_msg:
            incoming = user_msg.split(marker, 1)[1].split("\n\n请严格按", 1)[0].strip()
        else:
            incoming = user_msg.strip()

        regen_instruction = self._extract_regen_instruction(user_msg)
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

        voice_lines = [ln.strip() for ln in incoming.splitlines() if ln.strip()]
        if voice_lines and all(_PURE_VOICE_RE.match(ln) for ln in voice_lines):
            replies, reason = self._apply_regen_tone(
                base_replies=["刚没方便听 打字说"],
                casual_replies=["外面有点吵 打字说呗"],
                short_replies=["打字说"],
                fallback_replies=["现在不方便听语音 打字发我"],
                base_reason="收到纯语音消息，禁止脑补并极简追问",
                regen_instruction=regen_instruction,
            )
            return json.dumps(
                {
                    "action": "reply",
                    "reason": reason,
                    "replies": replies,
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
            replies, reason = self._apply_regen_tone(
                base_replies=["笑死 你哪偷的图"],
                casual_replies=["哈哈哈哈这图太离谱了"],
                short_replies=["笑死"],
                fallback_replies=["这图绝了"],
                base_reason="对方发送梗图占位，结合上下文自然接梗并回表情包",
                regen_instruction=regen_instruction,
            )
            return json.dumps(
                {
                    "action": "reply_with_meme",
                    "reason": reason,
                    "replies": replies,
                    "meme_tag": "笑死",
                },
                ensure_ascii=False,
            )

        if any(k in incoming for k in ("吃啥", "烧烤", "火锅", "约饭", "几点", "老王")):
            replies, reason = self._apply_regen_tone(
                base_replies=["走起啊", "七点半老王那见"],
                casual_replies=["行啊走起", "老王家整点"],
                short_replies=["行 七点半见"],
                fallback_replies=["没问题", "老地方碰头"],
                base_reason="好友约饭场景，合并多条消息后简短口语回复",
                regen_instruction=regen_instruction,
            )
            return json.dumps(
                {
                    "action": "reply",
                    "reason": reason,
                    "replies": replies,
                    "meme_tag": "",
                },
                ensure_ascii=False,
            )

        if any(k in lowered for k in ("游戏", "上号", "开黑")):
            replies, reason = self._apply_regen_tone(
                base_replies=["等我五分钟", "这就上号"],
                casual_replies=["等我两分钟 马上开"],
                short_replies=["马上上号"],
                fallback_replies=["稍等我开个机", "马上进组"],
                base_reason="好友约打游戏，简短回应",
                regen_instruction=regen_instruction,
            )
            return json.dumps(
                {
                    "action": "reply",
                    "reason": reason,
                    "replies": replies,
                    "meme_tag": "",
                },
                ensure_ascii=False,
            )

        replies, reason = self._apply_regen_tone(
            base_replies=["确实", "哈哈哈哈"],
            casual_replies=["哈哈确实", "整挺好"],
            short_replies=["妥"],
            fallback_replies=["收到", "没毛病"],
            base_reason="日常闲聊，保持极简口语风格",
            regen_instruction=regen_instruction,
        )
        return json.dumps(
            {
                "action": "reply",
                "reason": reason,
                "replies": replies,
                "meme_tag": "",
            },
            ensure_ascii=False,
        )

    def extract_facts(
        self, contact: str, redacted_turns: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Deterministic offline fact extraction from redacted dialogue turns."""
        default_date = datetime.now().strftime("%Y-%m-%d")
        extracted: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()

        for turn in redacted_turns:
            text = redact_sensitive_text(str(turn.get("content", "")).strip())
            if len(text) < 4:
                continue
            if not any(hint in text for hint in _MOCK_FACT_HINTS):
                continue

            turn_time = str(turn.get("msg_time", ""))
            date_match = re.search(r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})", turn_time)
            card_date = date_match.group(1).replace("/", "-") if date_match else default_date
            speaker = "我" if turn.get("direction") == "out" else contact
            fact_text = f"[{card_date}] {speaker}提到: {text[:48]}"
            if (card_date, fact_text) in seen:
                continue
            seen.add((card_date, fact_text))

            tokens = _TOKEN_RE.findall(text)
            kw_list: list[str] = []
            kw_seen: set[str] = set()
            for tok in tokens:
                if tok not in kw_seen:
                    kw_seen.add(tok)
                    kw_list.append(tok)

            extracted.append(
                {
                    "date_str": card_date,
                    "fact_text": fact_text,
                    "keywords": " ".join(kw_list),
                }
            )
        return extracted


def _extract_json_array_or_object(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    if arr_start == -1 and obj_start == -1:
        return cleaned
    if arr_start != -1 and (obj_start == -1 or arr_start < obj_start):
        start, open_ch, close_ch = arr_start, "[", "]"
    else:
        start, open_ch, close_ch = obj_start, "{", "}"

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
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]
    return cleaned[start:]


def _parse_extracted_facts(raw_text: str) -> list[dict[str, str]]:
    if not raw_text or not raw_text.strip():
        return []
    candidate = _extract_json_array_or_object(raw_text)
    candidate_no_trailing = _TRAILING_COMMA_RE.sub(r"\1", candidate)

    parsed: object = None
    for attempt in (candidate, candidate_no_trailing):
        try:
            parsed = json.loads(attempt)
            break
        except json.JSONDecodeError:
            pass
    if parsed is None:
        return []

    items: list[Any]
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("facts"), list):
            items = parsed["facts"]
        elif "fact_text" in parsed:
            items = [parsed]
        else:
            return []
    else:
        return []

    default_date = datetime.now().strftime("%Y-%m-%d")
    results: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_fact = redact_sensitive_text(str(item.get("fact_text", "")).strip())
        if not raw_fact:
            continue
        date_str = str(item.get("date_str") or "").strip().replace("/", "-") or default_date
        keywords = redact_sensitive_text(str(item.get("keywords") or "").strip())
        results.append(
            {
                "date_str": date_str,
                "fact_text": raw_fact,
                "keywords": keywords,
            }
        )
    return results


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

        kwargs: dict[str, Any] = {
            "api_key": self.llm_cfg.api_key,
            "timeout": 30.0,
        }
        if self.llm_cfg.base_url:
            kwargs["base_url"] = self.llm_cfg.base_url
        client = OpenAI(**kwargs)
        resp = client.chat.completions.create(
            model=self.llm_cfg.model,
            messages=messages,
            temperature=0.6,
            max_tokens=1024,
        )
        return resp.choices[0].message.content or ""

    def extract_facts(
        self, contact: str, redacted_turns: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Extract concise dated facts from redacted turns (offline deterministic when is_mock)."""
        if not redacted_turns:
            return []

        safe_turns: list[dict[str, Any]] = []
        for turn in redacted_turns:
            cleaned = redact_sensitive_text(str(turn.get("content", "")).strip())
            if not cleaned:
                continue
            item = dict(turn)
            item["content"] = cleaned
            if "sender" in item:
                item["sender"] = redact_sensitive_text(str(item["sender"]))
            safe_turns.append(item)

        if not safe_turns:
            return []

        if self.llm_cfg.is_mock:
            return self.mock.extract_facts(contact, safe_turns)

        lines: list[str] = []
        for turn in safe_turns:
            speaker = "我" if turn.get("direction") == "out" else contact
            msg_time = str(turn.get("msg_time", "")).strip()
            prefix = f"[{msg_time}] " if msg_time else ""
            lines.append(f"{prefix}{speaker}: {turn['content']}")

        today_str = datetime.now().strftime("%Y-%m-%d")
        messages = [
            {
                "role": "system",
                "content": (
                    f"你是记忆整理助手，请从机主与好友「{contact}」的已脱敏对话中提炼客观、可复用的长期事实"
                    "（如约定时间地点、饮食偏好、计划安排）。忽略寒暄废话，严禁输出手机号/身份证号/银行卡号/金额等敏感信息。"
                    "必须且仅输出 JSON 数组，每项包含 date_str (YYYY-MM-DD)、fact_text、keywords 三个字段；"
                    "若无可提炼事实，输出 []。"
                ),
            },
            {
                "role": "user",
                "content": f"参考日期: {today_str}\n对话内容:\n" + "\n".join(lines),
            },
        ]
        try:
            raw = self._call_remote(messages)
        except Exception as exc:
            logger.warning("Remote fact extraction failed for %s: %s", contact, exc)
            return []
        return _parse_extracted_facts(raw)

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
