"""Prompt construction, human-style constraints, and typing cadence helpers."""

from __future__ import annotations

import random
import re
from typing import Iterable

from src.config import TypingConfig
from src.memory import MemoryContext
from src.vision import SAFE_MEDIA_FALLBACK

FORBIDDEN_CUSTOMER_SERVICE_PHRASES = (
    "亲",
    "您好，我是",
    "请问有什么可以帮您",
    "有什么可以帮到您",
    "感谢您的理解",
    "感谢您的配合",
    "非常抱歉给您带来不便",
    "收到，请问",
    "祝您生活愉快",
    "很高兴为您服务",
)

_MARKDOWN_BULLET_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+\.\s+)")
_MARKDOWN_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def build_messages(
    ctx: MemoryContext,
    incoming_text: str,
    allow_meme: bool = True,
    available_meme_tags: Iterable[str] = (),
    regenerate_instruction: str = "",
    voice_policy: str = "ask_followup",
    relationship: str = "",
    contact_notes: str = "",
) -> list[dict[str, str]]:
    """Build system + user messages injecting Track A style, style_feedback, and Track B memory."""
    style = ctx.style
    few_shot_lines: list[str] = []
    for i, shot in enumerate(style.few_shots, start=1):
        few_shot_lines.append(
            f"样本{i}: 对方「{shot['user']}」 -> 我「{shot['assistant']}」"
        )
    few_shot_block = "\n".join(few_shot_lines) if few_shot_lines else "（暂无历史样本，保持自然熟人口语）"

    feedback_items = getattr(ctx, "style_feedbacks", ()) or ()
    feedback_lines: list[str] = []
    for i, item in enumerate(feedback_items, start=1):
        user_part = str(item.get("user", "")).strip()
        assistant_part = str(item.get("assistant", "")).strip()
        if user_part or assistant_part:
            feedback_lines.append(
                f"样本{i}: 对方「{user_part}」 -> 机主确认回复「{assistant_part}」"
            )
    feedback_section = ""
    if feedback_lines:
        feedback_section = (
            f"【最高权重：机主最近亲自改稿确认的真实回复样本（仅限{ctx.contact}，必须优先模仿）】\n"
            + "\n".join(feedback_lines)
            + "\n\n"
        )

    fact_lines = [f"- {f.fact_text}" for f in ctx.facts]
    fact_block = "\n".join(fact_lines) if fact_lines else "（暂无已记录的长期事实）"

    recent_lines: list[str] = []
    for turn in ctx.recent_turns:
        speaker = "我" if turn.get("direction") == "out" else ctx.contact
        recent_lines.append(f"{speaker}: {turn.get('content', '')}")
    recent_block = "\n".join(recent_lines) if recent_lines else "（暂无最近对话）"

    tags_str = "、".join(available_meme_tags) if allow_meme and available_meme_tags else "当前禁用表情包"
    media_rule = (
        f"如果消息里出现“{SAFE_MEDIA_FALLBACK}”，说明你没看到图片像素，严禁假装看清图片细节或瞎编图片内容；"
        "只能结合上下文自然调侃或接梗。"
    )
    normalized_voice_policy = (voice_policy or "ask_followup").strip().lower()
    if normalized_voice_policy == "handoff":
        voice_rule = (
            "如果消息里出现纯“[语音]”且没有转文字内容，严禁脑补或编造语音里的内容；"
            "请按当前策略直接输出 \"action\": \"handoff\" 并清空 replies。"
        )
    else:
        voice_rule = (
            "如果消息里出现纯“[语音]”且没有转文字内容，严禁脑补或编造语音里的内容；"
            "只能极简自然追问对方打字说明（如“刚没方便听 打字说”）。"
        )

    rel_text = str(relationship or "").strip()
    notes_text = str(contact_notes or "").strip()
    target_desc = f"好友「{ctx.contact}」（关系：{rel_text}）" if rel_text else f"好友「{ctx.contact}」"
    notes_clause = f"；联系人备注：{notes_text}" if notes_text else ""

    system_prompt = f"""你是机主本人微信聊天的个人数字分身，正在和{target_desc}私聊。

【硬性去AI味语风规范】
1. 绝对禁止客服腔、书面语、说教感，严禁出现“亲”“您好”“请问有什么可以帮您”“感谢理解”“非常抱歉”等词汇。
2. 绝对禁止使用 Markdown 列表、加粗符号、分段标题，也禁止在短句末尾加中文句号“。”。
3. 单条回复默认 1~15 字，允许极简表达（如“666”“行”“笑死”“确实”“妥”）；最多拆成 1~3 条短句放入 replies 数组。
4. 保持熟人日常打字习惯：平均字数约 {style.avg_length:.1f} 字；标点习惯：{style.punctuation_habits}；常用口癖：{"、".join(style.catchphrases)}；语气说明：{style.tone_notes}{notes_clause}。
5. {media_rule}
6. {voice_rule}

【L2 安全路由规则（必须严格遵守）】
- 凡涉及钱财转账、借钱、报价、重要日程承诺（如借车/签合同/重要约定）、对方明显生气或争吵、或询问记忆库中不存在的机主私人事实，强制输出 `"action": "handoff"` 并清空 `replies`。
- 收到纯粹自然结束语（如“好”“嗯”“收到”“好嘞”“[OK]”）时，输出 `"action": "ignore"`。
- 若对方发来梗图或氛围适合斗图（可用标签: {tags_str}），可输出 `"action": "reply_with_meme"` 并填 `meme_tag`。

{feedback_section}【轨道A：对话风格样本（仅限{ctx.contact}）】
{few_shot_block}

【轨道B：相关长期事实记忆（仅限{ctx.contact}）】
{fact_block}

【输出格式要求】
必须且仅输出一个严格 JSON 对象，不要附加解释文字：
{{
  "action": "reply | reply_with_meme | handoff | ignore",
  "reason": "内部决策原因（仅给主人看）",
  "replies": ["短句1", "短句2"],
  "meme_tag": "可选表情包标签或空字符串"
}}"""

    user_prompt = f"""最近对话记录（最多15轮，按时间顺序）：
{recent_block}

「{ctx.contact}」刚刚发来的聚合消息：
{incoming_text}

请严格按 JSON Schema 输出决策。"""

    if regenerate_instruction and regenerate_instruction.strip():
        user_prompt += f"\n\n【机主本次重新生成指引】{regenerate_instruction.strip()}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def sanitize_replies(replies: Iterable[str], max_sentences: int = 3) -> list[str]:
    """Normalize replies to short, casual human messages without Markdown or trailing periods."""
    cleaned: list[str] = []
    for raw in replies:
        line = str(raw).strip()
        if not line:
            continue
        line = _MARKDOWN_BULLET_RE.sub("", line)
        line = _MARKDOWN_BOLD_RE.sub(r"\1", line)
        line = line.rstrip("。")
        line = line.strip()
        if line:
            cleaned.append(line)
        if len(cleaned) >= max_sentences:
            break
    return cleaned


def compute_typing_delays(
    replies: list[str],
    cfg: TypingConfig,
    rng: random.Random | None = None,
) -> list[float]:
    """Compute realistic per-sentence typing delays (2-5s base + char cost, 1.5-3s between lines)."""
    if not replies:
        return []
    rand = rng or random.Random()
    delays: list[float] = []
    for idx, text in enumerate(replies):
        if idx == 0:
            base = rand.uniform(cfg.base_delay_min, cfg.base_delay_max)
        else:
            base = rand.uniform(cfg.inter_sentence_min, cfg.inter_sentence_max)
        typing_cost = len(text) * cfg.per_char_seconds
        delays.append(round(base + typing_cost, 2))
    return delays
