"""Dual-track memory manager (Track A: Style Profile, Track B: Short-term window + Fact cards)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.config import MemoryConfig
from src.db import Database
from src.privacy import redact_sensitive_text

logger = logging.getLogger(__name__)

_FACT_HINTS = (
    "约",
    "烧烤",
    "火锅",
    "吃饭",
    "电影",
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

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]+")


@dataclass(frozen=True)
class StyleProfile:
    contact: str
    avg_length: float = 7.0
    punctuation_habits: str = "很少用句号，多用空格断句或偶尔用问号"
    catchphrases: tuple[str, ...] = ("行", "笑死", "确实", "666")
    tone_notes: str = "口语化、极简、自然熟人语气"
    few_shots: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class FactRecord:
    contact: str
    date_str: str
    fact_text: str
    keywords: str = ""
    score: float = 0.0


@dataclass(frozen=True)
class MemoryContext:
    contact: str
    style: StyleProfile
    recent_turns: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    facts: tuple[FactRecord, ...] = field(default_factory=tuple)


class MemoryManager:
    """Strictly contact-isolated memory manager for style and factual context."""

    def __init__(self, db: Database, profiles_dir: Path, cfg: MemoryConfig) -> None:
        self.db = db
        self.profiles_dir = Path(profiles_dir)
        self.cfg = cfg

    def load_style_profile(
        self, contact: str, profile_filename: str | None = None
    ) -> StyleProfile:
        """Load Track A style card strictly for the given contact."""
        candidate_name = profile_filename or f"{contact}.yaml"
        profile_path = (self.profiles_dir / candidate_name).resolve()
        # Prevent path traversal or cross-contact read when filename is relative
        if not profile_path.exists():
            return StyleProfile(contact=contact)

        with profile_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        if not isinstance(raw, dict):
            return StyleProfile(contact=contact)

        profile_contact = str(raw.get("contact") or contact)
        if profile_contact != contact:
            logger.warning(
                "Profile %s contact mismatch (%r != %r); ignoring to preserve isolation.",
                profile_path,
                profile_contact,
                contact,
            )
            return StyleProfile(contact=contact)

        few_shots_raw = raw.get("few_shots") or []
        cleaned_shots: list[dict[str, str]] = []
        for item in few_shots_raw[:8]:
            if isinstance(item, dict) and item.get("user") and item.get("assistant"):
                cleaned_shots.append(
                    {
                        "user": redact_sensitive_text(str(item["user"])),
                        "assistant": redact_sensitive_text(str(item["assistant"])),
                    }
                )

        catchphrases = tuple(str(x) for x in (raw.get("catchphrases") or []) if str(x).strip())
        return StyleProfile(
            contact=contact,
            avg_length=float(raw.get("avg_length", 7.0)),
            punctuation_habits=str(
                raw.get("punctuation_habits", "很少用句号，常用空格代替逗号")
            ),
            catchphrases=catchphrases or ("行", "笑死", "确实"),
            tone_notes=str(raw.get("tone_notes", "熟人口语风格")),
            few_shots=tuple(cleaned_shots),
        )

    def record_turn(
        self,
        contact: str,
        sender: str,
        direction: str,
        msg_type: str,
        content: str,
        msg_time: str = "",
        now: float | None = None,
    ) -> int:
        """Persist one dialogue turn into the contact's short-term sliding window."""
        msg_id = self.db.add_message(
            contact=contact,
            sender=sender,
            direction=direction,
            msg_type=msg_type,
            content=content,
            msg_time=msg_time,
            now=now,
        )
        total = self.db.count_messages(contact)
        if total > 0 and total % max(1, self.cfg.summary_trigger_turns) == 0:
            recent = self.db.get_recent_messages(contact, limit=self.cfg.summary_trigger_turns)
            self.extract_and_store_facts(contact, recent, now=now)
        return msg_id

    def extract_and_store_facts(
        self,
        contact: str,
        turns: list[dict[str, Any]],
        date_str: str | None = None,
        now: float | None = None,
    ) -> list[FactRecord]:
        """Compress recent turns into dated, privacy-redacted short fact cards for this contact."""
        stored: list[FactRecord] = []
        default_date = date_str or datetime.now().strftime("%Y-%m-%d")

        for turn in turns:
            text = redact_sensitive_text(str(turn.get("content", "")).strip())
            if not text or len(text) < 4:
                continue
            if not any(hint in text for hint in _FACT_HINTS):
                continue

            turn_time = str(turn.get("msg_time", ""))
            date_match = re.search(r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})", turn_time)
            card_date = (
                date_match.group(1).replace("/", "-") if date_match else default_date
            )
            speaker = "我" if turn.get("direction") == "out" else contact
            summary = f"[{card_date}] {speaker}提到: {text[:48]}"
            keywords = " ".join(_extract_keywords(text))
            self.db.add_fact(
                contact=contact,
                date_str=card_date,
                fact_text=summary,
                keywords=keywords,
                now=now,
            )
            stored.append(
                FactRecord(
                    contact=contact,
                    date_str=card_date,
                    fact_text=summary,
                    keywords=keywords,
                )
            )
        return stored

    def add_fact(
        self,
        contact: str,
        fact_text: str,
        date_str: str | None = None,
        keywords: str = "",
        now: float | None = None,
    ) -> None:
        """Explicitly store a dated fact card strictly under one contact."""
        card_date = date_str or datetime.now().strftime("%Y-%m-%d")
        clean_text = redact_sensitive_text(fact_text.strip())
        formatted = (
            clean_text
            if clean_text.startswith(f"[{card_date}]")
            else f"[{card_date}] {clean_text}"
        )
        kw = keywords or " ".join(_extract_keywords(clean_text))
        self.db.add_fact(
            contact=contact,
            date_str=card_date,
            fact_text=formatted,
            keywords=kw,
            now=now,
        )

    def retrieve_facts(
        self, contact: str, query: str, top_k: int | None = None
    ) -> list[FactRecord]:
        """Retrieve Top-K relevant facts strictly isolated to `contact`."""
        limit = self.cfg.fact_top_k if top_k is None else top_k
        rows = self.db.get_all_facts(contact)
        if not rows:
            return []

        q_tokens = set(_extract_keywords(query))
        q_chars = set(re.findall(r"[\u4e00-\u9fff]", query or ""))
        scored: list[FactRecord] = []

        for idx, row in enumerate(rows):
            fact_text = str(row["fact_text"])
            kw_tokens = set(str(row.get("keywords", "")).split()) | set(
                _extract_keywords(fact_text)
            )
            token_overlap = len(q_tokens & kw_tokens)
            char_overlap = len(q_chars & set(re.findall(r"[\u4e00-\u9fff]", fact_text)))
            recency_bonus = max(0.0, 0.5 - idx * 0.05)
            score = token_overlap * 3.0 + char_overlap * 0.4 + recency_bonus
            scored.append(
                FactRecord(
                    contact=str(row["contact"]),
                    date_str=str(row["date_str"]),
                    fact_text=fact_text,
                    keywords=str(row.get("keywords", "")),
                    score=score,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:limit]

    def build_context(
        self,
        contact: str,
        query: str,
        profile_filename: str | None = None,
    ) -> MemoryContext:
        """Assemble Track A style profile + Track B recent turns & facts for one contact."""
        style = self.load_style_profile(contact, profile_filename=profile_filename)
        recent = self.db.get_recent_messages(contact, limit=self.cfg.short_term_turns)
        facts = self.retrieve_facts(contact, query=query, top_k=self.cfg.fact_top_k)
        return MemoryContext(
            contact=contact,
            style=style,
            recent_turns=tuple(recent),
            facts=tuple(facts),
        )


def _extract_keywords(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text or "")
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered
