"""Dual-track memory manager (Track A: Style Profile, Track B: Short-term window + Fact cards)."""

from __future__ import annotations

import logging
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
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
    style_feedbacks: tuple[dict[str, str], ...] = field(default_factory=tuple)


class MemoryManager:
    """Strictly contact-isolated memory manager for style and factual context."""

    def __init__(
        self,
        db: Database,
        profiles_dir: Path,
        cfg: MemoryConfig,
        fact_llm_client: Any | None = None,
    ) -> None:
        self.db = db
        self.profiles_dir = Path(profiles_dir)
        self.cfg = cfg
        self.fact_llm_client = fact_llm_client
        self._executor: ThreadPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        self._pending_futures: list[Future[Any]] = []
        self._futures_lock = threading.Lock()
        self._valid_turn_counts: dict[str, int] = {}
        self._turn_lock = threading.Lock()
        self._shutdown = False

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

    def _get_executor(self) -> ThreadPoolExecutor | None:
        with self._executor_lock:
            if self._shutdown:
                return None
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="fact-extractor",
                )
            return self._executor

    def _prune_done_futures_locked(self) -> None:
        self._pending_futures = [fut for fut in self._pending_futures if not fut.done()]

    def wait_async_tasks(self, timeout: float = 5.0) -> bool:
        """Wait for currently queued async fact-extraction tasks to complete."""
        with self._futures_lock:
            self._prune_done_futures_locked()
            pending = list(self._pending_futures)
        if not pending:
            return True
        _, not_done = wait_futures(pending, timeout=timeout)
        with self._futures_lock:
            self._prune_done_futures_locked()
        return len(not_done) == 0

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the background fact-extraction executor cleanly."""
        with self._executor_lock:
            self._shutdown = True
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=wait)
        with self._futures_lock:
            self._pending_futures.clear()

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
        is_valid_turn = direction in ("in", "out") and bool((content or "").strip())
        if not is_valid_turn:
            return msg_id

        with self._turn_lock:
            valid_total = self._valid_turn_counts.get(contact, 0) + 1
            self._valid_turn_counts[contact] = valid_total

        trigger = max(1, self.cfg.fact_extract_trigger_turns or self.cfg.summary_trigger_turns)
        if valid_total % trigger == 0:
            raw_recent = self.db.get_recent_messages(
                contact, limit=max(trigger * 2, self.cfg.short_term_turns)
            )
            valid_recent = [
                turn
                for turn in raw_recent
                if turn.get("direction") in ("in", "out")
                and str(turn.get("content", "")).strip()
            ][-trigger:]

            if self.cfg.async_fact_extraction and self.fact_llm_client is not None:
                executor = self._get_executor()
                if executor is not None:
                    fut = executor.submit(
                        self._run_async_fact_extraction,
                        contact,
                        valid_recent,
                        now,
                    )
                    with self._futures_lock:
                        self._prune_done_futures_locked()
                        self._pending_futures.append(fut)
            else:
                self.extract_and_store_facts(contact, valid_recent, now=now)
        return msg_id

    @staticmethod
    def _normalize_fact_body(fact_text: str) -> str:
        body = re.sub(r"^\[\d{4}[-/]\d{1,2}[-/]\d{1,2}\]\s*", "", fact_text.strip())
        return re.sub(r"\s+", " ", body).strip()

    def _run_async_fact_extraction(
        self,
        contact: str,
        turns: list[dict[str, Any]],
        now: float | None = None,
    ) -> list[FactRecord]:
        """Redact turns, invoke LLM fact extraction (with rule fallback), deduplicate, and store."""
        redacted_turns: list[dict[str, Any]] = []
        for turn in turns:
            cleaned_text = redact_sensitive_text(str(turn.get("content", "")).strip())
            if not cleaned_text:
                continue
            item = dict(turn)
            item["content"] = cleaned_text
            if "sender" in item:
                item["sender"] = redact_sensitive_text(str(item["sender"]))
            redacted_turns.append(item)

        if not redacted_turns:
            return []

        candidates: list[dict[str, str]] = []
        if self.fact_llm_client is not None:
            try:
                raw_candidates = self.fact_llm_client.extract_facts(contact, redacted_turns)
                if isinstance(raw_candidates, list):
                    candidates = [c for c in raw_candidates if isinstance(c, dict)]
            except Exception as exc:
                logger.warning("Async LLM fact extraction failed for %s: %s", contact, exc)
                candidates = []

        if not candidates:
            return self._store_rule_based_dedup_facts(contact, redacted_turns, now=now)

        existing_rows = self.db.get_all_facts(contact)
        existing_exact = {
            (str(row.get("date_str", "")), str(row.get("fact_text", "")).strip())
            for row in existing_rows
        }
        existing_bodies = {
            self._normalize_fact_body(str(row.get("fact_text", "")))
            for row in existing_rows
        }

        stored: list[FactRecord] = []
        default_date = datetime.now().strftime("%Y-%m-%d")
        for cand in candidates:
            raw_fact = redact_sensitive_text(str(cand.get("fact_text", "")).strip())
            if not raw_fact:
                continue
            card_date = str(cand.get("date_str") or "").strip().replace("/", "-") or default_date
            formatted = (
                raw_fact
                if re.match(r"^\[\d{4}-\d{1,2}-\d{1,2}\]", raw_fact)
                else f"[{card_date}] {raw_fact}"
            )
            norm_body = self._normalize_fact_body(formatted)
            if (card_date, formatted) in existing_exact or (norm_body and norm_body in existing_bodies):
                continue

            kw_raw = redact_sensitive_text(str(cand.get("keywords") or "").strip())
            keywords = kw_raw or " ".join(_extract_keywords(norm_body or formatted))
            self.db.add_fact(
                contact=contact,
                date_str=card_date,
                fact_text=formatted,
                keywords=keywords,
                now=now,
            )
            existing_exact.add((card_date, formatted))
            if norm_body:
                existing_bodies.add(norm_body)
            stored.append(
                FactRecord(
                    contact=contact,
                    date_str=card_date,
                    fact_text=formatted,
                    keywords=keywords,
                )
            )
        return stored

    def _store_rule_based_dedup_facts(
        self,
        contact: str,
        redacted_turns: list[dict[str, Any]],
        now: float | None = None,
    ) -> list[FactRecord]:
        existing_rows = self.db.get_all_facts(contact)
        existing_exact = {
            (str(row.get("date_str", "")), str(row.get("fact_text", "")).strip())
            for row in existing_rows
        }
        existing_bodies = {
            self._normalize_fact_body(str(row.get("fact_text", "")))
            for row in existing_rows
        }
        stored: list[FactRecord] = []
        default_date = datetime.now().strftime("%Y-%m-%d")

        for turn in redacted_turns:
            text = redact_sensitive_text(str(turn.get("content", "")).strip())
            if not text or len(text) < 4:
                continue
            if not any(hint in text for hint in _FACT_HINTS):
                continue
            turn_time = str(turn.get("msg_time", ""))
            date_match = re.search(r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})", turn_time)
            card_date = date_match.group(1).replace("/", "-") if date_match else default_date
            speaker = "我" if turn.get("direction") == "out" else contact
            summary = f"[{card_date}] {speaker}提到: {text[:48]}"
            norm_body = self._normalize_fact_body(summary)
            if (card_date, summary) in existing_exact or (norm_body and norm_body in existing_bodies):
                continue
            keywords = " ".join(_extract_keywords(text))
            self.db.add_fact(
                contact=contact,
                date_str=card_date,
                fact_text=summary,
                keywords=keywords,
                now=now,
            )
            existing_exact.add((card_date, summary))
            if norm_body:
                existing_bodies.add(norm_body)
            stored.append(
                FactRecord(
                    contact=contact,
                    date_str=card_date,
                    fact_text=summary,
                    keywords=keywords,
                )
            )
        return stored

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
        """Assemble Track A style profile, style feedbacks, and Track B recent turns & facts."""
        style = self.load_style_profile(contact, profile_filename=profile_filename)
        recent = self.db.get_recent_messages(contact, limit=self.cfg.short_term_turns)
        facts = self.retrieve_facts(contact, query=query, top_k=self.cfg.fact_top_k)
        feedback_rows = self.db.get_recent_style_feedback(
            contact, limit=self.cfg.style_feedback_limit
        )
        style_feedbacks = tuple(
            {
                "user": redact_sensitive_text(str(row.get("incoming_text", "")).strip()),
                "assistant": redact_sensitive_text(str(row.get("final_reply_text", "")).strip()),
            }
            for row in feedback_rows
            if str(row.get("final_reply_text", "")).strip()
        )
        return MemoryContext(
            contact=contact,
            style=style,
            recent_turns=tuple(recent),
            facts=tuple(facts),
            style_feedbacks=style_feedbacks,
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
