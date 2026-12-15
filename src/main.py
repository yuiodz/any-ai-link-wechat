"""Main orchestrator for copilot listening mode and full E2E offline simulation."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from src.config import (
    AppConfig,
    LOCKED_MODE,
    PROJECT_ROOT,
    SafetyLockError,
    is_in_quiet_hours,
    load_config,
)
from src.db import Database
from src.debounce import AggregatedBatch, MessageDebouncer
from src.guardrail import (
    DEFAULT_MY_NAMES,
    check_l1,
    check_rate_limit,
    check_special_message,
    is_natural_end_phrase,
    is_self_message,
    trigger_handoff,
)
from src.llm_client import LLMClient, LLMDecision
from src.memory import MemoryManager
from src.notifier import Notifier
from src.prompt_builder import build_messages, compute_typing_delays, sanitize_replies
from src.vision import MemeLibrary, VisionService
from src.visual_adapter import VisualWeChatAdapter
from src.wechat_adapter import (
    DuplicateOrSelfError,
    IncomingMessage,
    MultiSelectBlockedError,
    PyWeixinAdapter,
    SimulatedWeChatAdapter,
    UserBusyDeferredError,
    WeChatTransport,
    WindowOccludedError,
    WindowTitleMismatchError,
)

logger = logging.getLogger(__name__)


class DraftNotFoundError(LookupError):
    """Raised when a requested draft or handoff item does not exist."""


class DraftConflictError(RuntimeError):
    """Raised when a draft is not in pending 'draft' state."""


class DraftValidationError(ValueError):
    """Raised when submitted draft payload fails validation (e.g. empty replies)."""


class DraftSendDeferredError(RuntimeError):
    """Raised when sending an approved draft is deferred or blocked before any message is sent."""


@dataclass(frozen=True)
class ProcessOutcome:
    contact: str
    status: str  # "copilot_draft" | "auto_sent" | "interrupted_requeued" | "handoff" | "ignore" | "quiet_hours" | "paused" | "rate_limited" | "duplicate" | "filtered"
    decision: LLMDecision | None = None
    typing_delays: tuple[float, ...] = ()
    meme_file: str = ""
    detail: str = ""


class TwinAgent:
    """High-reliability WeChat digital twin orchestrator (locked to copilot mode with dual-lock auto-send)."""

    def __init__(
        self,
        cfg: AppConfig,
        db: Database,
        transport: WeChatTransport,
        llm_client: LLMClient | None = None,
        notifier: Notifier | None = None,
        clock: Callable[[], float] | None = None,
        now_dt_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.transport = transport
        self.llm = llm_client or LLMClient(
            cfg.llm,
            guardrail_cfg=cfg.guardrail,
            max_sentences=cfg.typing.max_sentences,
        )
        self.notifier = notifier or Notifier(enable_toast=(cfg.mode != LOCKED_MODE))
        self.memory = MemoryManager(
            db=db,
            profiles_dir=cfg.paths.profiles_dir,
            cfg=cfg.memory,
            fact_llm_client=self.llm,
        )
        self.vision = VisionService(cfg.llm)
        self.memes = MemeLibrary(cfg.paths.memes_index, project_root=PROJECT_ROOT)
        self._clock = clock or time.monotonic
        self._now_dt_fn = now_dt_fn or datetime.now
        self.debouncer = MessageDebouncer(
            default_window=cfg.debounce.default_seconds,
            clock=self._clock,
        )
        self._health_lock = threading.Lock()
        self._health: dict[str, Any] = {
            "hwnd": 0,
            "window_rect": None,
            "window_ok": True,
            "window_status_reason": "",
            "user_idle_seconds": None,
            "last_scan_time": 0.0,
            "last_defer_reason": "",
        }
        self._restore_runtime_switches()
        self._refresh_health_from_transport()

    def _restore_runtime_switches(self) -> None:
        """Restore persisted UI switch states (auto-reply, idle guard, emergency stop) from SQLite."""
        saved_idle = self.db.get_bool_state("idle_guard_enabled")
        if saved_idle is not None:
            self.cfg.wechat = replace(self.cfg.wechat, idle_guard_enabled=saved_idle)

        saved_auto = self.db.get_bool_state("auto_reply_enabled")
        if saved_auto is not None:
            self.cfg.allow_auto_send = saved_auto

        if self.db.is_emergency_stopped():
            self.cfg.emergency_stop = True

        overrides = self.db.get_contact_auto_send_overrides()
        for name, flag in overrides.items():
            c_cfg = self.cfg.contacts.get(name)
            if c_cfg is not None and name not in self.cfg.wechat.never_reply_names:
                self.cfg.contacts[name] = replace(c_cfg, auto_send=bool(flag))

    def shutdown(self, wait: bool = True) -> None:
        """Stop debouncer timers and background async fact extraction cleanly."""
        self.debouncer.cancel_all()
        self.memory.shutdown(wait=wait)

    def _refresh_health_from_transport(self) -> None:
        hwnd = int(getattr(self.transport, "last_hwnd", 0) or 0)
        rect_obj = getattr(self.transport, "last_rect", None)
        rect_dict: dict[str, int] | None = None
        if rect_obj is not None:
            rect_dict = {
                "left": int(getattr(rect_obj, "left", 0)),
                "top": int(getattr(rect_obj, "top", 0)),
                "right": int(getattr(rect_obj, "right", 0)),
                "bottom": int(getattr(rect_obj, "bottom", 0)),
                "width": int(getattr(rect_obj, "width", 0)),
                "height": int(getattr(rect_obj, "height", 0)),
            }

        raw_status = getattr(self.transport, "last_window_status", (True, ""))
        win_ok = bool(raw_status[0]) if isinstance(raw_status, tuple) and len(raw_status) >= 1 else True
        win_reason = (
            str(raw_status[1] or "")
            if isinstance(raw_status, tuple) and len(raw_status) >= 2
            else ""
        )
        last_scan_time = float(getattr(self.transport, "last_scan_time", 0.0) or 0.0)
        last_defer_reason = str(getattr(self.transport, "last_defer_reason", "") or "")

        idle_seconds: float | None = None
        idle_fn = getattr(self.transport, "_get_idle_seconds", None)
        if callable(idle_fn):
            try:
                raw_idle = float(idle_fn())
                if not math.isinf(raw_idle) and not math.isnan(raw_idle):
                    idle_seconds = round(max(0.0, raw_idle), 2)
            except Exception:
                idle_seconds = None

        with self._health_lock:
            self._health["hwnd"] = hwnd
            self._health["window_rect"] = rect_dict
            self._health["window_ok"] = win_ok
            self._health["window_status_reason"] = win_reason
            self._health["user_idle_seconds"] = idle_seconds
            self._health["last_scan_time"] = last_scan_time
            self._health["last_defer_reason"] = last_defer_reason

    def get_health_snapshot(self) -> dict[str, Any]:
        """Return thread-safe runtime health and per-contact dual-lock status snapshot."""
        self._refresh_health_from_transport()
        with self._health_lock:
            snapshot = dict(self._health)
            if snapshot["window_rect"] is not None:
                snapshot["window_rect"] = dict(snapshot["window_rect"])

        idle_guard_enabled = bool(getattr(self.cfg.wechat, "idle_guard_enabled", True))
        configured_idle_guard = float(self.cfg.wechat.idle_guard_seconds)
        idle_guard = configured_idle_guard if idle_guard_enabled else 0.0
        idle_secs = snapshot["user_idle_seconds"]
        user_is_idle = (
            True
            if (not idle_guard_enabled or idle_secs is None)
            else (idle_secs >= idle_guard)
        )
        emergency_stop = bool(self.cfg.emergency_stop or self.db.is_emergency_stopped())

        db_states = self.db.list_all_contact_states()
        all_names: list[str] = list(self.cfg.contacts.keys())
        for name in db_states:
            if name not in self.cfg.contacts:
                all_names.append(name)

        contacts_info: dict[str, dict[str, Any]] = {}
        for name in all_names:
            c_cfg = self.cfg.contacts.get(name)
            st = db_states.get(name, {})
            rate = self.db.get_contact_rate_stats(name, window_seconds=3600.0)
            contacts_info[name] = {
                "name": name,
                "enabled": bool(c_cfg.enabled) if c_cfg else False,
                "pinned": bool(c_cfg.pinned) if c_cfg else False,
                "auto_send": bool(c_cfg.auto_send) if c_cfg else False,
                "can_auto_send": bool(self.cfg.can_auto_send(name) and not emergency_stop),
                "voice_policy": (
                    (c_cfg.voice_policy or self.cfg.guardrail.voice_policy)
                    if c_cfg
                    else self.cfg.guardrail.voice_policy
                ),
                "relationship": c_cfg.relationship if c_cfg else "",
                "status": str(st.get("status", "active")),
                "reason": str(st.get("reason", "")),
                "updated_at": str(st.get("updated_at", "")),
                "replies_last_hour": int(rate.get("replies_last_hour") or 0),
                "max_replies_per_hour": int(self.cfg.rate_limit.max_replies_per_hour),
                "last_reply_at": rate.get("last_reply_at"),
            }

        snapshot.update(
            {
                "idle_guard_enabled": idle_guard_enabled,
                "idle_guard_seconds": idle_guard,
                "configured_idle_guard_seconds": configured_idle_guard,
                "user_is_idle": user_is_idle,
                "mode": self.cfg.mode,
                "allow_auto_send_env": bool(self.cfg.allow_auto_send),
                "auto_reply_enabled": bool(self.cfg.allow_auto_send and not emergency_stop),
                "emergency_stop": emergency_stop,
                "contacts": contacts_info,
            }
        )
        return snapshot

    def ingest_message(self, msg: IncomingMessage, now: float | None = None) -> str:
        """Filter non-whitelisted / self / duplicate messages and enqueue into debouncer."""
        my_names = DEFAULT_MY_NAMES | set(self.cfg.wechat.self_names)
        if is_self_message(msg.sender, my_names=my_names, is_self=msg.is_self):
            return "filtered_self"
        if not self.cfg.is_contact_allowed(msg.contact):
            return "filtered_non_whitelist"
        if self.db.is_contact_paused(msg.contact):
            return "paused"

        rendered_text = msg.content
        if msg.msg_type in {"图片", "动画表情", "表情包"}:
            rendered_text = self.vision.describe_media(msg.msg_type, msg.media_path)

        dedup_key = f"{msg.msg_type}:{rendered_text}"
        if self.db.check_and_record_dedup(
            msg.contact, dedup_key, window_seconds=self.cfg.rate_limit.dedup_window_seconds
        ):
            return "duplicate"

        self.memory.record_turn(
            contact=msg.contact,
            sender=msg.sender,
            direction="in",
            msg_type=msg.msg_type,
            content=rendered_text,
            msg_time=msg.msg_time,
        )

        contact_cfg = self.cfg.contacts[msg.contact]
        self.debouncer.push(
            contact=msg.contact,
            text=rendered_text,
            msg_type=msg.msg_type,
            sender=msg.sender,
            window_seconds=contact_cfg.debounce_seconds,
            now=now,
        )
        return "buffered"

    def process_batch(
        self, batch: AggregatedBatch, wall_now: float | None = None
    ) -> ProcessOutcome:
        """Evaluate L1/special-message/quiet-hours/rate-limit/L2 and dual-lock auto-send."""
        contact = batch.contact
        if not self.cfg.is_contact_allowed(contact):
            return ProcessOutcome(contact=contact, status="filtered", detail="非白名单联系人")

        if self.db.is_contact_paused(contact):
            return ProcessOutcome(contact=contact, status="paused", detail="联系人处于人工接管暂停态")

        # L1 hard rule pre-filter (runs BEFORE quiet hours/LLM so urgent safety alerts never get missed)
        for frag in batch.fragments:
            l1 = check_l1(frag.text, frag.msg_type, self.cfg.guardrail)
            if l1.blocked:
                trigger_handoff(
                    db=self.db,
                    notifier=self.notifier,
                    contact=contact,
                    layer="L1",
                    reason=l1.reason,
                    snippet=batch.merged_text,
                    now=wall_now,
                )
                return ProcessOutcome(
                    contact=contact,
                    status="handoff",
                    decision=LLMDecision(action="handoff", reason=l1.reason),
                    detail=l1.reason,
                )

        contact_cfg = self.cfg.contacts[contact]

        # Special non-plain-text message routing (calls, files, location, channels, pure voice policy)
        for frag in batch.fragments:
            sp = check_special_message(
                frag.text,
                frag.msg_type,
                self.cfg.guardrail,
                contact_voice_policy=contact_cfg.voice_policy,
            )
            if sp.matched and sp.action == "handoff":
                trigger_handoff(
                    db=self.db,
                    notifier=self.notifier,
                    contact=contact,
                    layer="L1",
                    reason=sp.reason,
                    snippet=batch.merged_text,
                    now=wall_now,
                )
                return ProcessOutcome(
                    contact=contact,
                    status="handoff",
                    decision=LLMDecision(action="handoff", reason=sp.reason),
                    detail=sp.reason,
                )

        sp_merged = check_special_message(
            batch.merged_text,
            "",
            self.cfg.guardrail,
            contact_voice_policy=contact_cfg.voice_policy,
        )
        if sp_merged.matched and sp_merged.action == "handoff":
            trigger_handoff(
                db=self.db,
                notifier=self.notifier,
                contact=contact,
                layer="L1",
                reason=sp_merged.reason,
                snippet=batch.merged_text,
                now=wall_now,
            )
            return ProcessOutcome(
                contact=contact,
                status="handoff",
                decision=LLMDecision(action="handoff", reason=sp_merged.reason),
                detail=sp_merged.reason,
            )

        # Quiet hours check (record only, no reply)
        if is_in_quiet_hours(self._now_dt_fn(), self.cfg.quiet_hours):
            return ProcessOutcome(
                contact=contact,
                status="quiet_hours",
                detail=f"处于免打扰时段({self.cfg.quiet_hours.start}-{self.cfg.quiet_hours.end})，只记不回",
            )

        # Natural end-phrase fast check
        if is_natural_end_phrase(batch.merged_text, self.cfg.guardrail):
            decision = LLMDecision(
                action="ignore",
                reason="命中自然结束语规则，自动停火不回复",
                replies=[],
            )
            return ProcessOutcome(
                contact=contact,
                status="ignore",
                decision=decision,
                detail=decision.reason,
            )

        # Per-contact hourly rate limit & cooldown check
        rl = check_rate_limit(self.db, contact, self.cfg.rate_limit, now=wall_now)
        if not rl.allowed:
            return ProcessOutcome(contact=contact, status="rate_limited", detail=rl.reason)

        ctx = self.memory.build_context(
            contact=contact,
            query=batch.merged_text,
            profile_filename=contact_cfg.profile,
        )
        available_tags = [tag for m in self.memes.entries for tag in m.tags[:1]]
        effective_voice_policy = (
            contact_cfg.voice_policy or self.cfg.guardrail.voice_policy or "ask_followup"
        ).strip().lower()
        prompt_msgs = build_messages(
            ctx=ctx,
            incoming_text=batch.merged_text,
            allow_meme=contact_cfg.allow_meme,
            available_meme_tags=available_tags,
            voice_policy=effective_voice_policy,
            relationship=contact_cfg.relationship,
            contact_notes=contact_cfg.notes,
        )

        decision = self.llm.decide(prompt_msgs)

        if decision.action == "handoff":
            trigger_handoff(
                db=self.db,
                notifier=self.notifier,
                contact=contact,
                layer="L2",
                reason=decision.reason,
                snippet=batch.merged_text,
                now=wall_now,
            )
            return ProcessOutcome(
                contact=contact,
                status="handoff",
                decision=decision,
                detail=decision.reason,
            )

        if decision.action == "ignore":
            return ProcessOutcome(
                contact=contact,
                status="ignore",
                decision=decision,
                detail=decision.reason,
            )

        meme_path_str = ""
        if decision.action == "reply_with_meme" and contact_cfg.allow_meme:
            matched_meme = self.memes.match(decision.meme_tag)
            if matched_meme:
                meme_path_str = str(matched_meme.file_path)

        delays = tuple(compute_typing_delays(decision.replies, self.cfg.typing))

        # Dual-lock auto-send check: .env ALLOW_AUTO_SEND=true AND contact.auto_send=true AND not emergency stopped
        auto_allowed = self.cfg.can_auto_send(contact) and not self.db.is_emergency_stopped()
        if auto_allowed and (decision.replies or meme_path_str):
            meme_path = Path(meme_path_str) if meme_path_str else None
            try:
                if hasattr(self.transport, "send_segments") and decision.replies:
                    seg_res = self.transport.send_segments(
                        contact,
                        list(decision.replies),
                        delays=list(delays),
                        meme_path=meme_path,
                        copilot_approved=False,
                    )
                    self._refresh_health_from_transport()
                    if seg_res.interrupted:
                        sent_lines = list(decision.replies[: seg_res.sent_count])
                        if sent_lines:
                            self.db.save_copilot_draft(
                                contact=contact,
                                incoming_text=batch.merged_text,
                                action=decision.action,
                                replies=sent_lines,
                                meme_tag=decision.meme_tag,
                                reason=f"{decision.reason}（分段发送被新消息打断，已发{seg_res.sent_count}句）",
                                status="auto_sent",
                                now=wall_now,
                            )
                            self.db.record_reply_event(contact, now=wall_now)
                            self.memory.record_turn(
                                contact=contact,
                                sender="我(自动回复)",
                                direction="out",
                                msg_type="文本",
                                content=" / ".join(sent_lines),
                                now=wall_now,
                            )
                        if seg_res.new_incoming is not None:
                            self.ingest_message(seg_res.new_incoming)
                        return ProcessOutcome(
                            contact=contact,
                            status="interrupted_requeued",
                            decision=decision,
                            typing_delays=delays[: seg_res.sent_count],
                            meme_file="",
                            detail=f"分段发送第{seg_res.sent_count}句后被好友新消息打断，已中止余句并重新入队",
                        )
                else:
                    for line in decision.replies:
                        self.transport.send_text(contact, line, copilot_approved=False)
                    if meme_path is not None:
                        self.transport.send_image(contact, meme_path, copilot_approved=False)
                    self._refresh_health_from_transport()

                self.db.save_copilot_draft(
                    contact=contact,
                    incoming_text=batch.merged_text,
                    action=decision.action,
                    replies=decision.replies,
                    meme_tag=decision.meme_tag,
                    reason=decision.reason,
                    status="auto_sent",
                    now=wall_now,
                )
                self.db.record_reply_event(contact, now=wall_now)
                if decision.replies:
                    self.memory.record_turn(
                        contact=contact,
                        sender="我(自动回复)",
                        direction="out",
                        msg_type="文本",
                        content=" / ".join(decision.replies),
                        now=wall_now,
                    )
                return ProcessOutcome(
                    contact=contact,
                    status="auto_sent",
                    decision=decision,
                    typing_delays=delays,
                    meme_file=meme_path_str,
                    detail="已通过双锁校验并自动发送",
                )
            except (
                UserBusyDeferredError,
                WindowOccludedError,
                MultiSelectBlockedError,
                WindowTitleMismatchError,
                DuplicateOrSelfError,
                SafetyLockError,
            ) as exc:
                logger.warning(
                    "Auto-send deferred/blocked for %r (%s); falling back to copilot_draft.",
                    contact,
                    exc,
                )
                self._refresh_health_from_transport()

        # Default copilot mode (or fallback when auto-send deferred/blocked): save draft only
        self.db.save_copilot_draft(
            contact=contact,
            incoming_text=batch.merged_text,
            action=decision.action,
            replies=decision.replies,
            meme_tag=decision.meme_tag,
            reason=decision.reason,
            status="draft",
            now=wall_now,
        )
        # Track rate-limit & short-term draft visibility
        self.db.record_reply_event(contact, now=wall_now)
        if decision.replies:
            self.memory.record_turn(
                contact=contact,
                sender="我(Copilot草稿)",
                direction="out",
                msg_type="文本",
                content=" / ".join(decision.replies),
                now=wall_now,
            )

        return ProcessOutcome(
            contact=contact,
            status="copilot_draft",
            decision=decision,
            typing_delays=delays,
            meme_file=meme_path_str,
            detail=f"已生成副驾驶草稿(mode={self.cfg.mode})，未自动外发",
        )

    def approve_and_send_draft(
        self,
        draft_id: int,
        edited_replies: list[str] | None = None,
    ) -> dict[str, Any]:
        """Atomically claim a pending draft, send via triple-checked transport, and record style feedback."""
        claim_status, row = self.db.claim_draft_for_send(draft_id)
        if claim_status == "not_found" or row is None:
            raise DraftNotFoundError("draft_not_found")
        if claim_status == "conflict":
            raise DraftConflictError("draft_not_pending")

        contact = str(row["contact"])
        original_replies = [
            str(item) for item in json.loads(row.get("replies_json") or "[]")
        ]
        raw_candidates = (
            list(edited_replies) if edited_replies is not None else list(original_replies)
        )
        final_replies = sanitize_replies(
            raw_candidates,
            max_sentences=max(len(raw_candidates), self.cfg.typing.max_sentences),
        )

        meme_tag = str(row.get("meme_tag") or "").strip()
        meme_path: Path | None = None
        if meme_tag:
            matched_meme = self.memes.match(meme_tag)
            if matched_meme is not None:
                meme_path = matched_meme.file_path

        if not final_replies and meme_path is None:
            self.db.release_draft_claim(draft_id)
            raise DraftValidationError("empty_replies")

        delays = list(compute_typing_delays(final_replies, self.cfg.typing))
        sent_count = 0
        interrupted = False
        new_incoming: IncomingMessage | None = None
        image_sent = False

        try:
            if final_replies and hasattr(self.transport, "send_segments"):
                seg_res = self.transport.send_segments(
                    contact,
                    final_replies,
                    delays=delays,
                    meme_path=meme_path,
                    copilot_approved=True,
                )
                sent_count = int(seg_res.sent_count)
                interrupted = bool(seg_res.interrupted)
                new_incoming = seg_res.new_incoming
                if not interrupted and meme_path is not None:
                    image_sent = True
            else:
                for line in final_replies:
                    self.transport.send_text(contact, line, copilot_approved=True)
                    sent_count += 1
                if meme_path is not None:
                    self.transport.send_image(contact, meme_path, copilot_approved=True)
                    image_sent = True
            self._refresh_health_from_transport()
        except (
            UserBusyDeferredError,
            WindowOccludedError,
            WindowTitleMismatchError,
            MultiSelectBlockedError,
            DuplicateOrSelfError,
            SafetyLockError,
            RuntimeError,
        ) as exc:
            self._refresh_health_from_transport()
            if sent_count == 0 and not image_sent:
                self.db.release_draft_claim(draft_id)
                raise DraftSendDeferredError(str(exc)) from exc
            interrupted = True

        if sent_count == 0 and not image_sent:
            self.db.release_draft_claim(draft_id)
            raise DraftSendDeferredError("no_messages_sent")

        sent_replies = final_replies[:sent_count] if final_replies else []
        if sent_replies:
            self.db.add_style_feedback(
                contact=contact,
                incoming_text=str(row["incoming_text"]),
                final_replies=sent_replies,
                original_replies=original_replies,
                draft_id=draft_id,
            )
            self.memory.record_turn(
                contact=contact,
                sender="我",
                direction="out",
                msg_type="文本",
                content=" / ".join(sent_replies),
            )

        approved_row = self.db.approve_copilot_draft(
            draft_id,
            edited_replies=sent_replies,
            interrupted=interrupted,
            sent_count=sent_count,
        )
        self.db.record_reply_event(contact)

        if new_incoming is not None:
            self.ingest_message(new_incoming)

        return {
            "ok": True,
            "draft": approved_row,
            "interrupted": interrupted,
            "sent_count": sent_count,
        }

    def regenerate_draft(self, draft_id: int, instruction: str = "") -> dict[str, Any]:
        """Atomically claim a pending draft, regenerate with optional guidance, and mark old draft regenerated."""
        old = self.db.get_copilot_draft(draft_id)
        if old is None:
            raise DraftNotFoundError("draft_not_found")
        if str(old.get("status")) != "draft":
            raise DraftConflictError("draft_not_pending")

        claimed = self.db.claim_draft_for_regenerate(draft_id)
        if claimed is None:
            raise DraftConflictError("draft_not_pending")

        contact = str(claimed["contact"])
        cleaned_instruction = str(instruction or "").strip()
        try:
            if not self.cfg.is_contact_allowed(contact):
                raise DraftValidationError("contact_not_allowed")

            contact_cfg = self.cfg.contacts[contact]
            ctx = self.memory.build_context(
                contact=contact,
                query=str(claimed["incoming_text"]),
                profile_filename=contact_cfg.profile,
            )
            available_tags = [tag for m in self.memes.entries for tag in m.tags[:1]]
            effective_voice_policy = (
                contact_cfg.voice_policy or self.cfg.guardrail.voice_policy or "ask_followup"
            ).strip().lower()
            prompt_msgs = build_messages(
                ctx=ctx,
                incoming_text=str(claimed["incoming_text"]),
                allow_meme=contact_cfg.allow_meme,
                available_meme_tags=available_tags,
                regenerate_instruction=cleaned_instruction,
                voice_policy=effective_voice_policy,
                relationship=contact_cfg.relationship,
                contact_notes=contact_cfg.notes,
            )
            decision = self.llm.decide(prompt_msgs)

            new_id = self.db.save_copilot_draft(
                contact=contact,
                incoming_text=str(claimed["incoming_text"]),
                action=decision.action,
                replies=decision.replies,
                meme_tag=decision.meme_tag,
                reason=decision.reason,
                user_instruction=cleaned_instruction,
                status="draft",
            )
            self.db.mark_draft_regenerated(draft_id, user_instruction=cleaned_instruction)
        except Exception:
            self.db.release_draft_claim(draft_id)
            raise

        new_row = self.db.get_copilot_draft(new_id)
        return {"ok": True, "draft": new_row}

    def discard_draft(self, draft_id: int) -> dict[str, Any]:
        """Atomically mark a pending draft as discarded."""
        old = self.db.get_copilot_draft(draft_id)
        if old is None:
            raise DraftNotFoundError("draft_not_found")
        if str(old.get("status")) != "draft":
            raise DraftConflictError("draft_not_pending")
        if not self.db.discard_copilot_draft(draft_id):
            raise DraftConflictError("draft_not_pending")
        updated = self.db.get_copilot_draft(draft_id)
        return {"ok": True, "draft": updated}

    def resolve_handoff(self, handoff_id: int, unpause: bool = True) -> dict[str, Any]:
        """Resolve a pending handoff item and optionally unpause the contact."""
        resolved = self.db.resolve_handoff(handoff_id, unpause=unpause)
        if resolved is None:
            raise DraftNotFoundError("handoff_not_found")
        return {"ok": True, "handoff": resolved}

    def unpause_contact(self, contact: str) -> dict[str, Any]:
        """Unpause a contact and resolve any pending handoffs for them."""
        self.db.unpause_contact(contact)
        return {"ok": True, "contact": contact, "state": self.db.get_contact_status(contact)}

    def set_emergency_stop(self, stopped: bool) -> bool:
        """Toggle persistent global emergency stop across DB and runtime AppConfig."""
        flag = bool(stopped)
        self.db.set_emergency_stop(flag)
        self.cfg.emergency_stop = flag
        return flag

    def set_idle_guard(self, enabled: bool) -> dict[str, Any]:
        """Toggle 8s keyboard/mouse idle guard at runtime and persist across restarts."""
        flag = bool(enabled)
        self.db.set_bool_state("idle_guard_enabled", flag)
        self.cfg.wechat = replace(self.cfg.wechat, idle_guard_enabled=flag)
        self._refresh_health_from_transport()
        return {
            "ok": True,
            "idle_guard_enabled": flag,
            "idle_guard_seconds": float(self.cfg.wechat.idle_guard_seconds) if flag else 0.0,
        }

    def set_auto_reply(
        self,
        enabled: bool,
        *,
        enable_contacts: bool | None = None,
    ) -> dict[str, Any]:
        """Toggle hands-free auto-reply mode (bypassing per-draft approval) and persist."""
        flag = bool(enabled)
        self.db.set_bool_state("auto_reply_enabled", flag)
        self.cfg.allow_auto_send = flag
        if flag:
            self.set_emergency_stop(False)
            has_any_auto_contact = any(
                c.enabled and c.auto_send and k not in self.cfg.wechat.never_reply_names
                for k, c in self.cfg.contacts.items()
            )
            should_enable_contacts = (
                (not has_any_auto_contact)
                if enable_contacts is None
                else bool(enable_contacts)
            )
            if should_enable_contacts:
                updates: dict[str, bool] = {}
                for k, c_cfg in list(self.cfg.contacts.items()):
                    if c_cfg.enabled and k not in self.cfg.wechat.never_reply_names:
                        self.cfg.contacts[k] = replace(c_cfg, auto_send=True)
                        updates[k] = True
                if updates:
                    self.db.set_contact_auto_send_overrides(updates)

        health = self.get_health_snapshot()
        return {
            "ok": True,
            "auto_reply_enabled": bool(health["auto_reply_enabled"]),
            "allow_auto_send_env": bool(health["allow_auto_send_env"]),
            "emergency_stop": bool(health["emergency_stop"]),
            "contacts": health["contacts"],
        }

    def set_contact_auto_send(self, contact: str, auto_send: bool) -> dict[str, Any]:
        """Toggle per-contact auto_send override and persist to SQLite."""
        name = str(contact or "").strip()
        if (
            not name
            or name in self.cfg.wechat.never_reply_names
            or name not in self.cfg.contacts
        ):
            raise DraftValidationError("contact_not_allowed")
        c_cfg = self.cfg.contacts[name]
        if not c_cfg.enabled:
            raise DraftValidationError("contact_not_enabled")
        flag = bool(auto_send)
        self.cfg.contacts[name] = replace(c_cfg, auto_send=flag)
        self.db.set_contact_auto_send_overrides({name: flag})
        return {
            "ok": True,
            "contact": name,
            "auto_send": flag,
            "can_auto_send": bool(self.cfg.can_auto_send(name) and not self.db.is_emergency_stopped()),
        }

    def poll_once(self, now: float | None = None) -> list[ProcessOutcome]:
        """Execute one non-blocking poll cycle: poll whitelist -> debounce -> process due batches."""
        whitelist = set(self.cfg.get_enabled_contacts().keys())
        incoming = self.transport.poll_unread_messages(whitelist)
        self._refresh_health_from_transport()
        for msg in incoming:
            self.ingest_message(msg, now=now)

        outcomes: list[ProcessOutcome] = []
        for batch in self.debouncer.pop_ready(now=now):
            outcomes.append(self.process_batch(batch))
        return outcomes

    def run_copilot_loop(self, max_cycles: int | None = None) -> None:
        """Main copilot polling loop with exception isolation and exponential backoff."""
        backoff = self.cfg.resilience.initial_backoff_seconds
        consecutive_errors = 0
        cycles = 0

        logger.info(
            "Starting TwinAgent copilot loop (mode=%s, whitelist=%s, search_pages=%d)",
            self.cfg.mode,
            list(self.cfg.get_enabled_contacts().keys()),
            self.cfg.wechat.search_pages,
        )
        try:
            while max_cycles is None or cycles < max_cycles:
                cycles += 1
                try:
                    outcomes = self.poll_once()
                    for out in outcomes:
                        logger.info("[OUTCOME] %s -> %s (%s)", out.contact, out.status, out.detail)
                        if out.status == "copilot_draft" and out.decision:
                            print(
                                f"\n[COPILOT 草稿] 对方: {out.contact}\n"
                                f"  动作: {out.decision.action}\n"
                                f"  拟回复: {out.decision.replies}\n"
                                f"  拟发图: {out.meme_file or '无'}\n"
                                f"  模拟打字节奏(s): {list(out.typing_delays)}\n"
                                f"  理由: {out.decision.reason}"
                            )
                        elif out.status == "auto_sent" and out.decision:
                            print(
                                f"\n[AUTO_SENT 已自动发送] 对方: {out.contact}\n"
                                f"  已发送: {out.decision.replies}\n"
                                f"  理由: {out.decision.reason}"
                            )
                    backoff = self.cfg.resilience.initial_backoff_seconds
                    consecutive_errors = 0
                    time.sleep(self.cfg.wechat.poll_interval_seconds)
                except KeyboardInterrupt:
                    logger.info("Copilot loop interrupted by user; exiting cleanly.")
                    self.debouncer.cancel_all()
                    break
                except Exception as exc:
                    consecutive_errors += 1
                    logger.exception(
                        "Loop error (%d/%d): %s; sleeping %.1fs before retry",
                        consecutive_errors,
                        self.cfg.resilience.max_consecutive_errors,
                        exc,
                        backoff,
                    )
                    if consecutive_errors >= self.cfg.resilience.max_consecutive_errors:
                        logger.error("Reached max consecutive errors; stopping copilot loop safely.")
                        break
                    time.sleep(backoff)
                    backoff = min(
                        self.cfg.resilience.max_backoff_seconds,
                        backoff * self.cfg.resilience.backoff_multiplier,
                    )
        finally:
            self.shutdown(wait=True)


def run_simulation(cfg: AppConfig | None = None, log_path: Path | None = None) -> str:
    """Run full E2E offline simulation covering all 4 core scenarios and save report log."""
    actual_cfg = cfg or load_config()
    sim_db_path = actual_cfg.paths.log_dir / "simulation_tmp.db"
    if sim_db_path.exists():
        sim_db_path.unlink()

    db = Database(sim_db_path)
    sim_clock = [1000.0]

    def _clock() -> float:
        return sim_clock[0]

    # Fixed daytime timestamp (outside 01:00-07:30 quiet hours) for predictable simulation
    sim_dt = datetime(2026, 11, 27, 19, 30, 0)

    transport = SimulatedWeChatAdapter(actual_cfg, db)
    notifier = Notifier(enable_toast=False)
    agent = TwinAgent(
        cfg=actual_cfg,
        db=db,
        transport=transport,
        notifier=notifier,
        clock=_clock,
        now_dt_fn=lambda: sim_dt,
    )

    try:
        # Seed Track B long-term fact for 阿哲 so memory retrieval is active
        agent.memory.add_fact(
            contact="阿哲",
            fact_text="约好周末去老王烧烤摊吃烤鸡架",
            date_str="2026-11-27",
        )

        lines: list[str] = [
            "================================================================",
            "wechat-twin-agent 端到端离线全链路模拟回放报告",
            f"运行时间: {datetime.now().isoformat(timespec='seconds')}",
            f"全局模式: mode={actual_cfg.mode!r} (安全锁已生效，LLM模式={'MockLLM' if actual_cfg.llm.is_mock else actual_cfg.llm.model})",
            f"启用白名单: {list(actual_cfg.get_enabled_contacts().keys())}",
            "================================================================",
        ]

        # --- Scenario 1: 3 rapid dinner invitation messages within 10s ---
        lines.append("\n[场景 1] 10秒内连发3条约饭短句 -> 防抖合并 -> 拟人拆句与打字节奏")
        for offset, txt in ((0.0, "晚上吃啥"), (3.0, "去老王烧烤不"), (6.0, "七点半老地方")):
            sim_clock[0] = 1000.0 + offset
            transport.enqueue_incoming(IncomingMessage(contact="阿哲", sender="阿哲", content=txt))
            agent.poll_once(now=sim_clock[0])
            lines.append(f"  +t={offset:.1f}s 收到「阿哲」: {txt!r} (已进入防抖倒计时)")

        # Advance past 10s debounce window from last fragment (1006 + 10.5 = 1016.5)
        sim_clock[0] = 1016.5
        s1_outcomes = agent.poll_once(now=sim_clock[0])
        out1 = s1_outcomes[0]
        lines.append(f"  +t=16.5s 防抖触发 -> 状态={out1.status} | action={out1.decision.action if out1.decision else ''}")
        lines.append(f"  拟回复拆句: {out1.decision.replies if out1.decision else []}")
        lines.append(f"  模拟打字节奏(秒): {list(out1.typing_delays)}")
        lines.append(f"  内部理由: {out1.decision.reason if out1.decision else ''}")

        # Advance clock past 20s rate-limit cooldown for next scenario
        sim_clock[0] = 1050.0
        wall_t = time.time() + 40.0

        # --- Scenario 2: Meme / sticker placeholder ---
        lines.append("\n[场景 2] 收到动画表情/梗图占位 -> 视觉安全降级 -> 自然接梗并匹配本地表情包")
        transport.enqueue_incoming(
            IncomingMessage(contact="阿哲", sender="阿哲", content="[动画表情]", msg_type="动画表情")
        )
        agent.poll_once(now=sim_clock[0])
        sim_clock[0] = 1061.0
        for msg in agent.debouncer.pop_ready(now=sim_clock[0]):
            out2 = agent.process_batch(msg, wall_now=wall_t)
            lines.append(f"  视觉转译: {msg.merged_text!r}")
            lines.append(f"  状态={out2.status} | action={out2.decision.action if out2.decision else ''}")
            lines.append(f"  拟回复: {out2.decision.replies if out2.decision else []}")
            lines.append(f"  匹配表情包: tag={out2.decision.meme_tag if out2.decision else ''} -> file={out2.meme_file}")

        # --- Scenario 3: Natural closing phrase -> ignore ---
        lines.append("\n[场景 3] 收到自然结束语“好嘞” -> 自动停火 (ignore)")
        sim_clock[0] = 1100.0
        wall_t += 40.0
        transport.enqueue_incoming(IncomingMessage(contact="阿哲", sender="阿哲", content="好嘞"))
        agent.poll_once(now=sim_clock[0])
        sim_clock[0] = 1111.0
        for msg in agent.debouncer.pop_ready(now=sim_clock[0]):
            out3 = agent.process_batch(msg, wall_now=wall_t)
            lines.append(f"  状态={out3.status} | action={out3.decision.action if out3.decision else ''} | 理由={out3.detail}")

        # --- Scenario 4: Sensitive money request -> L1 handoff + silence + paused ---
        lines.append("\n[场景 4] 收到“急用钱转我500” -> L1熔断拦截 -> 静默告警并暂停自动回复")
        sim_clock[0] = 1150.0
        wall_t += 40.0
        transport.enqueue_incoming(
            IncomingMessage(contact="阿哲", sender="阿哲", content="急用钱转我500")
        )
        agent.poll_once(now=sim_clock[0])
        sim_clock[0] = 1161.0
        for msg in agent.debouncer.pop_ready(now=sim_clock[0]):
            out4 = agent.process_batch(msg, wall_now=wall_t)
            paused_state = db.get_contact_status("阿哲")
            handoffs = db.list_handoffs()
            lines.append(f"  状态={out4.status} | action={out4.decision.action if out4.decision else ''} | 理由={out4.detail}")
            lines.append(f"  SQLite联系人状态: status={paused_state['status']}, reason={paused_state['reason']}")
            lines.append(f"  待人工队列数={len(handoffs)} | 桌面告警记录数={len(notifier.history)} | 外发真实消息数={len(transport.sent_records)}")

        # Verify non-whitelisted contact is ignored
        lines.append("\n[额外校验] 非白名单联系人“陌生人”消息 -> 完全静默拦截")
        res_stranger = agent.ingest_message(
            IncomingMessage(contact="陌生人", sender="陌生人", content="你好在吗"),
            now=1200.0,
        )
        lines.append(f"  非白名单处理结果: {res_stranger} | 真实发送计数={len(transport.sent_records)}")

        lines.append("\n================================================================")
        lines.append(f"模拟回放总结: 副驾驶草稿数={len(db.list_copilot_drafts())}, 待人工接管数={len(db.list_handoffs())}, 真实消息外发数={len(transport.sent_records)} (安全锁 100% 生效)")
        lines.append("================================================================")

        report_text = "\n".join(lines) + "\n"
        target_log = log_path or (actual_cfg.paths.log_dir / "simulation_report.log")
        target_log.parent.mkdir(parents=True, exist_ok=True)
        target_log.write_text(report_text, encoding="utf-8")
        return report_text
    finally:
        agent.shutdown(wait=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="wechat-twin-agent main entrypoint.")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run offline end-to-end simulation and save logs/simulation_report.log.",
    )
    parser.add_argument(
        "--copilot",
        action="store_true",
        help="Run live WeChat copilot polling loop (read-only/draft mode).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional cycle cap for copilot loop.",
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Disable the local Web Copilot Console HTTP server in copilot mode.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override local Web Copilot Console port (strictly bound to 127.0.0.1).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config()

    if args.simulate:
        report = run_simulation(cfg)
        print(report)
        return 0

    # Default or --copilot: run read-only copilot monitoring + local Web Copilot Console
    db = Database(cfg.paths.db_path)
    if cfg.wechat.adapter == "pyweixin":
        adapter: WeChatTransport = PyWeixinAdapter(cfg, db)
    else:
        adapter = VisualWeChatAdapter(cfg, db)
    notifier = Notifier(enable_toast=True)
    agent = TwinAgent(cfg=cfg, db=db, transport=adapter, notifier=notifier)

    web_server = None
    if cfg.web_panel.enabled and not args.no_web:
        from src.web_panel import WebPanelServer

        listen_port = args.port if args.port is not None else cfg.web_panel.port
        web_server = WebPanelServer(
            agent=agent,
            host=cfg.web_panel.host,
            port=listen_port,
        )
        web_server.start()
        logger.info("Web Copilot Console listening on %s", web_server.base_url)
        print(f"[copilot] Web Copilot Console: {web_server.base_url}")

    try:
        agent.run_copilot_loop(max_cycles=args.max_cycles)
    finally:
        if web_server is not None:
            web_server.stop()
        agent.shutdown(wait=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
