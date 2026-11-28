"""Main orchestrator for copilot listening mode and full E2E offline simulation."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.config import AppConfig, LOCKED_MODE, PROJECT_ROOT, is_in_quiet_hours, load_config
from src.db import Database
from src.debounce import AggregatedBatch, MessageDebouncer
from src.guardrail import (
    check_l1,
    check_rate_limit,
    is_natural_end_phrase,
    is_self_message,
    trigger_handoff,
)
from src.llm_client import LLMClient, LLMDecision
from src.memory import MemoryManager
from src.notifier import Notifier
from src.prompt_builder import build_messages, compute_typing_delays
from src.vision import MemeLibrary, VisionService
from src.visual_adapter import VisualWeChatAdapter
from src.wechat_adapter import (
    IncomingMessage,
    PyWeixinAdapter,
    SimulatedWeChatAdapter,
    WeChatTransport,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessOutcome:
    contact: str
    status: str  # "copilot_draft" | "handoff" | "ignore" | "quiet_hours" | "paused" | "rate_limited" | "duplicate" | "filtered"
    decision: LLMDecision | None = None
    typing_delays: tuple[float, ...] = ()
    meme_file: str = ""
    detail: str = ""


class TwinAgent:
    """High-reliability WeChat digital twin orchestrator (locked to copilot mode)."""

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
        self.memory = MemoryManager(db=db, profiles_dir=cfg.paths.profiles_dir, cfg=cfg.memory)
        self.vision = VisionService(cfg.llm)
        self.memes = MemeLibrary(cfg.paths.memes_index, project_root=PROJECT_ROOT)
        self._clock = clock or time.monotonic
        self._now_dt_fn = now_dt_fn or datetime.now
        self.debouncer = MessageDebouncer(
            default_window=cfg.debounce.default_seconds,
            clock=self._clock,
        )

    def ingest_message(self, msg: IncomingMessage, now: float | None = None) -> str:
        """Filter non-whitelisted / self / duplicate messages and enqueue into debouncer."""
        if is_self_message(msg.sender, is_self=msg.is_self):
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
        """Evaluate L1/quiet-hours/rate-limit/L2 on an aggregated debounce batch."""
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

        contact_cfg = self.cfg.contacts[contact]
        ctx = self.memory.build_context(
            contact=contact,
            query=batch.merged_text,
            profile_filename=contact_cfg.profile,
        )
        available_tags = [tag for m in self.memes.entries for tag in m.tags[:1]]
        prompt_msgs = build_messages(
            ctx=ctx,
            incoming_text=batch.merged_text,
            allow_meme=contact_cfg.allow_meme,
            available_meme_tags=available_tags,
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

        # Global safety lock: mode is ALWAYS "copilot" (read-only / draft mode)
        self.db.save_copilot_draft(
            contact=contact,
            incoming_text=batch.merged_text,
            action=decision.action,
            replies=decision.replies,
            meme_tag=decision.meme_tag,
            reason=decision.reason,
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

    def poll_once(self, now: float | None = None) -> list[ProcessOutcome]:
        """Execute one non-blocking poll cycle: poll whitelist -> debounce -> process due batches."""
        whitelist = set(self.cfg.get_enabled_contacts().keys())
        incoming = self.transport.poll_unread_messages(whitelist)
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

    # Default or --copilot: run read-only copilot monitoring
    db = Database(cfg.paths.db_path)
    if cfg.wechat.adapter == "pyweixin":
        adapter: WeChatTransport = PyWeixinAdapter(cfg, db)
    else:
        adapter = VisualWeChatAdapter(cfg, db)
    notifier = Notifier(enable_toast=True)
    agent = TwinAgent(cfg=cfg, db=db, transport=adapter, notifier=notifier)
    agent.run_copilot_loop(max_cycles=args.max_cycles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
