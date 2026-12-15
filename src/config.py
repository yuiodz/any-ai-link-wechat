"""Configuration loader with hard-locked copilot safety enforcement."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

LOCKED_MODE = "copilot"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class SafetyLockError(RuntimeError):
    """Raised when an operation attempts to bypass the global copilot safety lock."""


@dataclass(frozen=True)
class WebPanelConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8765

    def __post_init__(self) -> None:
        normalized_host = str(self.host or "").strip()
        if normalized_host not in LOOPBACK_HOSTS:
            logger.warning(
                "Non-loopback web_panel.host %r blocked; forcing '127.0.0.1'.",
                self.host,
            )
            object.__setattr__(self, "host", "127.0.0.1")
        elif normalized_host != self.host:
            object.__setattr__(self, "host", normalized_host)


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = "deepseek-chat"
    vision_model: str = ""

    @property
    def is_mock(self) -> bool:
        return not bool(self.api_key.strip())

    @property
    def has_vision(self) -> bool:
        return bool(self.api_key.strip() and self.vision_model.strip())


@dataclass(frozen=True)
class WeChatConfig:
    adapter: str = "visual"
    search_pages: int = 0
    max_session_pages: int = 0
    poll_interval_seconds: float = 2.0
    send_delay_seconds: float = 0.25
    window_verify_exact: bool = True
    never_reply_names: tuple[str, ...] = (
        "微信团队",
        "微信支付",
        "订阅号",
        "腾讯新闻",
        "服务通知",
        "微信游戏",
        "公众号",
        "服务号",
        "文件传输助手",
    )
    idle_guard_enabled: bool = True
    idle_guard_seconds: float = 8.0
    park_session: str = "文件传输助手"
    clipboard_restore_delay_seconds: float = 0.3
    self_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelativeRect:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class VisualLayoutConfig:
    session_list: RelativeRect = field(default_factory=lambda: RelativeRect(0.068, 0.115, 0.335, 0.945))
    chat_title: RelativeRect = field(default_factory=lambda: RelativeRect(0.335, 0.056, 0.840, 0.115))
    chat_history: RelativeRect = field(default_factory=lambda: RelativeRect(0.335, 0.120, 0.988, 0.758))
    input_area: RelativeRect = field(default_factory=lambda: RelativeRect(0.335, 0.762, 0.988, 0.955))
    input_click_x: float = 0.600
    input_click_y: float = 0.845
    pinned_slots: int = 5
    slot_height_ratio: float = 0.100
    min_red_pixels: int = 12
    chat_diff_threshold: float = 4.0
    green_min_g: int = 105
    green_min_g_minus_r: int = 28
    green_min_g_minus_b: int = 28
    green_min_row_pixels: int = 18
    green_scan_start_x_ratio: float = 0.40
    image_block_min_width: int = 40
    image_block_min_height: int = 40
    image_scan_x1_ratio: float = 0.11
    image_scan_x2_ratio: float = 0.74
    bg_color_tolerance: int = 24
    multiselect_keywords: tuple[str, ...] = ("逐条转发", "合并转发")
    right_avatar_x1_ratio: float = 0.88
    right_avatar_x2_ratio: float = 0.99
    right_avatar_min_size: int = 24
    right_avatar_min_width: int = 16
    system_bar_x_center_min_ratio: float = 0.25
    system_bar_x_center_max_ratio: float = 0.75
    segment_interrupt_bottom_ratio: float = 0.35


@dataclass(frozen=True)
class DebounceConfig:
    min_seconds: float = 8.0
    max_seconds: float = 15.0
    default_seconds: float = 10.0


@dataclass(frozen=True)
class QuietHoursConfig:
    enabled: bool = True
    start: str = "01:00"
    end: str = "07:30"
    action: str = "record_only"


@dataclass(frozen=True)
class RateLimitConfig:
    max_replies_per_hour: int = 12
    cooldown_seconds: float = 20.0
    dedup_window_seconds: float = 300.0


@dataclass(frozen=True)
class TypingConfig:
    base_delay_min: float = 2.0
    base_delay_max: float = 5.0
    per_char_seconds: float = 0.14
    inter_sentence_min: float = 1.5
    inter_sentence_max: float = 3.0
    max_sentences: int = 3


@dataclass(frozen=True)
class GuardrailConfig:
    l1_sensitive_keywords: tuple[str, ...] = ()
    l1_sensitive_tags: tuple[str, ...] = ()
    l1_sensitive_types: tuple[str, ...] = ()
    end_phrases: tuple[str, ...] = ()
    special_handoff_types: tuple[str, ...] = ("语音通话", "视频通话", "文件", "位置", "视频号")
    special_handoff_tags: tuple[str, ...] = ("语音通话", "[文件]", "[位置]", "[视频号]")
    voice_policy: str = "ask_followup"
    voice_followup_replies: tuple[str, ...] = ("刚没方便听 打字说",)


@dataclass(frozen=True)
class MemoryConfig:
    short_term_turns: int = 15
    summary_trigger_turns: int = 6
    fact_top_k: int = 5
    async_fact_extraction: bool = True
    fact_extract_trigger_turns: int = 6
    style_feedback_limit: int = 5


@dataclass(frozen=True)
class ResilienceConfig:
    initial_backoff_seconds: float = 2.0
    max_backoff_seconds: float = 60.0
    backoff_multiplier: float = 2.0
    max_consecutive_errors: int = 10


@dataclass(frozen=True)
class PathsConfig:
    db_path: Path = PROJECT_ROOT / "data" / "app.db"
    profiles_dir: Path = PROJECT_ROOT / "data" / "profiles"
    memes_index: Path = PROJECT_ROOT / "data" / "memes" / "index.yaml"
    log_dir: Path = PROJECT_ROOT / "logs"


@dataclass(frozen=True)
class ContactConfig:
    name: str
    enabled: bool = False
    pinned: bool = False
    relationship: str = ""
    profile: str = ""
    debounce_seconds: float = 10.0
    allow_meme: bool = True
    notes: str = ""
    auto_send: bool = False
    voice_policy: str = ""


@dataclass
class AppConfig:
    mode: str = LOCKED_MODE
    llm: LLMConfig = field(default_factory=LLMConfig)
    wechat: WeChatConfig = field(default_factory=WeChatConfig)
    debounce: DebounceConfig = field(default_factory=DebounceConfig)
    quiet_hours: QuietHoursConfig = field(default_factory=QuietHoursConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    typing: TypingConfig = field(default_factory=TypingConfig)
    guardrail: GuardrailConfig = field(default_factory=GuardrailConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    resilience: ResilienceConfig = field(default_factory=ResilienceConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    visual_layout: VisualLayoutConfig = field(default_factory=VisualLayoutConfig)
    contacts: dict[str, ContactConfig] = field(default_factory=dict)
    web_panel: WebPanelConfig = field(default_factory=WebPanelConfig)
    allow_auto_send: bool = False
    emergency_stop: bool = False

    def get_enabled_contacts(self) -> dict[str, ContactConfig]:
        """Return only explicitly whitelisted and enabled contacts."""
        return {k: v for k, v in self.contacts.items() if v.enabled}

    def is_contact_allowed(self, contact: str) -> bool:
        """Check whether a contact is explicitly enabled in whitelist and not system-blocked."""
        if not contact or contact in self.wechat.never_reply_names:
            return False
        cfg = self.contacts.get(contact)
        return bool(cfg and cfg.enabled)

    def can_auto_send(self, contact: str) -> bool:
        """Return True iff dual-lock (env + per-contact), whitelist, and non-emergency-stop hold."""
        if not self.allow_auto_send or self.emergency_stop:
            return False
        if not self.is_contact_allowed(contact):
            return False
        cfg = self.contacts.get(contact)
        return bool(cfg and cfg.auto_send)


def _resolve_path(root: Path, raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p).resolve()


def _parse_hhmm(value: str) -> dtime:
    parts = value.strip().split(":")
    return dtime(hour=int(parts[0]), minute=int(parts[1]))


def is_in_quiet_hours(now: datetime | None, cfg: QuietHoursConfig) -> bool:
    """Return True if the given time falls inside configured quiet hours."""
    if not cfg.enabled:
        return False
    current_dt = now or datetime.now()
    current = current_dt.time()
    start = _parse_hhmm(cfg.start)
    end = _parse_hhmm(cfg.end)
    if start <= end:
        return start <= current < end
    # Crosses midnight, e.g. 23:30 - 07:30
    return current >= start or current < end


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary onto base without mutating inputs."""
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(val, dict):
            merged[key] = _deep_merge_dicts(existing, val)
        else:
            merged[key] = val
    return merged


def load_config(
    project_root: Path | None = None,
    settings_path: Path | None = None,
    contacts_path: Path | None = None,
    env_path: Path | None = None,
) -> AppConfig:
    """Load configuration from .env, settings(.local).yaml, and contacts(.local).yaml with copilot hard lock."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    actual_env = env_path or (root / ".env")
    if actual_env.exists():
        load_dotenv(dotenv_path=actual_env, override=False)

    ignore_local = (
        project_root is None
        and os.environ.get("WECHAT_TWIN_IGNORE_LOCAL_CONFIG", "").strip() == "1"
    )
    settings_raw = _load_yaml(settings_path or (root / "config" / "settings.yaml"))
    if settings_path is None and not ignore_local:
        settings_local = _load_yaml(root / "config" / "settings.local.yaml")
        if settings_local:
            settings_raw = _deep_merge_dicts(settings_raw, settings_local)

    contacts_raw = _load_yaml(contacts_path or (root / "config" / "contacts.yaml"))
    if contacts_path is None and not ignore_local:
        contacts_local = _load_yaml(root / "config" / "contacts.local.yaml")
        if contacts_local:
            contacts_raw = _deep_merge_dicts(contacts_raw, contacts_local)

    requested_mode = str(
        os.environ.get("TWIN_MODE") or settings_raw.get("mode") or LOCKED_MODE
    ).strip().lower()
    if requested_mode != LOCKED_MODE:
        logger.warning(
            "Requested mode %r blocked by global safety lock; forcing mode=%r.",
            requested_mode,
            LOCKED_MODE,
        )

    llm_cfg = LLMConfig(
        base_url=os.environ.get("LLM_BASE_URL", "").strip(),
        api_key=os.environ.get("LLM_API_KEY", "").strip(),
        model=os.environ.get("LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat",
        vision_model=os.environ.get("VISION_MODEL", "").strip(),
    )

    wc = settings_raw.get("wechat", {})
    if not isinstance(wc, dict):
        wc = {}
    wechat_cfg = WeChatConfig(
        adapter=str(wc.get("adapter", "visual")).strip().lower() or "visual",
        search_pages=int(wc.get("search_pages", 0)),
        max_session_pages=int(wc.get("max_session_pages", 0)),
        poll_interval_seconds=float(wc.get("poll_interval_seconds", 2.0)),
        send_delay_seconds=float(wc.get("send_delay_seconds", 0.25)),
        window_verify_exact=bool(wc.get("window_verify_exact", True)),
        never_reply_names=tuple(wc.get("never_reply_names", WeChatConfig.never_reply_names)),
        idle_guard_enabled=bool(wc.get("idle_guard_enabled", True)),
        idle_guard_seconds=float(wc.get("idle_guard_seconds", 8.0)),
        park_session=str(wc.get("park_session", "文件传输助手")).strip(),
        clipboard_restore_delay_seconds=float(wc.get("clipboard_restore_delay_seconds", 0.3)),
        self_names=tuple(str(x).strip() for x in (wc.get("self_names") or ()) if str(x).strip()),
    )

    wp_raw = settings_raw.get("web_panel", {})
    if not isinstance(wp_raw, dict):
        wp_raw = {}
    wp_host = str(wp_raw.get("host", "127.0.0.1")).strip() or "127.0.0.1"
    if wp_host not in LOOPBACK_HOSTS:
        logger.warning(
            "Requested non-loopback web_panel.host %r blocked; forcing '127.0.0.1'.",
            wp_host,
        )
        wp_host = "127.0.0.1"
    try:
        wp_port = int(wp_raw.get("port", 8765))
    except (TypeError, ValueError):
        wp_port = 8765
    if not (1 <= wp_port <= 65535):
        wp_port = 8765
    env_port_raw = os.environ.get("WEB_PANEL_PORT", "").strip()
    if env_port_raw:
        try:
            env_port = int(env_port_raw)
            if 1 <= env_port <= 65535:
                wp_port = env_port
            else:
                logger.warning("WEB_PANEL_PORT=%r out of 1..65535; ignoring.", env_port_raw)
        except ValueError:
            logger.warning("Invalid WEB_PANEL_PORT=%r; ignoring.", env_port_raw)
    web_panel_cfg = WebPanelConfig(
        enabled=bool(wp_raw.get("enabled", True)),
        host=wp_host,
        port=wp_port,
    )

    allow_auto_send = os.environ.get("ALLOW_AUTO_SEND", "").strip().lower() == "true"

    db_raw = settings_raw.get("debounce", {})
    debounce_cfg = DebounceConfig(
        min_seconds=float(db_raw.get("min_seconds", 8.0)),
        max_seconds=float(db_raw.get("max_seconds", 15.0)),
        default_seconds=float(db_raw.get("default_seconds", 10.0)),
    )

    qh_raw = settings_raw.get("quiet_hours", {})
    quiet_cfg = QuietHoursConfig(
        enabled=bool(qh_raw.get("enabled", True)),
        start=str(qh_raw.get("start", "01:00")),
        end=str(qh_raw.get("end", "07:30")),
        action=str(qh_raw.get("action", "record_only")),
    )

    rl_raw = settings_raw.get("rate_limit", {})
    rate_cfg = RateLimitConfig(
        max_replies_per_hour=int(rl_raw.get("max_replies_per_hour", 12)),
        cooldown_seconds=float(rl_raw.get("cooldown_seconds", 20.0)),
        dedup_window_seconds=float(rl_raw.get("dedup_window_seconds", 300.0)),
    )

    tp_raw = settings_raw.get("typing", {})
    typing_cfg = TypingConfig(
        base_delay_min=float(tp_raw.get("base_delay_min", 2.0)),
        base_delay_max=float(tp_raw.get("base_delay_max", 5.0)),
        per_char_seconds=float(tp_raw.get("per_char_seconds", 0.14)),
        inter_sentence_min=float(tp_raw.get("inter_sentence_min", 1.5)),
        inter_sentence_max=float(tp_raw.get("inter_sentence_max", 3.0)),
        max_sentences=int(tp_raw.get("max_sentences", 3)),
    )

    gr_raw = settings_raw.get("guardrail", {})
    if not isinstance(gr_raw, dict):
        gr_raw = {}
    guardrail_cfg = GuardrailConfig(
        l1_sensitive_keywords=tuple(gr_raw.get("l1_sensitive_keywords", ())),
        l1_sensitive_tags=tuple(gr_raw.get("l1_sensitive_tags", ())),
        l1_sensitive_types=tuple(gr_raw.get("l1_sensitive_types", ())),
        end_phrases=tuple(gr_raw.get("end_phrases", ())),
        special_handoff_types=tuple(
            gr_raw.get("special_handoff_types", GuardrailConfig.special_handoff_types)
        ),
        special_handoff_tags=tuple(
            gr_raw.get("special_handoff_tags", GuardrailConfig.special_handoff_tags)
        ),
        voice_policy=str(gr_raw.get("voice_policy", "ask_followup")).strip() or "ask_followup",
        voice_followup_replies=tuple(
            gr_raw.get("voice_followup_replies", GuardrailConfig.voice_followup_replies)
        ),
    )

    mem_raw = settings_raw.get("memory", {})
    if not isinstance(mem_raw, dict):
        mem_raw = {}
    summary_trigger_turns = int(mem_raw.get("summary_trigger_turns", 6))
    fact_extract_trigger_turns = int(
        mem_raw.get("fact_extract_trigger_turns", summary_trigger_turns)
    )
    memory_cfg = MemoryConfig(
        short_term_turns=int(mem_raw.get("short_term_turns", 15)),
        summary_trigger_turns=summary_trigger_turns,
        fact_top_k=int(mem_raw.get("fact_top_k", 5)),
        async_fact_extraction=bool(mem_raw.get("async_fact_extraction", True)),
        fact_extract_trigger_turns=fact_extract_trigger_turns,
        style_feedback_limit=int(mem_raw.get("style_feedback_limit", 5)),
    )

    res_raw = settings_raw.get("resilience", {})
    resilience_cfg = ResilienceConfig(
        initial_backoff_seconds=float(res_raw.get("initial_backoff_seconds", 2.0)),
        max_backoff_seconds=float(res_raw.get("max_backoff_seconds", 60.0)),
        backoff_multiplier=float(res_raw.get("backoff_multiplier", 2.0)),
        max_consecutive_errors=int(res_raw.get("max_consecutive_errors", 10)),
    )

    p_raw = settings_raw.get("paths", {})
    paths_cfg = PathsConfig(
        db_path=_resolve_path(root, p_raw.get("db_path", "data/app.db")),
        profiles_dir=_resolve_path(root, p_raw.get("profiles_dir", "data/profiles")),
        memes_index=_resolve_path(root, p_raw.get("memes_index", "data/memes/index.yaml")),
        log_dir=_resolve_path(root, p_raw.get("log_dir", "logs")),
    )

    vl_raw = _load_yaml(root / "config" / "visual_layout.yaml")
    vl_reg = vl_raw.get("regions", {})
    vl_det = vl_raw.get("detection", {})

    def _rect(key: str, default: RelativeRect) -> RelativeRect:
        item = vl_reg.get(key)
        if not isinstance(item, dict):
            return default
        return RelativeRect(
            x1=float(item.get("x1", default.x1)),
            y1=float(item.get("y1", default.y1)),
            x2=float(item.get("x2", default.x2)),
            y2=float(item.get("y2", default.y2)),
        )

    ic = vl_reg.get("input_click", {}) if isinstance(vl_reg.get("input_click"), dict) else {}
    visual_layout = VisualLayoutConfig(
        session_list=_rect("session_list", VisualLayoutConfig().session_list),
        chat_title=_rect("chat_title", VisualLayoutConfig().chat_title),
        chat_history=_rect("chat_history", VisualLayoutConfig().chat_history),
        input_area=_rect("input_area", VisualLayoutConfig().input_area),
        input_click_x=float(ic.get("x", 0.600)),
        input_click_y=float(ic.get("y", 0.845)),
        pinned_slots=int(vl_det.get("pinned_slots", 5)),
        slot_height_ratio=float(vl_det.get("slot_height_ratio", 0.100)),
        min_red_pixels=int(vl_det.get("min_red_pixels", 12)),
        chat_diff_threshold=float(vl_det.get("chat_diff_threshold", 4.0)),
        green_min_g=int(vl_det.get("green_min_g", 105)),
        green_min_g_minus_r=int(vl_det.get("green_min_g_minus_r", 28)),
        green_min_g_minus_b=int(vl_det.get("green_min_g_minus_b", 28)),
        green_min_row_pixels=int(vl_det.get("green_min_row_pixels", 18)),
        green_scan_start_x_ratio=float(vl_det.get("green_scan_start_x_ratio", 0.40)),
        image_block_min_width=int(vl_det.get("image_block_min_width", 40)),
        image_block_min_height=int(vl_det.get("image_block_min_height", 40)),
        image_scan_x1_ratio=float(vl_det.get("image_scan_x1_ratio", 0.11)),
        image_scan_x2_ratio=float(vl_det.get("image_scan_x2_ratio", 0.74)),
        bg_color_tolerance=int(vl_det.get("bg_color_tolerance", 24)),
        multiselect_keywords=tuple(
            vl_det.get("multiselect_keywords", ("逐条转发", "合并转发"))
        ),
        right_avatar_x1_ratio=float(vl_det.get("right_avatar_x1_ratio", 0.88)),
        right_avatar_x2_ratio=float(vl_det.get("right_avatar_x2_ratio", 0.99)),
        right_avatar_min_size=int(vl_det.get("right_avatar_min_size", 24)),
        right_avatar_min_width=int(vl_det.get("right_avatar_min_width", 16)),
        system_bar_x_center_min_ratio=float(vl_det.get("system_bar_x_center_min_ratio", 0.25)),
        system_bar_x_center_max_ratio=float(vl_det.get("system_bar_x_center_max_ratio", 0.75)),
        segment_interrupt_bottom_ratio=float(vl_det.get("segment_interrupt_bottom_ratio", 0.35)),
    )

    contacts_map: dict[str, ContactConfig] = {}
    for name, cdata in (contacts_raw.get("contacts") or {}).items():
        if not isinstance(cdata, dict):
            continue
        raw_deb = float(cdata.get("debounce_seconds", debounce_cfg.default_seconds))
        clamped_deb = max(debounce_cfg.min_seconds, min(debounce_cfg.max_seconds, raw_deb))
        contacts_map[str(name)] = ContactConfig(
            name=str(name),
            enabled=bool(cdata.get("enabled", False)),
            pinned=bool(cdata.get("pinned", False)),
            relationship=str(cdata.get("relationship", "")),
            profile=str(cdata.get("profile", f"{name}.yaml")),
            debounce_seconds=clamped_deb,
            allow_meme=bool(cdata.get("allow_meme", True)),
            notes=str(cdata.get("notes", "")),
            auto_send=bool(cdata.get("auto_send", False)),
            voice_policy=str(cdata.get("voice_policy", "")).strip(),
        )

    return AppConfig(
        mode=LOCKED_MODE,
        llm=llm_cfg,
        wechat=wechat_cfg,
        debounce=debounce_cfg,
        quiet_hours=quiet_cfg,
        rate_limit=rate_cfg,
        typing=typing_cfg,
        guardrail=guardrail_cfg,
        memory=memory_cfg,
        resilience=resilience_cfg,
        paths=paths_cfg,
        visual_layout=visual_layout,
        contacts=contacts_map,
        web_panel=web_panel_cfg,
        allow_auto_send=allow_auto_send,
        emergency_stop=False,
    )
