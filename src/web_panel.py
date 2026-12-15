"""Local-only 127.0.0.1 Web Copilot Console (stdlib ThreadingHTTPServer + single-file HTML/CSS/JS)."""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.main import (
    DraftConflictError,
    DraftNotFoundError,
    DraftSendDeferredError,
    DraftValidationError,
    TwinAgent,
)

logger = logging.getLogger(__name__)

_MIME_OVERRIDES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

_DRAFT_ACTION_RE = re.compile(r"^/api/drafts/(\d+)/(approve|regenerate|discard)$")
_HANDOFF_RESOLVE_RE = re.compile(r"^/api/handoffs/(\d+)/resolve$")
_CONTACT_UNPAUSE_RE = re.compile(r"^/api/contacts/([^/]+)/unpause$")
_CONTACT_AUTOSEND_RE = re.compile(r"^/api/contacts/([^/]+)/auto-send$")


def _enrich_draft(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    item = dict(row)
    try:
        item["replies"] = json.loads(item.get("replies_json") or "[]")
    except Exception:
        item["replies"] = []
    try:
        raw_edited = item.get("edited_replies_json") or ""
        item["edited_replies"] = json.loads(raw_edited) if raw_edited else []
    except Exception:
        item["edited_replies"] = []
    try:
        raw_diff = item.get("diff_summary") or ""
        item["diff"] = json.loads(raw_diff) if raw_diff else None
    except Exception:
        item["diff"] = None
    return item


class _LoopbackThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        agent: TwinAgent,
    ) -> None:
        self.agent = agent
        super().__init__(server_address, RequestHandlerClass)


class _CopilotRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("WebPanel %s - %s", self.address_string(), format % args)

    @property
    def agent(self) -> TwinAgent:
        return self.server.agent  # type: ignore[attr-defined]

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> tuple[bool, dict[str, Any]]:
        raw_len = self.headers.get("Content-Length", "0").strip()
        try:
            length = int(raw_len)
        except ValueError:
            return False, {}
        if length <= 0:
            return True, {}
        if length > 2 * 1024 * 1024:
            return False, {}
        raw_bytes = self.rfile.read(length)
        if not raw_bytes.strip():
            return True, {}
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            return False, {}
        if not isinstance(parsed, dict):
            return False, {}
        return True, parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

        if path == "/":
            self._send_bytes(200, "text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8"))
            return

        if path == "/api/health":
            self._send_json(200, self.agent.get_health_snapshot())
            return

        if path == "/api/state":
            health = self.agent.get_health_snapshot()
            drafts = [
                _enrich_draft(r) for r in self.agent.db.list_copilot_drafts()
            ]
            handoffs = self.agent.db.list_handoffs(status=None)
            self._send_json(
                200,
                {
                    "health": health,
                    "drafts": drafts,
                    "handoffs": handoffs,
                    "contacts": health["contacts"],
                    "emergency_stop": health["emergency_stop"],
                },
            )
            return

        if path == "/api/drafts":
            status_param = (query.get("status", [""])[0] or "").strip() or None
            drafts = [
                _enrich_draft(r)
                for r in self.agent.db.list_copilot_drafts(status=status_param)
            ]
            self._send_json(200, {"drafts": drafts})
            return

        if path == "/api/handoffs":
            if "status" in query:
                raw_st = query["status"][0].strip()
                st_filter = None if (not raw_st or raw_st == "all") else raw_st
            else:
                st_filter = None
            handoffs = self.agent.db.list_handoffs(status=st_filter)
            self._send_json(200, {"handoffs": handoffs})
            return

        if path == "/api/meme":
            tag = (query.get("tag", [""])[0] or "").strip()
            if not tag:
                self._send_json(404, {"ok": False, "error": "meme_not_found"})
                return
            matched = self.agent.memes.match(tag, require_existing_file=True)
            if matched is None:
                self._send_json(404, {"ok": False, "error": "meme_not_found"})
                return
            memes_root = self.agent.cfg.paths.memes_index.parent.resolve()
            resolved_path = Path(matched.file_path).resolve()
            if not resolved_path.is_relative_to(memes_root) or not resolved_path.is_file():
                self._send_json(404, {"ok": False, "error": "meme_not_found"})
                return
            suffix = resolved_path.suffix.lower()
            ctype = _MIME_OVERRIDES.get(
                suffix,
                mimetypes.guess_type(str(resolved_path))[0] or "application/octet-stream",
            )
            self._send_bytes(200, ctype, resolved_path.read_bytes())
            return

        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        ok_json, body = self._read_json_body()
        if not ok_json:
            self._send_json(400, {"ok": False, "error": "invalid_json"})
            return

        m_draft = _DRAFT_ACTION_RE.match(path)
        if m_draft:
            draft_id = int(m_draft.group(1))
            action = m_draft.group(2)
            if action == "approve":
                edited_replies: list[str] | None = None
                if "replies" in body and body["replies"] is not None:
                    raw_rep = body["replies"]
                    if isinstance(raw_rep, list):
                        edited_replies = [str(item) for item in raw_rep]
                    elif isinstance(raw_rep, str):
                        edited_replies = [line for line in raw_rep.splitlines()]
                    else:
                        self._send_json(400, {"ok": False, "error": "invalid_replies_field"})
                        return
                try:
                    result = self.agent.approve_and_send_draft(
                        draft_id, edited_replies=edited_replies
                    )
                    result["draft"] = _enrich_draft(result.get("draft"))
                    self._send_json(200, result)
                except DraftNotFoundError:
                    self._send_json(404, {"ok": False, "error": "draft_not_found"})
                except DraftConflictError:
                    self._send_json(409, {"ok": False, "error": "draft_not_pending"})
                except DraftValidationError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                except DraftSendDeferredError as exc:
                    self._send_json(409, {"ok": False, "error": str(exc)})
                return

            if action == "regenerate":
                instruction = str(body.get("instruction") or "")
                try:
                    result = self.agent.regenerate_draft(draft_id, instruction=instruction)
                    result["draft"] = _enrich_draft(result.get("draft"))
                    self._send_json(200, result)
                except DraftNotFoundError:
                    self._send_json(404, {"ok": False, "error": "draft_not_found"})
                except DraftConflictError:
                    self._send_json(409, {"ok": False, "error": "draft_not_pending"})
                except DraftValidationError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if action == "discard":
                try:
                    result = self.agent.discard_draft(draft_id)
                    result["draft"] = _enrich_draft(result.get("draft"))
                    self._send_json(200, result)
                except DraftNotFoundError:
                    self._send_json(404, {"ok": False, "error": "draft_not_found"})
                except DraftConflictError:
                    self._send_json(409, {"ok": False, "error": "draft_not_pending"})
                return

        m_handoff = _HANDOFF_RESOLVE_RE.match(path)
        if m_handoff:
            handoff_id = int(m_handoff.group(1))
            unpause = bool(body.get("unpause", True))
            try:
                result = self.agent.resolve_handoff(handoff_id, unpause=unpause)
                self._send_json(200, result)
            except DraftNotFoundError:
                self._send_json(404, {"ok": False, "error": "handoff_not_found"})
            return

        m_unpause = _CONTACT_UNPAUSE_RE.match(path)
        if m_unpause:
            contact = urllib.parse.unquote(m_unpause.group(1)).strip()
            if not contact:
                self._send_json(400, {"ok": False, "error": "empty_contact"})
                return
            result = self.agent.unpause_contact(contact)
            self._send_json(200, result)
            return

        m_autosend = _CONTACT_AUTOSEND_RE.match(path)
        if m_autosend:
            contact = urllib.parse.unquote(m_autosend.group(1)).strip()
            if not contact:
                self._send_json(400, {"ok": False, "error": "empty_contact"})
                return
            try:
                result = self.agent.set_contact_auto_send(
                    contact, bool(body.get("auto_send", True))
                )
                self._send_json(200, result)
            except DraftValidationError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/api/auto-reply":
            enabled = bool(body.get("enabled", True))
            enable_contacts = body.get("enable_contacts")
            result = self.agent.set_auto_reply(
                enabled,
                enable_contacts=None if enable_contacts is None else bool(enable_contacts),
            )
            self._send_json(200, result)
            return

        if path == "/api/idle-guard":
            enabled = bool(body.get("enabled", True))
            result = self.agent.set_idle_guard(enabled)
            self._send_json(200, result)
            return

        if path == "/api/emergency-stop":
            stopped = bool(body.get("stopped", True))
            actual = self.agent.set_emergency_stop(stopped)
            self._send_json(200, {"ok": True, "emergency_stop": actual})
            return

        self._send_json(404, {"ok": False, "error": "not_found"})


class WebPanelServer:
    """Thread-safe local-only HTTP server exposing the Copilot Console on 127.0.0.1."""

    def __init__(
        self,
        agent: TwinAgent,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        requested = str(host or "").strip()
        if requested not in ("127.0.0.1", "localhost", "::1"):
            logger.warning(
                "Non-loopback host %r rejected by WebPanelServer; forcing '127.0.0.1'.",
                host,
            )
        elif requested != "127.0.0.1":
            logger.info("Binding WebPanelServer strictly on IPv4 loopback '127.0.0.1'.")
        self.host = "127.0.0.1"
        self.agent = agent
        self.httpd = _LoopbackThreadingHTTPServer((self.host, int(port)), _CopilotRequestHandler, agent)
        self.port = int(self.httpd.server_address[1])
        self.base_url = f"http://{self.host}:{self.port}"
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def serve_forever(self) -> None:
        self.httpd.serve_forever(poll_interval=0.2)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self.serve_forever,
                name="web-copilot-console",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            self._thread = None
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>WeChat Twin Copilot 控制台</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #162032;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #10b981;
    --accent-hover: #059669;
    --warn: #f59e0b;
    --danger: #ef4444;
    --info: #38bdf8;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.5;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(15, 23, 42, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--panel);
  }
  .pill.ok { border-color: rgba(16,185,129,0.5); color: #6ee7b7; background: rgba(16,185,129,0.12); }
  .pill.warn { border-color: rgba(245,158,11,0.5); color: #fcd34d; background: rgba(245,158,11,0.12); }
  .pill.danger { border-color: rgba(239,68,68,0.6); color: #fca5a5; background: rgba(239,68,68,0.16); }
  .pill.info { border-color: rgba(56,189,248,0.5); color: #7dd3fc; background: rgba(56,189,248,0.12); }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    padding: 7px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    transition: background 0.15s, border-color 0.15s, opacity 0.15s;
  }
  button:hover { background: #293548; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #052e16; }
  button.primary:hover { background: var(--accent-hover); }
  button.danger { background: rgba(239,68,68,0.18); border-color: rgba(239,68,68,0.55); color: #fecaca; }
  button.danger.active { background: var(--danger); color: #fff; border-color: var(--danger); }
  button.warn { background: rgba(245,158,11,0.16); border-color: rgba(245,158,11,0.45); color: #fde68a; }
  main {
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 24px 48px;
    display: grid;
    grid-template-columns: 1.7fr 1fr;
    gap: 20px;
  }
  @media (max-width: 980px) {
    main { grid-template-columns: 1fr; }
  }
  .health-strip {
    grid-column: 1 / -1;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
  }
  .stat-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
  }
  .stat-label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .stat-val { font-size: 15px; font-weight: 700; font-family: var(--mono); word-break: break-word; }
  .section {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 20px;
  }
  .section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }
  .section-head h2 { margin: 0; font-size: 16px; }
  .card {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 12px;
  }
  .card:last-child { margin-bottom: 0; }
  .card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
    flex-wrap: wrap;
  }
  .contact-name { font-size: 15px; font-weight: 700; color: #f8fafc; }
  .meta { font-size: 12px; color: var(--muted); }
  .incoming-box {
    background: rgba(15, 23, 42, 0.7);
    border-left: 3px solid var(--info);
    padding: 8px 10px;
    border-radius: 6px;
    font-size: 13px;
    margin-bottom: 10px;
    white-space: pre-wrap;
  }
  .reason-line { font-size: 12px; color: var(--muted); margin-bottom: 8px; }
  textarea.reply-editor {
    width: 100%;
    min-height: 76px;
    background: #0b1220;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 14px;
    font-family: inherit;
    resize: vertical;
  }
  textarea.reply-editor:focus, input.instr-input:focus {
    outline: none;
    border-color: var(--info);
  }
  .hint { font-size: 11px; color: var(--muted); margin-top: 4px; }
  .meme-preview {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 8px;
    padding: 8px;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.5);
  }
  .meme-preview img { width: 56px; height: 56px; object-fit: contain; border-radius: 6px; background: #0f172a; }
  .action-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
    align-items: center;
  }
  input.instr-input {
    flex: 1 1 180px;
    min-width: 150px;
    background: #0b1220;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 13px;
  }
  .empty { text-align: center; color: var(--muted); padding: 24px 8px; font-size: 13px; }
  #toast {
    position: fixed;
    right: 20px;
    bottom: 20px;
    padding: 10px 16px;
    border-radius: 10px;
    background: #0b1220;
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 13px;
    display: none;
    z-index: 50;
    box-shadow: 0 10px 30px rgba(0,0,0,0.45);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>WeChat Twin Copilot 控制台</h1>
    <span id="mode-pill" class="pill info">mode=copilot</span>
    <span id="lock-pill" class="pill">草稿审核模式</span>
  </div>
  <div class="controls">
    <span id="sync-note" class="meta">仅本地回环 127.0.0.1</span>
    <button id="autoreply-btn" type="button">自动回话: 已关闭</button>
    <button id="idleguard-btn" type="button">键鼠8s保护: 开启</button>
    <button id="refresh-btn" type="button">立即刷新</button>
    <button id="estop-btn" type="button" class="danger">全局急停: 关闭</button>
  </div>
</header>

<main>
  <section class="health-strip" id="health-strip"></section>

  <div>
    <section class="section">
      <div class="section-head">
        <h2>待审核回复草稿 <span id="draft-count" class="pill">0</span></h2>
        <select id="draft-filter" style="background:#0b1220;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:5px 8px;font-size:12px;">
          <option value="draft">仅待审核 (draft)</option>
          <option value="all">全部记录</option>
        </select>
      </div>
      <div id="drafts-list"></div>
    </section>
  </div>

  <div>
    <section class="section">
      <div class="section-head">
        <h2>人工接管队列 <span id="handoff-count" class="pill warn">0</span></h2>
      </div>
      <div id="handoffs-list"></div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2>白名单与双锁状态</h2>
      </div>
      <div id="contacts-list"></div>
    </section>
  </div>
</main>

<div id="toast"></div>

<script>
const state = {
  data: null,
  draftEdits: {},
  instrEdits: {},
  editingId: null,
  timer: null,
};

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtTime(ts) {
  if (!ts || Number(ts) <= 0) return "从未";
  const d = new Date(Number(ts) * 1000);
  return d.toLocaleTimeString("zh-CN", { hour12: false });
}

function showToast(msg, isErr = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.borderColor = isErr ? "#ef4444" : "#10b981";
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.display = "none"; }, 3200);
}

async function api(url, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(url, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || ("HTTP " + resp.status));
  }
  return data;
}

function renderHealth(health) {
  const modePill = document.getElementById("mode-pill");
  modePill.textContent = "mode=" + (health.mode || "copilot");

  const lockPill = document.getElementById("lock-pill");
  const autoBtn = document.getElementById("autoreply-btn");
  if (health.auto_reply_enabled) {
    lockPill.textContent = "自动回话=已开启(免审批)";
    lockPill.className = "pill warn";
    autoBtn.textContent = "自动回话(免审批): 已开启";
    autoBtn.className = "primary";
  } else {
    lockPill.textContent = health.emergency_stop ? "全局急停=仅草稿" : "模式=草稿人工审核";
    lockPill.className = "pill ok";
    autoBtn.textContent = "自动回话(免审批): 已关闭";
    autoBtn.className = "";
  }

  const idleBtn = document.getElementById("idleguard-btn");
  const idleEnabled = health.idle_guard_enabled !== false;
  if (idleEnabled) {
    idleBtn.textContent = `键鼠${health.configured_idle_guard_seconds || health.idle_guard_seconds || 8}s保护: 开启`;
    idleBtn.className = "warn";
  } else {
    idleBtn.textContent = "键鼠8s保护: 已关闭(实时响应)";
    idleBtn.className = "";
  }

  const estopBtn = document.getElementById("estop-btn");
  if (health.emergency_stop) {
    estopBtn.textContent = "全局急停: 已激活 (点击恢复)";
    estopBtn.classList.add("active");
  } else {
    estopBtn.textContent = "全局急停: 关闭";
    estopBtn.classList.remove("active");
  }

  const rectText = health.window_rect
    ? `${health.window_rect.width}x${health.window_rect.height}`
    : "未定位";
  const winBadge = health.window_ok
    ? `<span class="pill ok">可用</span>`
    : `<span class="pill danger">${esc(health.window_status_reason || "异常")}</span>`;
  const idleText = !idleEnabled
    ? `<span class="pill ok">已关闭 (实时无等待)</span>`
    : (health.user_idle_seconds === null || health.user_idle_seconds === undefined
      ? "空闲 (未知/非桌面)"
      : `${health.user_idle_seconds}s / ${health.idle_guard_seconds}s ${health.user_is_idle ? "(空闲)" : "(键鼠活跃)"}`);

  document.getElementById("health-strip").innerHTML = `
    <div class="stat-card">
      <div class="stat-label">微信窗口 HWND / 尺寸</div>
      <div class="stat-val">${health.hwnd || 0} · ${rectText}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">窗口可见与遮挡</div>
      <div class="stat-val">${winBadge}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">用户键鼠空闲保护</div>
      <div class="stat-val">${idleEnabled ? esc(idleText) : idleText}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">最近扫描时间</div>
      <div class="stat-val">${esc(fmtTime(health.last_scan_time))}</div>
    </div>
  `;
}

function renderDrafts(drafts) {
  const filter = document.getElementById("draft-filter").value;
  const pendingCount = drafts.filter(d => d.status === "draft").length;
  document.getElementById("draft-count").textContent = String(pendingCount);

  const visible = filter === "draft" ? drafts.filter(d => d.status === "draft") : drafts;
  const container = document.getElementById("drafts-list");
  if (!visible.length) {
    container.innerHTML = `<div class="empty">暂无${filter === "draft" ? "待审核" : ""}草稿</div>`;
    return;
  }

  container.innerHTML = visible.map(d => {
    const id = d.id;
    const isPending = d.status === "draft";
    const initialLines = (d.replies && d.replies.length ? d.replies : (d.edited_replies || [])).join("\n");
    const editText = Object.prototype.hasOwnProperty.call(state.draftEdits, id)
      ? state.draftEdits[id]
      : initialLines;
    const instrText = state.instrEdits[id] || "";
    const statusClass = d.status === "approved" || d.status === "auto_sent"
      ? "ok"
      : (d.status === "discarded" || d.status === "regenerated" ? "warn" : "info");
    const memeHtml = d.meme_tag
      ? `<div class="meme-preview"><img src="/api/meme?tag=${encodeURIComponent(d.meme_tag)}" alt="${esc(d.meme_tag)}" onerror="this.style.display='none'" /><div><div class="meta">附带表情包标签</div><strong>${esc(d.meme_tag)}</strong></div></div>`
      : "";

    return `
      <div class="card" data-draft-id="${id}">
        <div class="card-top">
          <div>
            <span class="contact-name">${esc(d.contact)}</span>
            <span class="meta"> · #${id} · ${esc(fmtTime(d.created_at))}</span>
          </div>
          <span class="pill ${statusClass}">${esc(d.status)}</span>
        </div>
        <div class="incoming-box">${esc(d.incoming_text)}</div>
        <div class="reason-line">理由: ${esc(d.reason || "无")} ${d.user_instruction ? `｜ 指引: ${esc(d.user_instruction)}` : ""}</div>
        <textarea class="reply-editor" data-id="${id}" ${isPending ? "" : "readonly"}>${esc(editText)}</textarea>
        <div class="hint">每行作为一条独立微信气泡发送；修改后批准将自动脱敏写入该联系人的 style_feedback</div>
        ${memeHtml}
        ${isPending ? `
          <div class="action-row">
            <button type="button" class="primary" onclick="approveDraft(${id})">批准并发送</button>
            <input type="text" class="instr-input" data-instr-id="${id}" value="${esc(instrText)}" placeholder="重生成指引（如：语气更随意、简短点）" />
            <button type="button" class="warn" onclick="regenDraft(${id})">重新生成</button>
            <button type="button" class="danger" onclick="discardDraft(${id})">丢弃</button>
          </div>
        ` : ""}
      </div>
    `;
  }).join("");

  container.querySelectorAll("textarea.reply-editor").forEach(el => {
    const id = Number(el.dataset.id);
    el.addEventListener("focus", () => { state.editingId = id; });
    el.addEventListener("blur", () => { if (state.editingId === id) state.editingId = null; });
    el.addEventListener("input", () => { state.draftEdits[id] = el.value; });
  });
  container.querySelectorAll("input.instr-input").forEach(el => {
    const id = Number(el.dataset.instrId);
    el.addEventListener("focus", () => { state.editingId = id; });
    el.addEventListener("blur", () => { if (state.editingId === id) state.editingId = null; });
    el.addEventListener("input", () => { state.instrEdits[id] = el.value; });
  });
}

function renderHandoffs(handoffs) {
  const pending = handoffs.filter(h => h.status === "pending");
  document.getElementById("handoff-count").textContent = String(pending.length);
  const container = document.getElementById("handoffs-list");
  if (!pending.length) {
    container.innerHTML = `<div class="empty">暂无待人工接管事件</div>`;
    return;
  }
  container.innerHTML = pending.map(h => `
    <div class="card">
      <div class="card-top">
        <span class="contact-name">${esc(h.contact)}</span>
        <span class="pill danger">${esc(h.layer)} · ${esc(fmtTime(h.created_at))}</span>
      </div>
      <div class="reason-line">${esc(h.reason)}</div>
      <div class="incoming-box">${esc(h.snippet)}</div>
      <div class="action-row">
        <button type="button" class="primary" onclick="resolveHandoff(${h.id})">解除暂停并标记已处理</button>
      </div>
    </div>
  `).join("");
}

function renderContacts(contacts) {
  const list = Object.values(contacts || {});
  const container = document.getElementById("contacts-list");
  if (!list.length) {
    container.innerHTML = `<div class="empty">暂无配置联系人</div>`;
    return;
  }
  container.innerHTML = list.map(c => {
    const pausePill = c.status === "paused"
      ? `<span class="pill danger">已暂停</span>`
      : `<span class="pill ok">活跃</span>`;
    const autoPill = c.can_auto_send
      ? `<span class="pill warn">双锁自动发</span>`
      : `<span class="pill">草稿审核</span>`;
    return `
      <div class="card">
        <div class="card-top">
          <div>
            <span class="contact-name">${esc(c.name)}</span>
            <span class="meta"> (${esc(c.relationship || "好友")})</span>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">${pausePill}${autoPill}</div>
        </div>
        <div class="meta">启用=${c.enabled} · contact.auto_send=${c.auto_send} · 本小时=${c.replies_last_hour}/${c.max_replies_per_hour}</div>
        ${c.reason ? `<div class="reason-line">原因: ${esc(c.reason)}</div>` : ""}
        <div class="action-row">
          ${c.enabled ? `
            <button type="button" class="toggle-autosend-btn ${c.auto_send ? "warn" : "primary"}" data-contact="${esc(c.name)}" data-next="${!c.auto_send}">${c.auto_send ? "关闭免审批(改草稿)" : "开启免审批自动回"}</button>
          ` : ""}
          ${c.status === "paused" ? `
            <button type="button" class="unpause-btn" data-contact="${esc(c.name)}">解除暂停</button>
          ` : ""}
        </div>
      </div>
    `;
  }).join("");

  container.querySelectorAll("button.toggle-autosend-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      toggleContactAutoSend(btn.dataset.contact || "", btn.dataset.next === "true");
    });
  });
  container.querySelectorAll("button.unpause-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      unpauseContact(btn.dataset.contact || "");
    });
  });
}

async function loadState(force = false) {
  if (!force && state.editingId !== null) return;
  try {
    const data = await api("/api/state");
    state.data = data;
    renderHealth(data.health);
    renderDrafts(data.drafts || []);
    renderHandoffs(data.handoffs || []);
    renderContacts(data.contacts || {});
  } catch (err) {
    showToast("刷新失败: " + err.message, true);
  }
}

async function approveDraft(id) {
  const rawText = Object.prototype.hasOwnProperty.call(state.draftEdits, id)
    ? state.draftEdits[id]
    : (document.querySelector(`textarea[data-id="${id}"]`)?.value || "");
  const replies = rawText.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  try {
    const res = await api(`/api/drafts/${id}/approve`, "POST", { replies });
    delete state.draftEdits[id];
    state.editingId = null;
    showToast(res.interrupted ? "分段发送途中对方插话，已记录已发句子并重入防抖队列" : "已批准并完成发送");
    await loadState(true);
  } catch (err) {
    showToast("发送未完成: " + err.message, true);
    await loadState(true);
  }
}

async function regenDraft(id) {
  const instr = state.instrEdits[id] ?? (document.querySelector(`input[data-instr-id="${id}"]`)?.value || "");
  try {
    await api(`/api/drafts/${id}/regenerate`, "POST", { instruction: instr });
    delete state.draftEdits[id];
    delete state.instrEdits[id];
    state.editingId = null;
    showToast("已按指引重新生成草稿");
    await loadState(true);
  } catch (err) {
    showToast("重新生成失败: " + err.message, true);
  }
}

async function discardDraft(id) {
  try {
    await api(`/api/drafts/${id}/discard`, "POST", {});
    delete state.draftEdits[id];
    state.editingId = null;
    showToast("已丢弃草稿 #" + id);
    await loadState(true);
  } catch (err) {
    showToast("丢弃失败: " + err.message, true);
  }
}

async function resolveHandoff(id) {
  try {
    await api(`/api/handoffs/${id}/resolve`, "POST", { unpause: true });
    showToast("已解除暂停并标记人工接管完成");
    await loadState(true);
  } catch (err) {
    showToast("处理失败: " + err.message, true);
  }
}

async function unpauseContact(contactName) {
  try {
    await api(`/api/contacts/${encodeURIComponent(contactName)}/unpause`, "POST", {});
    showToast("已恢复联系人");
    await loadState(true);
  } catch (err) {
    showToast("恢复失败: " + err.message, true);
  }
}

async function toggleContactAutoSend(contactName, nextVal) {
  try {
    const res = await api(`/api/contacts/${encodeURIComponent(contactName)}/auto-send`, "POST", { auto_send: nextVal });
    showToast(`${contactName}: ${res.auto_send ? "已开启免审批自动回" : "已切回草稿审核"}`);
    await loadState(true);
  } catch (err) {
    showToast("切换失败: " + err.message, true);
  }
}

document.getElementById("autoreply-btn").addEventListener("click", async () => {
  const currentlyOn = Boolean(state.data?.health?.auto_reply_enabled);
  try {
    const res = await api("/api/auto-reply", "POST", { enabled: !currentlyOn });
    showToast(res.auto_reply_enabled ? "已开启自动回话模式：白名单好友将免审批自动回复（仍保留敏感拦截）" : "已切回草稿人工审核模式");
    await loadState(true);
  } catch (err) {
    showToast("自动回话切换失败: " + err.message, true);
  }
});
document.getElementById("idleguard-btn").addEventListener("click", async () => {
  const currentlyEnabled = state.data?.health?.idle_guard_enabled !== false;
  try {
    const res = await api("/api/idle-guard", "POST", { enabled: !currentlyEnabled });
    showToast(res.idle_guard_enabled ? `已开启键鼠 ${res.idle_guard_seconds}s 空闲保护` : "已关闭键鼠 8s 空闲保护：操作期间也会实时回复");
    await loadState(true);
  } catch (err) {
    showToast("空闲保护切换失败: " + err.message, true);
  }
});
document.getElementById("refresh-btn").addEventListener("click", () => loadState(true));
document.getElementById("draft-filter").addEventListener("change", () => {
  if (state.data) renderDrafts(state.data.drafts || []);
});
document.getElementById("estop-btn").addEventListener("click", async () => {
  const currentlyStopped = Boolean(state.data?.health?.emergency_stop);
  try {
    const res = await api("/api/emergency-stop", "POST", { stopped: !currentlyStopped });
    showToast(res.emergency_stop ? "全局急停已激活：所有联系人降级为草稿审核" : "已恢复正常策略");
    await loadState(true);
  } catch (err) {
    showToast("急停切换失败: " + err.message, true);
  }
});

loadState(true);
state.timer = setInterval(() => loadState(false), 2500);
</script>
</body>
</html>
"""
