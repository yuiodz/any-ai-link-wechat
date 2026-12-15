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

_WEB_UI_DIR = (Path(__file__).resolve().parent / "web_ui").resolve()

_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

_ALLOWED_STATIC_SUFFIXES = frozenset({
    ".html",
    ".css",
    ".js",
    ".json",
    ".svg",
    ".woff2",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
})

_FALLBACK_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" /><title>WeChat Twin Copilot 控制台</title></head>
<body><h1>WeChat Twin Copilot</h1><p>缺少静态页面文件 src/web_ui/index.html</p></body></html>
"""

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

    def _resolve_static_asset(self, rel_path: str) -> Path | None:
        raw = urllib.parse.unquote(rel_path).lstrip("/")
        if not raw or "\\" in raw or "\x00" in raw:
            return None
        parts = raw.split("/")
        if any(p in ("", ".", "..") or p.startswith(".") for p in parts):
            return None
        candidate = (_WEB_UI_DIR / Path(*parts)).resolve()
        if not candidate.is_relative_to(_WEB_UI_DIR) or not candidate.is_file():
            return None
        if candidate.suffix.lower() not in _ALLOWED_STATIC_SUFFIXES:
            return None
        return candidate

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

        if path in ("/", "/index.html"):
            index_file = (_WEB_UI_DIR / "index.html").resolve()
            if index_file.is_relative_to(_WEB_UI_DIR) and index_file.is_file():
                self._send_bytes(200, "text/html; charset=utf-8", index_file.read_bytes())
            else:
                self._send_bytes(200, "text/html; charset=utf-8", _FALLBACK_DASHBOARD_HTML.encode("utf-8"))
            return

        if path.startswith("/assets/"):
            asset = self._resolve_static_asset(path[len("/assets/"):])
            if asset is None:
                self._send_json(404, {"ok": False, "error": "not_found"})
                return
            ctype = _MIME_OVERRIDES.get(asset.suffix.lower(), "application/octet-stream")
            self._send_bytes(200, ctype, asset.read_bytes())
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
