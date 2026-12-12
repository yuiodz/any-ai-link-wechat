"""Multimodal perception (with safe fallback) and local meme library matching."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.config import LLMConfig, PROJECT_ROOT

logger = logging.getLogger(__name__)

SAFE_MEDIA_FALLBACK = "[对方发了一张表情包/图片]"


@dataclass(frozen=True)
class MemeEntry:
    meme_id: str
    file_path: Path
    tags: tuple[str, ...]
    caption: str = ""


class MemeLibrary:
    """Index of local meme assets for `reply_with_meme` actions."""

    def __init__(self, index_path: Path, project_root: Path = PROJECT_ROOT) -> None:
        self.index_path = Path(index_path)
        self.project_root = Path(project_root)
        self.entries: list[MemeEntry] = []
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        with self.index_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        memes_map = raw.get("memes") or {}
        if not isinstance(memes_map, dict):
            return

        for meme_id, meta in memes_map.items():
            if not isinstance(meta, dict):
                continue
            raw_file = Path(str(meta.get("file", "")))
            resolved = raw_file if raw_file.is_absolute() else (self.project_root / raw_file).resolve()
            tags = tuple(str(t).strip() for t in (meta.get("tags") or []) if str(t).strip())
            self.entries.append(
                MemeEntry(
                    meme_id=str(meme_id),
                    file_path=resolved,
                    tags=tags,
                    caption=str(meta.get("caption", "")),
                )
            )

    def match(self, tag: str, require_existing_file: bool = True) -> MemeEntry | None:
        """Find best meme entry by id, exact tag, substring tag, or caption."""
        cleaned = (tag or "").strip()
        if not cleaned:
            return None

        candidates = [
            e for e in self.entries if not require_existing_file or e.file_path.exists()
        ]
        if not candidates:
            return None

        # 1. Exact ID match
        for entry in candidates:
            if entry.meme_id == cleaned:
                return entry
        # 2. Exact tag match
        for entry in candidates:
            if cleaned in entry.tags:
                return entry
        # 3. Substring match on tag or caption
        for entry in candidates:
            if any(cleaned in t or t in cleaned for t in entry.tags) or (
                entry.caption and (cleaned in entry.caption or entry.caption in cleaned)
            ):
                return entry
        return None


class VisionService:
    """Translate incoming images/stickers to concise context or safe degraded placeholder."""

    def __init__(self, llm_cfg: LLMConfig) -> None:
        self.llm_cfg = llm_cfg

    def describe_image_bytes(
        self,
        image_bytes: bytes,
        mime_suffix: str = "png",
    ) -> str:
        """Describe raw image bytes via vision model when configured, else safe fallback."""
        if not self.llm_cfg.has_vision or not image_bytes:
            return SAFE_MEDIA_FALLBACK

        try:
            from openai import OpenAI

            b64 = base64.b64encode(image_bytes).decode("ascii")
            suffix = mime_suffix.lstrip(".").lower() or "png"
            client_kwargs: dict[str, object] = {
                "api_key": self.llm_cfg.api_key,
                "timeout": 20.0,
            }
            if self.llm_cfg.base_url:
                client_kwargs["base_url"] = self.llm_cfg.base_url
            client = OpenAI(**client_kwargs)
            resp = client.chat.completions.create(
                model=self.llm_cfg.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "用10个字以内的中文概括这张微信表情包或图片的梗/含义，例如：配文“权威”的梗图。不要编造看不清的文字。",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/{suffix};base64,{b64}"},
                            },
                        ],
                    }
                ],
                max_tokens=128,
            )
            desc = (resp.choices[0].message.content or "").strip().strip("[]。")
            if desc:
                return f"[对方发了一张{desc}]"
        except Exception as exc:
            logger.warning("Vision model failed (%s); using safe fallback.", exc)

        return SAFE_MEDIA_FALLBACK

    def describe_media(
        self,
        msg_type: str,
        media_path: Path | str | None = None,
    ) -> str:
        """Return brief Chinese context if vision model + image available, else safe fallback."""
        if msg_type not in {"图片", "动画表情", "表情包"}:
            return ""

        if not self.llm_cfg.has_vision or not media_path:
            return SAFE_MEDIA_FALLBACK

        img_path = Path(media_path)
        if not img_path.is_file():
            return SAFE_MEDIA_FALLBACK

        return self.describe_image_bytes(
            img_path.read_bytes(),
            mime_suffix=img_path.suffix.lstrip(".").lower() or "png",
        )
