"""VisionProvider — describe a figure/table image with a vision LLM (OpenAI-compatible).

Used by the ``read_figure`` tool: the agent's reasoning model (DeepSeek) stays text-only; when
it needs to "see" a figure, it calls read_figure, which routes the image + the current question
to the vision model (Qwen via the gateway) and returns TEXT back into the loop.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

from openai import AsyncOpenAI

from sciresearch.config import VisionConfig

_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}

_SYSTEM = (
    "You are a vision assistant reading a figure or table from a scientific paper. Describe what "
    "is relevant to the user's question — include concrete numbers, axis labels, legend entries, "
    "trends, and any text in the image. Be factual and concise. If the image does not actually "
    "address the question, say so plainly rather than guessing."
)


class VisionProvider:
    def __init__(self, cfg: VisionConfig) -> None:
        self.cfg = cfg
        self._client = AsyncOpenAI(
            base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.request_timeout_s, max_retries=2
        )

    def _load_data_url(self, image_path: str) -> str:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"figure image not found: {image_path}")
        size_mb = path.stat().st_size / 1_048_576
        if size_mb > self.cfg.max_image_mb:
            raise ValueError(f"image too large ({size_mb:.1f} MB > {self.cfg.max_image_mb} MB)")
        mime = _MIME.get(path.suffix.lower(), "image/jpeg")
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    async def describe(self, image_path: str, question: str) -> str:
        data_url = await asyncio.to_thread(self._load_data_url, image_path)  # file I/O off the loop
        messages = [
            {"role": "system", "content": _SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Question: {question}\n\nDescribe this figure/table as it relates to the question."},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]
        resp = await self._client.chat.completions.create(
            model=self.cfg.name, messages=messages, temperature=0.0  # type: ignore[arg-type]
        )
        return resp.choices[0].message.content or ""
