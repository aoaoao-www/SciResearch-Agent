"""Embedder over an OpenAI-compatible ``/embeddings`` endpoint (hosted BGE-M3).

Design notes:
* Vectors are L2-normalized so a FAISS inner-product index == cosine similarity.
* A tiny on-disk cache (one ``.npy`` per text hash) makes re-ingest and repeated
  queries free, and keeps memory flat for large corpora.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

from sciresearch.config import EmbeddingConfig


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm[norm == 0] = 1.0
    return v / norm


class Embedder:
    def __init__(self, cfg: EmbeddingConfig, cache_root: Path) -> None:
        self.cfg = cfg
        self.dim = cfg.dim
        self._client = AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=60, max_retries=3)
        slug = cfg.name.replace("/", "_")
        self._cache_dir = cache_root / slug
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, text: str) -> str:
        h = hashlib.sha256(f"{self.cfg.name}\x00{text}".encode()).hexdigest()
        return h

    def _cache_path(self, text: str) -> Path:
        return self._cache_dir / f"{self._key(text)}.npy"

    def _load(self, text: str) -> np.ndarray | None:
        p = self._cache_path(text)
        if p.exists():
            try:
                return np.load(p)
            except (OSError, ValueError):
                return None
        return None

    def _save(self, text: str, vec: np.ndarray) -> None:
        np.save(self._cache_path(text), vec)

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of unit-normalized embeddings."""
        results: list[np.ndarray | None] = [None] * len(texts)
        pending: list[int] = []
        for i, t in enumerate(texts):
            cached = self._load(t)
            if cached is not None:
                results[i] = cached
            else:
                pending.append(i)

        bs = max(1, self.cfg.batch_size)
        for start in range(0, len(pending), bs):
            batch_idx = pending[start : start + bs]
            resp = await self._client.embeddings.create(
                model=self.cfg.name, input=[texts[i] for i in batch_idx]
            )
            for j, i in enumerate(batch_idx):
                vec = _normalize(np.asarray(resp.data[j].embedding, dtype=np.float32))
                self._save(texts[i], vec)
                results[i] = vec

        if not results:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([r for r in results if r is not None]).astype(np.float32)

    async def embed_one(self, text: str) -> np.ndarray:
        return (await self.embed([text]))[0]
