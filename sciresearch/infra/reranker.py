"""Cross-encoder reranker over an OpenAI-compatible ``/rerank`` endpoint (SiliconFlow BGE).

Hybrid retrieval (dense + BM25 + RRF) is good for recall; a cross-encoder reranker re-scores the
top candidates by jointly attending to the query and each passage, which sharply improves
precision@k. We retrieve a wider candidate set, then rerank it down to k.
"""

from __future__ import annotations

import httpx


class Reranker:
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._url = base_url.rstrip("/") + "/rerank"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self.model = model

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """Return [(original_index, relevance_score), ...] sorted best-first (<= top_n)."""
        if not documents:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(self._url, headers=self._headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return [
            (int(r["index"]), float(r.get("relevance_score", 0.0)))
            for r in data.get("results", [])
        ]
