"""FAISS-backed vector store with hybrid (dense + BM25) retrieval.

Two stores live side by side:
* ``chunks`` — token-windowed pieces used for retrieval (each with a stable chunk_id).
* ``documents`` — clean per-page text, so ``read_document`` returns coherent content
  instead of overlapping chunks.

The dense index is FAISS ``IndexFlatIP`` over unit-normalized vectors (== cosine).
BM25 is a small in-process implementation (no extra dependency) rebuilt on load.
The store is deliberately behind a thin surface so it can be swapped for Chroma/Qdrant.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from sciresearch.schemas.retrieval import RetrievedChunk, StoredChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[一-鿿]")


def _tokenize(text: str) -> list[str]:
    low = text.lower()
    return _TOKEN_RE.findall(low) + _CJK_RE.findall(low)


def _rrf_ranks(scores: np.ndarray) -> np.ndarray:
    """0-based rank per index (0 = highest score) for reciprocal-rank fusion."""
    order = np.argsort(-scores)
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(len(scores))
    return ranks


def _minmax(x: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0,1] (the older fusion; kept for the RRF-vs-minmax A/B)."""
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


class _BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.doc_len = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for d in docs_tokens:
            counts: dict[str, int] = {}
            for t in d:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(self.N, dtype=np.float32)
        if self.avgdl == 0:
            return out
        for i in range(self.N):
            counts = self.tf[i]
            dl = self.doc_len[i]
            s = 0.0
            for t in query_tokens:
                f = counts.get(t)
                if not f:
                    continue
                idf = self.idf.get(t, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += idf * (f * (self.k1 + 1)) / denom
            out[i] = s
        return out


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index: faiss.Index = faiss.IndexFlatIP(dim)
        self.chunks: list[StoredChunk] = []
        # doc_id -> {title, pages:{int:str}, outline:[...], figures:[...]}
        self.documents: dict[str, dict[str, Any]] = {}
        self._by_id: dict[str, int] = {}
        self._page_index: dict[tuple[str, int], list[str]] = {}  # (doc_id,page) -> [chunk_id]
        self._bm25: _BM25 | None = None

    # ---- build -----------------------------------------------------------

    def add(self, chunks: list[StoredChunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors length mismatch")
        if vectors.shape[0] == 0:
            return
        start = len(self.chunks)
        self.index.add(vectors.astype(np.float32))
        for i, c in enumerate(chunks):
            self._by_id[c.chunk_id] = start + i
            self._page_index.setdefault((c.doc_id, c.page), []).append(c.chunk_id)
            self.chunks.append(c)

    def set_document(
        self,
        doc_id: str,
        title: str,
        pages: dict[int, str],
        outline: list[dict[str, Any]] | None = None,
        figures: list[dict[str, Any]] | None = None,
    ) -> None:
        self.documents[doc_id] = {
            "title": title,
            "pages": pages,
            "outline": outline or [],
            "figures": figures or [],
        }

    def build_keyword_index(self) -> None:
        self._bm25 = _BM25([_tokenize(c.text) for c in self.chunks])

    # ---- query -----------------------------------------------------------

    def _to_retrieved(self, idx: int, score: float) -> RetrievedChunk:
        c = self.chunks[idx]
        return RetrievedChunk(
            chunk_id=c.chunk_id, doc_id=c.doc_id, page=c.page, text=c.text, score=round(score, 4)
        )

    def search(
        self,
        qvec: np.ndarray,
        query_text: str,
        k: int,
        hybrid: bool = True,
        alpha: float = 0.6,
        doc_id: str | None = None,
        fusion: str = "rrf",
    ) -> list[RetrievedChunk]:
        n = len(self.chunks)
        if n == 0:
            return []
        q = qvec.reshape(1, -1).astype(np.float32)
        d, idx = self.index.search(q, n)
        dense = np.full(n, float(d[0].min()) if d.size else 0.0, dtype=np.float32)
        for score, i in zip(d[0], idx[0], strict=False):
            if i >= 0:
                dense[i] = score

        combined: np.ndarray
        if hybrid and self._bm25 is not None:
            kw = self._bm25.scores(_tokenize(query_text))
            if fusion == "minmax":
                combined = alpha * _minmax(dense) + (1 - alpha) * _minmax(kw)
            else:  # reciprocal-rank fusion: rank-based, robust to cosine-vs-BM25 scale gaps
                k_rrf = 60.0
                rd, rk = _rrf_ranks(dense), _rrf_ranks(kw)
                combined = alpha * (1.0 / (k_rrf + rd)) + (1 - alpha) * (1.0 / (k_rrf + rk))
        else:
            combined = dense

        # Normalize the returned score to [0,1] so it stays a meaningful relevance signal for
        # confidence (RRF's raw 1/(k+rank) values are tiny); ranking is unchanged.
        cmax = float(combined.max()) if combined.size else 1.0
        cmax = cmax if cmax > 0 else 1.0

        order = np.argsort(-combined)
        results: list[RetrievedChunk] = []
        for i in order:
            if doc_id is not None and self.chunks[i].doc_id != doc_id:
                continue
            results.append(self._to_retrieved(int(i), float(combined[i]) / cmax))
            if len(results) >= k:
                break
        return results

    def get_chunk(self, chunk_id: str) -> StoredChunk | None:
        i = self._by_id.get(chunk_id)
        return self.chunks[i] if i is not None else None

    def chunk_ids_on(self, doc_id: str, page: int) -> list[str]:
        return list(self._page_index.get((doc_id, page), []))

    def doc_ids(self) -> list[str]:
        return sorted(self.documents.keys())

    def get_outline(self, doc_id: str) -> list[dict[str, Any]]:
        rec = self.documents.get(doc_id)
        return rec.get("outline", []) if rec else []

    def get_figures(self, doc_id: str) -> list[dict[str, Any]]:
        rec = self.documents.get(doc_id)
        return rec.get("figures", []) if rec else []

    def get_figure(self, doc_id: str, fig_id: str) -> dict[str, Any] | None:
        for f in self.get_figures(doc_id):
            if f.get("fig_id") == fig_id:
                return f
        return None

    def page_numbers(self, doc_id: str) -> list[int]:
        rec = self.documents.get(doc_id)
        return sorted(rec["pages"].keys()) if rec else []

    def get_document(self, doc_id: str, pages: list[int] | None = None) -> dict[str, Any] | None:
        rec = self.documents.get(doc_id)
        if rec is None:
            return None
        page_map: dict[int, str] = rec["pages"]
        wanted = sorted(page_map.keys()) if pages is None else [p for p in pages if p in page_map]
        sections = [{"page": p, "text": page_map[p]} for p in wanted]
        return {"doc_id": doc_id, "title": rec["title"], "sections": sections}

    # ---- persistence -----------------------------------------------------

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "index.faiss"))
        store = {
            "dim": self.dim,
            "chunks": [c.model_dump() for c in self.chunks],
            "documents": {
                did: {
                    "title": rec["title"],
                    "pages": {str(p): t for p, t in rec["pages"].items()},
                    "outline": rec.get("outline", []),
                    "figures": rec.get("figures", []),
                }
                for did, rec in self.documents.items()
            },
        }
        (index_dir / "store.json").write_text(
            json.dumps(store, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: Path) -> VectorStore:
        store = json.loads((index_dir / "store.json").read_text(encoding="utf-8"))
        vs = cls(dim=store["dim"])
        vs.index = faiss.read_index(str(index_dir / "index.faiss"))
        vs.chunks = [StoredChunk.model_validate(c) for c in store["chunks"]]
        vs._by_id = {c.chunk_id: i for i, c in enumerate(vs.chunks)}
        vs._page_index = {}
        for c in vs.chunks:
            vs._page_index.setdefault((c.doc_id, c.page), []).append(c.chunk_id)
        vs.documents = {
            did: {
                "title": rec["title"],
                "pages": {int(p): t for p, t in rec["pages"].items()},
                "outline": rec.get("outline", []),
                "figures": rec.get("figures", []),
            }
            for did, rec in store["documents"].items()
        }
        vs.build_keyword_index()
        return vs

    @classmethod
    def exists(cls, index_dir: Path) -> bool:
        return (index_dir / "index.faiss").exists() and (index_dir / "store.json").exists()
