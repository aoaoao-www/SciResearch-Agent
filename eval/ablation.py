"""Retrieval ablations — isolate the effect of individual RAG improvements, cheaply (no agent).

Two A/Bs over a small set of grounded queries (each maps to the one paper that answers it):
  1. Fusion:  RRF vs min-max  (same MinerU index)
  2. Parser:  MinerU vs PyMuPDF index  (same RRF fusion)
Metrics: recall@k (is a chunk from the expected doc in the top-k?) and MRR (rank of the first
such chunk). Run: uv run python -m eval.ablation
"""

from __future__ import annotations

import asyncio

from sciresearch.config import get_config
from sciresearch.infra.embeddings import Embedder
from sciresearch.infra.indexer import build_index
from sciresearch.infra.vectorstore import VectorStore

K = 5

# (query, expected_doc_id) — each query is clearly answered by exactly one of the 6 papers.
QUERIES: list[tuple[str, str]] = [
    ("CLIP-activated student-teacher framework for open-vocabulary aerial detection", "castdet"),
    ("dynamic pseudo-label queue and localization teacher", "castdet"),
    ("cross-view representation learning for aerial-ground object detection", "cross_view"),
    ("zero-shot aerial object detection using visual description regularization", "descreg"),
    ("weak semantic-visual correlation problem of aerial object classes", "descreg"),
    ("language-guided query selection and cross-modality decoder for open-set detection", "grounding_dino"),
    ("sub-sentence level text feature to avoid word interaction", "grounding_dino"),
    ("LAE-DINO detector and the Locate Anything on Earth task", "lae_1m"),
    ("real-time open-vocabulary aerial detection via image-text alignment", "rt_ovad"),
    ("model architecture for real-time aerial open-vocabulary detection", "rt_ovad"),
]


def _score(vs: VectorStore, qvec, query: str, expected: str, fusion: str) -> tuple[int, float]:
    hits = vs.search(qvec, query, k=K, hybrid=True, alpha=0.6, fusion=fusion)
    rank = next((i + 1 for i, h in enumerate(hits) if h.doc_id == expected), 0)
    recall = 1 if rank else 0
    return recall, (1.0 / rank if rank else 0.0)


async def _eval(vs: VectorStore, embedder: Embedder, fusion: str) -> tuple[float, float]:
    recalls, mrrs = [], []
    for query, expected in QUERIES:
        qvec = await embedder.embed_one(query)
        r, m = _score(vs, qvec, query, expected, fusion)
        recalls.append(r)
        mrrs.append(m)
    return sum(recalls) / len(recalls), sum(mrrs) / len(mrrs)


async def main() -> None:
    cfg = get_config()
    embedder = Embedder(cfg.embedding, cfg.abs_path(cfg.embedding.cache_dir))

    mineru_vs = VectorStore.load(cfg.abs_path(cfg.retrieval.index_dir))

    # Build a PyMuPDF index alongside (fast: no MinerU, just text + embed), cached on disk.
    pym_dir = cfg.abs_path(".index_pymupdf")
    if VectorStore.exists(pym_dir):
        pym_vs = VectorStore.load(pym_dir)
    else:
        print("Building PyMuPDF index for comparison…")
        cfg_pym = cfg.model_copy(deep=True)
        cfg_pym.retrieval.parser = "pymupdf"
        pym_vs = await build_index(cfg_pym)
        pym_vs.save(pym_dir)

    print(f"\nRetrieval ablation over {len(QUERIES)} grounded queries (k={K})\n")

    print("A) Fusion (MinerU index):")
    for fusion in ("minmax", "rrf"):
        rec, mrr = await _eval(mineru_vs, embedder, fusion)
        print(f"   {fusion:7s}  recall@{K}={rec:.2f}  MRR={mrr:.3f}")

    print("\nB) Parser (RRF fusion):")
    for name, vs in (("pymupdf", pym_vs), ("mineru", mineru_vs)):
        rec, mrr = await _eval(vs, embedder, "rrf")
        n_fig = sum(len(vs.get_figures(d)) for d in vs.doc_ids())
        n_chunks = len(vs.chunks)
        print(f"   {name:7s}  recall@{K}={rec:.2f}  MRR={mrr:.3f}  (chunks={n_chunks}, figures={n_fig})")


if __name__ == "__main__":
    asyncio.run(main())
