"""The fixed-pipeline RAG baseline: retrieve once → stuff context → generate once.

This is the system the project argues against (§1, §10). It has no tools, no iteration, no
computation, and no notion of "do I have enough evidence yet" — exactly the failure modes on
multi-hop, quantitative, and insufficient-evidence questions. It emits the SAME Report schema
as the agent so the evaluation harness can score both identically.
"""

from __future__ import annotations

import re

from sciresearch.config import Config
from sciresearch.core.reporting import compute_confidence
from sciresearch.infra.embeddings import Embedder
from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Citation, Claim, Report

_CHUNK_ID_RE = re.compile(r"([a-z0-9_]+::p\d+::c\d+)")

_SYSTEM = (
    "You are a research assistant. Answer the question using ONLY the provided context "
    "passages. Cite the passages you use inline by their [chunk_id]. If the context does not "
    "contain enough information to answer, say so explicitly instead of guessing."
)


class FixedRAG:
    def __init__(self, cfg: Config, store: VectorStore, llm: LLMProvider, embedder: Embedder) -> None:
        self.cfg = cfg
        self.store = store
        self.llm = llm
        self.embedder = embedder

    async def answer(self, question: str) -> Report:
        qvec = await self.embedder.embed_one(question)
        hits = self.store.search(
            qvec,
            question,
            k=self.cfg.retrieval.k,
            hybrid=self.cfg.retrieval.hybrid,
            alpha=self.cfg.retrieval.hybrid_alpha,
        )
        context = "\n\n".join(
            f"[{h.chunk_id}] (doc={h.doc_id} p{h.page})\n{h.text}" for h in hits
        )
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
        ]
        resp = await self.llm.chat(messages, temperature=self.cfg.model.temperature)
        summary = resp.text

        # The baseline's citations = the chunk_ids it actually referenced; fall back to all
        # retrieved chunks if it cited none (so citation recall is still measurable).
        referenced = [cid for cid in dict.fromkeys(_CHUNK_ID_RE.findall(summary))
                      if self.store.get_chunk(cid) is not None]
        cited = referenced or [h.chunk_id for h in hits]

        citations: list[Citation] = []
        cid_map: dict[str, int] = {}
        for chunk_id in cited:
            chunk = self.store.get_chunk(chunk_id)
            if chunk is None:
                continue
            new_id = len(citations) + 1
            quote = chunk.text.strip().replace("\n", " ")[:240]
            citations.append(
                Citation(id=new_id, chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, page=chunk.page, quote=quote)
            )
            cid_map[chunk_id] = new_id

        claims = [
            Claim(text=summary, citations=list(cid_map.values()), supported=bool(cid_map))
        ]
        retrieval_scores = [h.score for h in hits]
        confidence, signals = compute_confidence(claims, retrieval_scores)
        return Report(
            question=question,
            summary=summary,
            claims=claims,
            citations=citations,
            confidence=confidence,
            confidence_signals=signals,
            limitations="",
            trajectory_id="baseline",
        )


def build_fixed_rag(cfg: Config, store: VectorStore) -> FixedRAG:
    llm = LLMProvider(cfg.model)
    embedder = Embedder(cfg.embedding, cfg.abs_path(cfg.embedding.cache_dir))
    return FixedRAG(cfg, store, llm, embedder)
