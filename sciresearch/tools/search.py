"""search_literature — hybrid (vector + keyword) retrieval over the local corpus."""

from __future__ import annotations

from pydantic import BaseModel, Field

from sciresearch.tools.base import Tool, ToolContext, ToolResult

_MAX_K = 12


class SearchArgs(BaseModel):
    query: str = Field(description="What to search for. Be specific; you can search many times.")
    k: int = Field(default=6, ge=1, le=_MAX_K, description="How many chunks to return (1-12).")
    doc_id: str | None = Field(
        default=None,
        description="Optional: restrict the search to a single document by its doc_id.",
    )


class SearchLiteratureTool(Tool):
    name = "search_literature"
    description = (
        "Search the local scientific corpus for passages relevant to a query, using "
        "hybrid vector + keyword retrieval. Use it to locate evidence. For multi-hop "
        "questions, call it separately for each sub-topic/paper. Returns chunks with a "
        "stable chunk_id you must cite. It is NOT a mandatory first step and NOT the only "
        "way to make progress."
    )
    args_model = SearchArgs

    async def run(self, args: SearchArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        qvec = await ctx.embedder.embed_one(args.query)
        # With a reranker, retrieve a wider candidate set then re-score down to k.
        fetch_k = ctx.cfg.retrieval.rerank_candidates if ctx.reranker is not None else args.k
        hits = ctx.store.search(
            qvec,
            args.query,
            k=fetch_k,
            hybrid=ctx.cfg.retrieval.hybrid,
            alpha=ctx.cfg.retrieval.hybrid_alpha,
            doc_id=args.doc_id,
            fusion=ctx.cfg.retrieval.fusion,
        )
        degraded = ""
        if hits and ctx.reranker is not None:
            try:
                ranked = await ctx.reranker.rerank(args.query, [h.text for h in hits], top_n=args.k)
                reranked = []
                for idx, score in ranked:
                    h = hits[idx]
                    h.score = round(score, 4)  # cross-encoder relevance becomes the reported score
                    reranked.append(h)
                hits = reranked
            except Exception:
                # Reranker down after retries: degrade gracefully to the hybrid ranking (top-k)
                # rather than failing the search. Surface it so the model knows precision is lower.
                hits = hits[: args.k]
                degraded = "  [reranker unavailable — using hybrid ranking]"
        if not hits:
            scope = f" in doc '{args.doc_id}'" if args.doc_id else ""
            return ToolResult(
                ok=True,
                observation=f"No matching chunks{scope} for query {args.query!r}.",
                summary=f"search '{args.query[:40]}' -> 0 hits",
                data={"hits": []},
            )

        ctx.state.record_retrieval_scores([h.score for h in hits])
        ctx.state.note_chunks([h.chunk_id for h in hits])

        lines = [f"Found {len(hits)} chunks for {args.query!r}:{degraded}"]
        for h in hits:
            lines.append(
                f"[{h.chunk_id}] (doc={h.doc_id} p{h.page} score={h.score:.3f})\n  {h.preview()}"
            )
        return ToolResult(
            ok=True,
            observation="\n".join(lines),
            summary=f"search '{args.query[:40]}' -> {len(hits)} hits",
            data={"hits": [h.model_dump() for h in hits]},
        )
