"""web_search — break out of the local corpus when needed (configurable, off by default).

Web results provide CONTEXT (e.g. a general formula the agent then computes with) but are
NOT citable evidence: the verifiable-citation invariant is built on corpus chunk_ids, which
are stable and re-checkable. The tool description tells the model this explicitly."""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from sciresearch.tools.base import Tool, ToolContext, ToolResult, error_result

_MAX_K = 8


class WebSearcher:
    """Thin async wrapper over Tavily (sync SDK run in a thread)."""

    def __init__(self, api_key: str) -> None:
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=api_key)

    async def search(self, query: str, k: int) -> list[dict[str, Any]]:
        def _do() -> dict[str, Any]:
            return self._client.search(query=query, max_results=k)

        resp = await asyncio.to_thread(_do)
        out: list[dict[str, Any]] = []
        for r in resp.get("results", []):
            out.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": (r.get("content", "") or "")[:400],
                }
            )
        return out


class WebSearchArgs(BaseModel):
    query: str = Field(description="Web search query.")
    k: int = Field(default=5, ge=1, le=_MAX_K, description="Number of results (1-8).")


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the public web for information OUTSIDE the local corpus — e.g. a general "
        "formula, a definition, or context the papers don't provide. Returns title/url/snippet. "
        "Use it sparingly. NOTE: web results are background context, not citable evidence — "
        "ground your final claims in corpus chunk_ids, and note web-derived reasoning in limitations."
    )
    args_model = WebSearchArgs

    async def run(self, args: WebSearchArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        if ctx.web is None:
            return error_result(
                "WebDisabled",
                "web search is not enabled or no API key is configured",
                "rely on the local corpus and the python tool instead",
            )
        results = await ctx.web.search(args.query, args.k)
        if not results:
            return ToolResult(
                ok=True,
                observation=f"No web results for {args.query!r}.",
                summary=f"web '{args.query[:40]}' -> 0",
                data={"results": []},
            )
        lines = [f"Web results for {args.query!r} (context only — not citable):"]
        for r in results:
            lines.append(f"- {r['title']}\n  {r['url']}\n  {r['snippet']}")
        return ToolResult(
            ok=True,
            observation="\n".join(lines),
            summary=f"web '{args.query[:40]}' -> {len(results)}",
            data={"results": results},
        )
