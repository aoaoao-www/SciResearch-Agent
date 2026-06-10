"""verify_claim — lets the model self-check a claim against specific corpus chunks mid-loop.

Shares the exact judge primitive used by the post-loop verifier, so what the agent checks
and what the final report is graded on are consistent."""

from __future__ import annotations

from pydantic import BaseModel, Field

from sciresearch.core.verify import judge_claim
from sciresearch.tools.base import Tool, ToolContext, ToolResult


class VerifyClaimArgs(BaseModel):
    claim: str = Field(description="The claim to fact-check.")
    citation_ids: list[str] = Field(
        default_factory=list,
        description="chunk_ids whose text should support the claim (from search/read results).",
    )


class VerifyClaimTool(Tool):
    name = "verify_claim"
    description = (
        "Check whether a claim is actually supported by specific corpus chunks BEFORE you rely "
        "on it in your answer. Provide the claim and the chunk_ids that should back it. Returns "
        "supported/score/reason. Use it to self-check key or multi-hop conclusions and catch "
        "unsupported statements early."
    )
    args_model = VerifyClaimArgs

    async def run(self, args: VerifyClaimArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        evidence: list[str] = []
        missing: list[str] = []
        for cid in args.citation_ids:
            chunk = ctx.store.get_chunk(cid)
            if chunk is None:
                missing.append(cid)
            else:
                evidence.append(chunk.text)

        verdict = await judge_claim(ctx.verify_llm or ctx.llm, args.claim, evidence)
        obs = (
            f"supported={verdict.supported}  score={verdict.score:.2f}\n"
            f"reason: {verdict.reason}"
        )
        if missing:
            obs += f"\n(note: these chunk_ids did not resolve and were ignored: {', '.join(missing)})"
        return ToolResult(
            ok=True,
            observation=obs,
            summary=f"verify -> supported={verdict.supported} ({verdict.score:.2f})",
            data={
                "supported": verdict.supported,
                "score": verdict.score,
                "reason": verdict.reason,
                "missing": missing,
            },
        )
