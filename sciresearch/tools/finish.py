"""finish — the model's signal that it has enough evidence to produce the final report.

The tool only *captures* the model's payload onto the state; the orchestrator then
assembles + verifies it (resolving chunk_ids, computing confidence). The model does not
get to set confidence — that is computed from reproducible signals (§8)."""

from __future__ import annotations

from sciresearch.schemas.report import FinishArgs
from sciresearch.tools.base import Tool, ToolContext, ToolResult


class FinishTool(Tool):
    name = "finish"
    description = (
        "Produce the final research report. Call this ONLY when you have gathered enough "
        "evidence. Provide: `summary` (the answer, with [n] markers), `claims` (each atomic "
        "claim with the chunk_ids that support it), and `limitations` (honest caveats / what "
        "you could not establish). Do not set confidence — it is computed from your evidence."
    )
    args_model = FinishArgs

    async def run(self, args: FinishArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        ctx.state.pending_finish = args
        return ToolResult(
            ok=True,
            observation="Final report received. Finalizing and verifying citations.",
            summary=f"finish: {len(args.claims)} claims",
            data={"claims": len(args.claims)},
        )
