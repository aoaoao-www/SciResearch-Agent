"""read_figure — "look at" a figure/table/chart image and get a text description.

The reasoning model is text-only; this tool routes a MinerU-extracted figure image (by its
fig_id, e.g. [fig1]/[tab2] shown in search/read_document) plus the current question to the
vision model, and returns a textual description into the loop. Lets the agent use results
figures and visualizations, not just body text."""

from __future__ import annotations

from pydantic import BaseModel, Field

from sciresearch.tools.base import Tool, ToolContext, ToolResult, error_result


class ReadFigureArgs(BaseModel):
    doc_id: str = Field(description="The doc_id containing the figure.")
    fig_id: str = Field(description="The figure id shown in brackets, e.g. 'fig1', 'tab2', 'chart1'.")


class ReadFigureTool(Tool):
    name = "read_figure"
    description = (
        "Look at a figure/chart image with the vision model. Use SPARINGLY, as a LAST RESORT: "
        "table contents and figure captions are ALREADY extracted as text by read_document/search, "
        "so read those FIRST and only call this if the answer truly needs visual detail not in the "
        "text — e.g. a value read off a plotted curve, a diagram's structure, or a qualitative image. "
        "Each call is a slow extra round-trip. Pass the fig_id shown in brackets (e.g. [fig1], [tab2])."
    )
    args_model = ReadFigureArgs

    async def run(self, args: ReadFigureArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        if ctx.vision is None:
            return error_result(
                "VisionDisabled",
                "no vision model is configured",
                "rely on the body text / tables; figure images are unavailable",
            )
        fig = ctx.store.get_figure(args.doc_id, args.fig_id)
        if fig is None:
            available = [f["fig_id"] for f in ctx.store.get_figures(args.doc_id)][:30]
            return error_result(
                "FigureNotFound",
                f"no figure '{args.fig_id}' in document '{args.doc_id}'",
                f"available figure ids: {', '.join(available) or '(none)'}",
            )

        description = await ctx.vision.describe(fig["image_path"], ctx.state.goal)
        caption = (fig.get("caption") or "").strip()
        observation = (
            f"[{args.fig_id}] {fig['kind']} on page {fig['page']} of '{args.doc_id}'.\n"
            f"Caption: {caption or '(none)'}\n"
            f"Visual description: {description}"
        )
        return ToolResult(
            ok=True,
            observation=observation,
            summary=f"read_figure {args.doc_id}/{args.fig_id} (p{fig['page']})",
            data={"fig_id": args.fig_id, "page": fig["page"], "kind": fig["kind"]},
        )
