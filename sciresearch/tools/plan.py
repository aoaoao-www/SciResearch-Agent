"""update_plan — lets the model maintain a living to-do list of sub-questions.

This is what makes "re-planning" real and observable: the model adds sub-questions as
it discovers them and marks them done as it answers them (§7). The plan is state the
model edits, not a fixed pipeline.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from sciresearch.core.state import PlanItem
from sciresearch.tools.base import Tool, ToolContext, ToolResult


class UpdatePlanArgs(BaseModel):
    items: list[str] = Field(
        default_factory=list,
        description="The full current plan as a list of sub-question strings (replaces the plan). "
        "Prefix an item with 'DONE: ' to mark it completed.",
    )


class UpdatePlanTool(Tool):
    name = "update_plan"
    description = (
        "Lay out or revise your research plan as a list of sub-questions. Call it at the "
        "start, and again whenever you learn something that changes the plan (mark items "
        "done by prefixing 'DONE: ', add new sub-questions). Keeps your reasoning organized."
    )
    args_model = UpdatePlanArgs

    async def run(self, args: UpdatePlanArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        plan: list[PlanItem] = []
        for raw in args.items:
            text = raw.strip()
            if text.upper().startswith("DONE:"):
                plan.append(PlanItem(text=text[5:].strip(), status="done"))
            else:
                plan.append(PlanItem(text=text, status="pending"))
        ctx.state.plan = plan
        rendered = ctx.state.render_plan()
        return ToolResult(
            ok=True,
            observation=f"Plan updated:\n{rendered}",
            summary=f"plan: {len(plan)} items",
            data={"plan": [{"text": p.text, "status": p.status} for p in plan]},
        )
