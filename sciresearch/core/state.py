"""Agent working memory + the autonomy guardrails (Budget, loop detection).

These two concerns live together because they are the *state* the loop reasons over:
the plan/findings the model edits, and the counters that bound its autonomy (§7, §9).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sciresearch.infra.llm import ToolCall
    from sciresearch.schemas.report import FinishArgs, Report


@dataclass
class PlanItem:
    text: str
    status: str = "pending"  # pending | done

    def render(self) -> str:
        box = "x" if self.status == "done" else " "
        return f"[{box}] {self.text}"


@dataclass
class ToolRecord:
    step: int
    name: str
    args: dict[str, Any]
    ok: bool
    summary: str
    observation: str
    latency_ms: float


@dataclass
class Budget:
    """Hard bounds on the agent's autonomy. A value <= 0 disables that dimension."""

    max_steps: int
    max_tokens: int
    max_usd: float
    tool_call_limits: dict[str, int] = field(default_factory=dict)

    steps: int = 0
    tokens: int = 0
    usd: float = 0.0
    tool_counts: dict[str, int] = field(default_factory=dict)

    def tick_step(self) -> None:
        self.steps += 1

    def charge(self, total_tokens: int, usd: float) -> None:
        self.tokens += total_tokens
        self.usd += usd

    def charge_tool(self, name: str) -> None:
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1

    def tool_allowed(self, name: str) -> bool:
        limit = self.tool_call_limits.get(name)
        return limit is None or self.tool_counts.get(name, 0) < limit

    def ok(self) -> bool:
        return self.stop_reason() is None

    def stop_reason(self) -> str | None:
        if self.max_steps > 0 and self.steps >= self.max_steps:
            return f"step limit reached ({self.steps}/{self.max_steps})"
        if self.max_tokens > 0 and self.tokens >= self.max_tokens:
            return f"token limit reached ({self.tokens}/{self.max_tokens})"
        if self.max_usd > 0 and self.usd >= self.max_usd:
            return f"cost limit reached (${self.usd:.4f}/${self.max_usd})"
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "tokens": self.tokens,
            "usd": round(self.usd, 6),
            "tool_counts": dict(self.tool_counts),
        }


class AgentState:
    def __init__(self, goal: str, repeat_limit: int = 2) -> None:
        self.goal = goal
        self.repeat_limit = repeat_limit
        self.plan: list[PlanItem] = []
        self.scratchpad: list[str] = []
        self.tool_history: list[ToolRecord] = []
        self.retrieval_scores: list[float] = []  # signal for confidence (§8)
        self.collected_chunk_ids: list[str] = []  # evidence pool seen during the run
        self._call_counts: dict[str, int] = {}
        self.pending_finish: FinishArgs | None = None
        self.report: Report | None = None
        self.done = False

    # ---- loop / repeat detection ----------------------------------------

    @staticmethod
    def _fingerprint(call: ToolCall) -> str:
        try:
            args = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            args = str(call.arguments)
        return f"{call.name}::{args}"

    def is_repeating(self, call: ToolCall) -> bool:
        return self._call_counts.get(self._fingerprint(call), 0) >= self.repeat_limit

    def register_call(self, call: ToolCall) -> int:
        fp = self._fingerprint(call)
        self._call_counts[fp] = self._call_counts.get(fp, 0) + 1
        return self._call_counts[fp]

    # ---- working memory updates -----------------------------------------

    def record_retrieval_scores(self, scores: list[float]) -> None:
        self.retrieval_scores.extend(scores)

    def note_chunks(self, chunk_ids: list[str]) -> None:
        for cid in chunk_ids:
            if cid not in self.collected_chunk_ids:
                self.collected_chunk_ids.append(cid)

    def render_plan(self) -> str:
        if not self.plan:
            return "(no plan yet)"
        return "\n".join(f"  {i + 1}. {p.render()}" for i, p in enumerate(self.plan))
