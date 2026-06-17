"""Complexity router: send a question to the cheapest engine that fits.

The single agent handles almost everything; the multi-agent path (decompose → parallel
sub-agents → synthesize) only earns its 2 extra lead calls + duplicate verify on questions with
separable, independent parts. One cheap classification call decides up front — so simple
questions never pay the multi-agent tax, and "degrade to single" is real (not decompose→1).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sciresearch.config import Config
from sciresearch.core.multi import build_multi_agent
from sciresearch.core.orchestrator import build_agent
from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Report
from sciresearch.tools.registry import build_registry

EmitFn = Callable[[dict[str, Any]], None]

_ROUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "route",
        "description": "Pick the engine for this research question.",
        "parameters": {
            "type": "object",
            "properties": {
                "engine": {
                    "type": "string",
                    "enum": ["single", "multi"],
                    "description": "single = one agent loop; multi = parallel sub-agents",
                },
                "reason": {"type": "string", "description": "one short clause"},
            },
            "required": ["engine"],
        },
    },
}
_ROUTE_SYSTEM = (
    "You route a research question to an engine.\n"
    "- 'multi': the question covers TWO OR MORE DISTINCT subjects that can each be researched on "
    "their own and then combined — e.g. 'compare A, B and C', 'give the contribution AND the "
    "limitation of X, Y and Z', or several unrelated facts. If it names 2+ papers/methods/"
    "datasets to cover, choose 'multi' (each becomes a parallel sub-agent).\n"
    "- 'single': ONE subject, even if it needs multiple retrieval hops or a calculation.\n"
    "Answer by calling the route tool."
)


class Router:
    """Classifies a question (one cheap call) then runs the chosen engine. Exposes the same
    ``run`` / ``total_tokens`` / ``total_cost_usd`` interface as the engines it dispatches to."""

    def __init__(self, cfg: Config, store: VectorStore) -> None:
        self.cfg = cfg
        self.store = store
        self.llm = LLMProvider(cfg.model)  # the routing classification call
        self._runner: Any = None
        self.engine: str = "single"

    async def classify(self, goal: str) -> str:
        messages = [
            {"role": "system", "content": _ROUTE_SYSTEM},
            {"role": "user", "content": goal},
        ]
        try:
            resp = await self.llm.chat(
                messages, tools=[_ROUTE_TOOL], tool_choice="auto", temperature=0.0
            )
        except Exception:
            return "single"  # router failure ⇒ safe, cheaper default
        for c in resp.tool_calls:
            if c.name == "route" and c.parse_error is None:
                return "multi" if c.arguments.get("engine") == "multi" else "single"
        return "single"

    async def run(self, goal: str, emit: EmitFn | None = None) -> Report:
        self.engine = await self.classify(goal)
        if emit is not None:
            emit({"type": "route", "engine": self.engine})
        if self.engine == "multi":
            self._runner = build_multi_agent(self.cfg, self.store)
        else:
            self._runner = build_agent(self.cfg, build_registry(self.cfg), self.store)
        return await self._runner.run(goal, emit=emit)

    @property
    def total_tokens(self) -> int:
        sub = self._runner.total_tokens if self._runner is not None else 0
        return self.llm.total_usage.total_tokens + sub

    @property
    def total_cost_usd(self) -> float:
        sub = self._runner.total_cost_usd if self._runner is not None else 0.0
        return self.llm.total_cost_usd + sub


def build_router(cfg: Config, store: VectorStore) -> Router:
    return Router(cfg, store)
