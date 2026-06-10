"""LangGraph orchestration of the SAME agent — to contrast 'framework' vs 'hand-written'.

Reuses everything that matters — the tool registry, ``dispatch`` (structured error recovery),
``Budget`` (loop/step/cost guards via ``_handle_call``), the ``Verifier``, and report assembly —
and swaps ONLY the loop for a LangGraph ``StateGraph``:

    START → agent ──(has tool_calls)──► tools ──(not done)──► agent
                 └──(no tool_calls)──► agent (nudged)
                 └──(budget exhausted)──► END
    tools ──(done / budget exhausted)──► END

Two entry points:
* ``run`` — one-shot, no checkpointer.
* ``run_thread`` / :class:`LangGraphSession` — multi-turn with **persistent memory** via the
  framework's own ``AsyncSqliteSaver`` checkpointer, keyed by ``thread_id``. Reopen the same
  thread_id (even after a restart) and the conversation resumes from SQLite. This is the
  LangGraph-native counterpart to the hand-written SessionStore — two idiomatic ways to persist.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from sciresearch.config import Config
from sciresearch.core.context import compact
from sciresearch.core.orchestrator import Agent, EmitFn, build_agent
from sciresearch.core.prompts import NUDGE_NO_ACTION, system_prompt
from sciresearch.core.reporting import (
    assemble_report,
    compute_confidence,
    flag_unverified_citations,
)
from sciresearch.core.state import AgentState, Budget
from sciresearch.core.store import Turn
from sciresearch.infra.llm import tool_result_message
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Report
from sciresearch.tools.base import ToolContext


class GraphState(TypedDict):
    # No reducer: nodes return the full updated transcript (overwrite semantics).
    messages: list[dict[str, Any]]


class _Run:
    """Per-run scratch: the fresh state/budget/ctx and the compiled-graph closures."""

    def __init__(self, agent: Agent, goal: str, emit: EmitFn | None) -> None:
        self.a = agent
        self.goal = goal
        self._emit_cb = emit
        self.state = AgentState(goal=goal, repeat_limit=agent.cfg.agent.repeat_limit)
        self.budget = Budget(
            max_steps=agent.cfg.agent.max_steps,
            max_tokens=agent.cfg.agent.max_tokens,
            max_usd=agent.cfg.agent.max_usd,
            tool_call_limits=dict(agent.cfg.agent.tool_call_limits),
        )
        self.ctx = ToolContext(
            cfg=agent.cfg, store=agent.store, embedder=agent.embedder, llm=agent.llm,
            state=self.state, web=agent.web, vision=agent.vision, reranker=agent.reranker,
            verify_llm=agent.verify_llm,
        )
        self.traj_id = uuid.uuid4().hex[:12]
        self.tool_schemas = agent.registry.schemas()
        self.scratch: dict[str, Any] = {"calls": []}

    def emit(self, ev: dict[str, Any]) -> None:
        if self._emit_cb is not None:
            self._emit_cb(ev)

    def system_message(self) -> dict[str, str]:
        return {"role": "system", "content": system_prompt(self.a.registry.names(), self.a.store.doc_ids())}

    def build_graph(self) -> StateGraph:
        a, budget, state, ctx, scratch = self.a, self.budget, self.state, self.ctx, self.scratch

        async def agent_node(gstate: GraphState) -> dict[str, Any]:
            messages = gstate["messages"]
            budget.tick_step()
            resp = await a.llm.chat(messages, tools=self.tool_schemas, temperature=a.cfg.model.temperature)
            budget.charge(resp.usage.total_tokens, resp.cost_usd)
            messages = [*messages, resp.message]
            scratch["calls"] = resp.tool_calls
            self.emit({
                "type": "model_step", "step": budget.steps, "text": resp.text,
                "tool_calls": [c.name for c in resp.tool_calls], "budget": budget.snapshot(),
            })
            if not resp.tool_calls:
                messages = [*messages, {"role": "user", "content": NUDGE_NO_ACTION}]
            return {"messages": compact(messages, a.cfg.agent.ctx_token_budget)}

        async def tools_node(gstate: GraphState) -> dict[str, Any]:
            messages = gstate["messages"]
            for call in scratch.get("calls", []):
                obs = await a._handle_call(call, ctx, budget, state, self.emit)
                messages = [*messages, tool_result_message(call.id, obs)]
            return {"messages": compact(messages, a.cfg.agent.ctx_token_budget)}

        def route_after_agent(_: GraphState) -> str:
            if not budget.ok():
                return END
            return "tools" if scratch.get("calls") else "agent"

        def route_after_tools(_: GraphState) -> str:
            return END if (state.done or not budget.ok()) else "agent"

        graph = StateGraph(GraphState)
        graph.add_node("agent", agent_node)  # type: ignore[call-overload]  # langgraph stub friction
        graph.add_node("tools", tools_node)  # type: ignore[call-overload]
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "agent": "agent", END: END})
        graph.add_conditional_edges("tools", route_after_tools, {"agent": "agent", END: END})
        return graph

    async def finalize(self, messages: list[dict[str, Any]]) -> Report:
        a, state, budget = self.a, self.state, self.budget
        if state.pending_finish is None:
            reason = budget.stop_reason() or "loop ended"
            self.emit({"type": "force_finish", "reason": reason})
            state.pending_finish = await a._force_finish(messages, self.ctx) or a._fallback_finish(
                state, reason
            )
        report = assemble_report(self.goal, state.pending_finish, state, a.store, self.traj_id)
        if a.verifier is not None:
            report = await a.verifier.verify_report(report, a.store, a.verify_llm)
            report.confidence, report.confidence_signals = compute_confidence(
                report.claims, state.retrieval_scores
            )
            flag_unverified_citations(report)
        report.trajectory_id = self.traj_id
        self.emit({
            "type": "done", "trajectory_id": self.traj_id, "confidence": report.confidence,
            "budget": budget.snapshot(), "steps": budget.steps,
        })
        return report


class LangGraphAgent:
    """Runs the agent loop as a LangGraph graph. Same surface (``run``, ``llm``) as :class:`Agent`."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.llm = agent.llm

    @property
    def total_cost_usd(self) -> float:
        return self.agent.llm.total_cost_usd

    @property
    def total_tokens(self) -> int:
        return self.agent.llm.total_usage.total_tokens

    def _recursion_limit(self) -> int:
        return self.agent.cfg.agent.max_steps * 2 + 10

    async def run(self, goal: str, emit: EmitFn | None = None) -> Report:
        """One-shot research (no checkpointer)."""
        r = _Run(self.agent, goal, emit)
        r.emit({"type": "start", "goal": goal, "trajectory_id": r.traj_id})
        compiled = r.build_graph().compile()
        init: GraphState = {"messages": [r.system_message(), {"role": "user", "content": goal}]}
        config: RunnableConfig = {"recursion_limit": self._recursion_limit()}
        final = await compiled.ainvoke(init, config=config)
        return await r.finalize(final["messages"])

    async def run_thread(self, goal: str, thread_id: str, emit: EmitFn | None = None) -> Report:
        """One turn of a persistent conversation: resume prior messages for ``thread_id`` from the
        SQLite checkpoint (survives restarts), append this question, run, and persist."""
        r = _Run(self.agent, goal, emit)
        r.emit({"type": "start", "goal": goal, "trajectory_id": r.traj_id})
        db = self.agent.cfg.abs_path(".cache/langgraph_checkpoints.sqlite")
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self._recursion_limit(),
        }
        async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
            compiled = r.build_graph().compile(checkpointer=saver)
            snap = await compiled.aget_state(config)
            prior = list(snap.values.get("messages", [])) if (snap and snap.values) else []
            if not prior:
                prior = [r.system_message()]
            init: GraphState = {"messages": [*prior, {"role": "user", "content": goal}]}
            final = await compiled.ainvoke(init, config=config)
            messages = final["messages"]
        return await r.finalize(messages)


class LangGraphSession:
    """Multi-turn LangGraph session whose memory persists via the SqliteSaver checkpoint (by
    ``thread_id``). Reopen the same thread_id after a restart and the agent still remembers."""

    def __init__(self, agent: LangGraphAgent, thread_id: str) -> None:
        self.agent = agent
        self.thread_id = thread_id
        self.history: list[Turn] = []

    @property
    def total_tokens(self) -> int:
        return self.agent.total_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.agent.total_cost_usd

    def reset(self) -> None:
        # Abandon the old checkpoint thread by rotating to a fresh id.
        self.history = []
        self.thread_id = uuid.uuid4().hex[:12]

    async def ask(self, question: str, emit: EmitFn | None = None) -> Report:
        report = await self.agent.run_thread(question, self.thread_id, emit)
        self.history.append(Turn(question, report.summary, report.confidence))
        return report


def build_langgraph_agent(cfg: Config, store: VectorStore) -> LangGraphAgent:
    from sciresearch.tools.registry import build_registry

    return LangGraphAgent(build_agent(cfg, build_registry(cfg), store))


def build_langgraph_session(cfg: Config, store: VectorStore, thread_id: str) -> LangGraphSession:
    return LangGraphSession(build_langgraph_agent(cfg, store), thread_id)
