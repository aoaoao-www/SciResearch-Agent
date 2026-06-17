"""The agent orchestrator — the project's heart (§5).

The loop does five things and nothing more: let the model decide the next action,
execute tool calls with structured error recovery, enforce the budget + loop guard,
compact context, and on termination assemble + verify a cited report. Control flow
belongs to the model; this code only provides tools and guardrails.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from sciresearch.config import Config
from sciresearch.core.context import compact
from sciresearch.core.prompts import (
    FORCE_FINISH,
    NUDGE_NO_ACTION,
    NUDGE_REPEAT,
    system_prompt,
)
from sciresearch.core.reporting import finalize_report
from sciresearch.core.state import AgentState, Budget, ToolRecord
from sciresearch.infra.embeddings import Embedder
from sciresearch.infra.llm import LLMProvider, ToolCall, tool_result_message
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import FinishArgs, FinishClaim, Report
from sciresearch.tools.base import ToolContext, ToolRegistry, ToolResult

EmitFn = Callable[[dict[str, Any]], None]


class Agent:
    def __init__(
        self,
        cfg: Config,
        llm: LLMProvider,
        store: VectorStore,
        embedder: Embedder,
        registry: ToolRegistry,
        web: Any | None = None,
        verifier: Any | None = None,
        vision: Any | None = None,
        reranker: Any | None = None,
        verify_llm: LLMProvider | None = None,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.store = store
        self.embedder = embedder
        self.registry = registry
        self.web = web
        self.verifier = verifier  # set in P1; None => skip semantic verification
        self.vision = vision  # VisionProvider for read_figure; None => figures unavailable
        self.reranker = reranker  # cross-encoder reranker; None => hybrid scores only
        # Independent judge for verify_claim/verify_report; falls back to the main model.
        self.verify_llm = verify_llm or llm

    @property
    def total_tokens(self) -> int:
        """Main-model tokens for this run (the research loop). The judge runs on a separate
        provider and is accounted separately."""
        return self.llm.total_usage.total_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.llm.total_cost_usd

    async def run(self, goal: str, emit: EmitFn | None = None) -> Report:
        """One-shot research on a single goal (fresh transcript, no cross-turn memory)."""
        state = AgentState(goal=goal, repeat_limit=self.cfg.agent.repeat_limit)
        ctx = ToolContext(
            cfg=self.cfg,
            store=self.store,
            embedder=self.embedder,
            llm=self.llm,
            state=state,
            web=self.web,
            vision=self.vision,
            reranker=self.reranker,
            verify_llm=self.verify_llm,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt(self.registry.names(), self.store.doc_ids())},
            {"role": "user", "content": goal},
        ]
        return await self.run_turn(goal, messages, ctx, emit)

    async def run_turn(
        self,
        goal: str,
        messages: list[dict[str, Any]],
        ctx: ToolContext,
        emit: EmitFn | None = None,
    ) -> Report:
        """Run ONE research turn against an existing transcript.

        ``messages`` must already contain the system prompt, any prior-turn history, and the new
        user goal as the final message. State/budget are fresh per turn, so cross-turn memory
        lives only in the transcript — that is what makes a multi-turn ``Session`` work.
        """

        def _emit(event: dict[str, Any]) -> None:
            if emit is not None:
                emit(event)

        state = ctx.state
        budget = Budget(
            max_steps=self.cfg.agent.max_steps,
            max_tokens=self.cfg.agent.max_tokens,
            max_usd=self.cfg.agent.max_usd,
            tool_call_limits=dict(self.cfg.agent.tool_call_limits),
        )
        trajectory_id = uuid.uuid4().hex[:12]
        tool_schemas = self.registry.schemas()
        _emit({"type": "start", "goal": goal, "trajectory_id": trajectory_id})

        while not state.done and budget.ok():
            budget.tick_step()
            resp = await self.llm.chat(
                messages, tools=tool_schemas, temperature=self.cfg.model.temperature
            )
            budget.charge(resp.usage.total_tokens, resp.cost_usd)
            messages.append(resp.message)
            _emit(
                {
                    "type": "model_step",
                    "step": budget.steps,
                    "text": resp.text,
                    "tool_calls": [c.name for c in resp.tool_calls],
                    "budget": budget.snapshot(),
                }
            )

            if resp.has_tool_calls:
                for call in resp.tool_calls:
                    obs = await self._handle_call(call, ctx, budget, state, _emit)
                    messages.append(tool_result_message(call.id, obs))
                    if state.done:
                        # finish was called; acknowledge any remaining calls so the
                        # transcript stays valid, then stop.
                        continue
            elif resp.text.strip():
                # The model "thought" without acting. Push it to act or finish.
                messages.append({"role": "user", "content": NUDGE_NO_ACTION})
            else:
                messages.append({"role": "user", "content": NUDGE_NO_ACTION})

            messages = compact(messages, self.cfg.agent.ctx_token_budget)

        # Termination: model finished, or budget exhausted -> force a best-effort finish.
        if state.pending_finish is None:
            reason = budget.stop_reason() or "loop ended"
            _emit({"type": "force_finish", "reason": reason})
            state.pending_finish = await self._force_finish(messages, ctx) or self._fallback_finish(
                state, reason
            )

        # Verifiable termination (§8): one shared finalize path (assemble → verify → confidence
        # → flag). verifier is None before P1, which skips the verify pass.
        report = await finalize_report(
            goal, state.pending_finish, state, self.store, trajectory_id,
            verifier=self.verifier, verify_llm=self.verify_llm,
        )
        _emit(
            {
                "type": "done",
                "trajectory_id": trajectory_id,
                "confidence": report.confidence,
                "budget": budget.snapshot(),
                "steps": budget.steps,
            }
        )
        return report

    async def _handle_call(
        self, call: ToolCall, ctx: ToolContext, budget: Budget, state: AgentState, emit: EmitFn
    ) -> str:
        # Already finishing: don't run more tools, just acknowledge the call id.
        if state.done:
            return "Skipped — the report was already submitted via finish."

        # Loop guard: identical (name, args) repeated past the limit -> nudge instead.
        if state.is_repeating(call):
            emit({"type": "loop_guard", "tool": call.name})
            return NUDGE_REPEAT

        # Per-tool budget cap.
        if not budget.tool_allowed(call.name):
            return (
                f"ERROR [ToolBudget]: '{call.name}' has hit its call limit for this run.\n"
                "Suggestion: use a different tool or call finish with what you have."
            )

        state.register_call(call)
        budget.charge_tool(call.name)
        emit({"type": "tool_call", "tool": call.name, "args": call.arguments})

        t0 = time.perf_counter()
        result: ToolResult = await self.registry.dispatch(
            call.name, call.arguments, ctx, parse_error=call.parse_error
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        state.tool_history.append(
            ToolRecord(
                step=budget.steps,
                name=call.name,
                args=call.arguments,
                ok=result.ok,
                summary=result.summary,
                observation=result.observation,
                latency_ms=latency_ms,
            )
        )
        emit(
            {
                "type": "observation",
                "tool": call.name,
                "ok": result.ok,
                "summary": result.summary,
                "latency_ms": round(latency_ms, 1),
            }
        )

        if call.name == "finish" and result.ok:
            state.done = True
        return result.observation

    async def _force_finish(self, messages: list[dict[str, Any]], ctx: ToolContext) -> FinishArgs | None:
        finish_tool = self.registry.get("finish")
        if finish_tool is None:
            return None
        msgs = [*messages, {"role": "user", "content": FORCE_FINISH}]
        try:
            resp = await self.llm.chat(
                msgs,
                tools=[finish_tool.openai_schema()],
                tool_choice={"type": "function", "function": {"name": "finish"}},
            )
        except Exception:
            return None
        for call in resp.tool_calls:
            if call.name == "finish" and call.parse_error is None:
                try:
                    return FinishArgs.model_validate(call.arguments)
                except Exception:
                    return None
        return None

    def _fallback_finish(self, state: AgentState, reason: str) -> FinishArgs:
        cited = state.collected_chunk_ids[:8]
        return FinishArgs(
            summary=(
                "The agent could not produce a complete answer before its budget ran out "
                f"({reason}). Below is a best-effort partial result based on the evidence "
                "gathered so far."
            ),
            claims=[
                FinishClaim(
                    text="Partial evidence was gathered but not synthesized into a verified answer.",
                    citation_chunk_ids=cited,
                )
            ],
            limitations=(
                f"Run terminated early: {reason}. Treat this answer as incomplete; "
                "re-run with a larger step/token budget for a full result."
            ),
        )


def build_agent(cfg: Config, registry: ToolRegistry, store: VectorStore) -> Agent:
    """Wire up an Agent from config + a loaded store, including web + verifier."""
    from sciresearch.core.verify import Verifier

    llm = LLMProvider(cfg.model)
    # Independent verification judge (cross-model) when configured; else reuse the main model.
    verify_llm = LLMProvider(cfg.verify) if cfg.verify is not None else llm
    embedder = Embedder(cfg.embedding, cfg.abs_path(cfg.embedding.cache_dir))

    web = None
    if cfg.tools.web_search and cfg.tools.tavily_api_key:
        from sciresearch.tools.web import WebSearcher

        web = WebSearcher(cfg.tools.tavily_api_key)

    vision = None
    if cfg.vision is not None and cfg.vision.enabled:
        from sciresearch.infra.vision import VisionProvider

        vision = VisionProvider(cfg.vision)

    reranker = None
    if cfg.retrieval.rerank:
        from sciresearch.infra.reranker import Reranker

        reranker = Reranker(cfg.embedding.base_url, cfg.embedding.api_key, cfg.retrieval.rerank_model)

    return Agent(
        cfg=cfg,
        llm=llm,
        store=store,
        embedder=embedder,
        registry=registry,
        web=web,
        verifier=Verifier(),
        vision=vision,
        reranker=reranker,
        verify_llm=verify_llm,
    )
