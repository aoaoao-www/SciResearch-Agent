"""Multi-agent orchestration (P3).

A lead agent decomposes a complex question into INDEPENDENT sub-questions, runs one
single-agent (`Agent`) per sub-question IN PARALLEL, then synthesizes their grounded
findings into one verified, cited report.

Why this earns its place (it must — §17 warns against pseudo-complexity): on questions
with separable parts, parallel sub-agents (a) cut wall-clock latency vs doing the parts
sequentially, and (b) give each part its own fresh context/budget so it isn't diluted.
The eval measures this against the single agent; if a question is atomic, decomposition
returns one sub-question and this degrades gracefully to the single-agent path.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from typing import Any

from sciresearch.config import Config
from sciresearch.core.orchestrator import build_agent
from sciresearch.core.prompts import DECOMPOSE_SYSTEM, SYNTHESIZE_SYSTEM
from sciresearch.core.reporting import (
    assemble_report,
    compute_confidence,
    flag_unverified_citations,
)
from sciresearch.core.state import AgentState
from sciresearch.core.verify import Verifier
from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import FinishArgs, FinishClaim, Report
from sciresearch.tools.registry import build_registry

EmitFn = Callable[[dict[str, Any]], None]

_DECOMPOSE_TOOL = {
    "type": "function",
    "function": {
        "name": "decompose",
        "description": "Provide the sub-questions to research in parallel.",
        "parameters": {
            "type": "object",
            "properties": {
                "subquestions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Independent sub-questions (or a single one if the question is atomic).",
                }
            },
            "required": ["subquestions"],
        },
    },
}


class MultiAgent:
    def __init__(self, cfg: Config, store: VectorStore, max_subagents: int = 4) -> None:
        self.cfg = cfg
        self.store = store
        self.lead_llm = LLMProvider(cfg.model)
        # Independent verification judge (cross-model); else reuse the lead model.
        self.verify_llm = LLMProvider(cfg.verify) if cfg.verify is not None else self.lead_llm
        self.verifier = Verifier()
        self.max_subagents = max_subagents
        self.sub_tokens = 0
        self.last_steps = 0

    @property
    def total_tokens(self) -> int:
        return self.lead_llm.total_usage.total_tokens + self.sub_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.lead_llm.total_cost_usd

    async def run(self, goal: str, emit: EmitFn | None = None) -> Report:
        """One-shot multi-agent research (no cross-turn memory)."""
        return await self.run_turn(goal, [], emit)

    async def run_turn(
        self, goal: str, history: list[dict[str, Any]], emit: EmitFn | None = None
    ) -> Report:
        """Run one multi-agent turn. ``history`` is the prior clean Q&A (for a session): it lets
        the decompose/synthesize steps resolve follow-up references before fan-out. Sub-agents
        always receive self-contained sub-questions, so they stay stateless."""

        def _emit(ev: dict[str, Any]) -> None:
            if emit is not None:
                emit(ev)

        traj_id = uuid.uuid4().hex[:12]
        _emit({"type": "start", "goal": goal, "trajectory_id": traj_id})

        subqs = await self._decompose(goal, history)
        _emit({"type": "plan", "subquestions": subqs})

        results = await asyncio.gather(
            *(self._run_sub(i, sq, _emit) for i, sq in enumerate(subqs))
        )

        _emit({"type": "synthesize", "n_subagents": len(results)})
        summary = await self._synthesize(goal, results, history)
        finish = self._merge(summary, results)

        state = AgentState(goal=goal)
        for _, rep, _, _ in results:
            signal = rep.confidence_signals.get("retrieval_relevance", rep.confidence)
            state.record_retrieval_scores([signal])

        report = assemble_report(goal, finish, state, self.store, traj_id)
        report = await self.verifier.verify_report(report, self.store, self.verify_llm)
        report.confidence, report.confidence_signals = compute_confidence(
            report.claims, state.retrieval_scores
        )
        flag_unverified_citations(report)
        report.trajectory_id = traj_id

        self.last_steps = 2 + sum(steps for _, _, steps, _ in results)  # decompose+synthesize + subs
        _emit(
            {
                "type": "done",
                "trajectory_id": traj_id,
                "confidence": report.confidence,
                "steps": self.last_steps,
                "n_subagents": len(results),
            }
        )
        return report

    async def _decompose(self, goal: str, history: list[dict[str, Any]]) -> list[str]:
        messages = [
            {"role": "system", "content": DECOMPOSE_SYSTEM},
            *history,
            {"role": "user", "content": f"Question: {goal}\n\nMax sub-questions: {self.max_subagents}"},
        ]
        try:
            resp = await self.lead_llm.chat(
                messages, tools=[_DECOMPOSE_TOOL], tool_choice="auto", temperature=0.0
            )
        except Exception:  # decomposition failure -> fall back to single agent
            return [goal]
        for c in resp.tool_calls:
            if c.name == "decompose" and c.parse_error is None:
                subs = [s for s in (c.arguments.get("subquestions") or []) if isinstance(s, str) and s.strip()]
                return subs[: self.max_subagents] or [goal]
        return [goal]

    async def _run_sub(
        self, idx: int, sq: str, emit: EmitFn
    ) -> tuple[str, Report, int, int]:
        emit({"type": "subagent_start", "index": idx, "question": sq})
        agent = build_agent(self.cfg, build_registry(self.cfg), self.store)
        steps = {"n": 0}

        def sub_emit(ev: dict[str, Any]) -> None:
            if ev.get("type") == "model_step":
                steps["n"] = ev["step"]

        report = await agent.run(sq, emit=sub_emit)
        toks = agent.llm.total_usage.total_tokens
        self.sub_tokens += toks
        emit(
            {
                "type": "subagent_done",
                "index": idx,
                "question": sq,
                "confidence": report.confidence,
                "steps": steps["n"],
            }
        )
        return sq, report, steps["n"], toks

    async def _synthesize(
        self, goal: str, results: list[tuple[str, Report, int, int]], history: list[dict[str, Any]]
    ) -> str:
        parts = [
            f"Sub-question {i + 1}: {sq}\nFindings: {rep.summary}"
            for i, (sq, rep, _, _) in enumerate(results)
        ]
        messages = [
            {"role": "system", "content": SYNTHESIZE_SYSTEM},
            *history,
            {
                "role": "user",
                "content": f"ORIGINAL QUESTION:\n{goal}\n\nSUB-AGENT FINDINGS:\n" + "\n\n".join(parts),
            },
        ]
        try:
            resp = await self.lead_llm.chat(messages, temperature=self.cfg.model.temperature)
            if resp.text.strip():
                return resp.text
        except Exception:
            pass
        return "\n\n".join(f"{sq}: {rep.summary}" for sq, rep, _, _ in results)

    def _merge(self, summary: str, results: list[tuple[str, Report, int, int]]) -> FinishArgs:
        claims: list[FinishClaim] = []
        limitations: list[str] = []
        for sq, rep, _, _ in results:
            cid_to_chunk = {c.id: c.chunk_id for c in rep.citations}
            for cl in rep.claims:
                # Drop a sub-agent's budget-exhaustion placeholder so it doesn't pollute the merge.
                if "not synthesized into a verified answer" in cl.text:
                    continue
                chunk_ids = [cid_to_chunk[i] for i in cl.citations if i in cid_to_chunk]
                claims.append(FinishClaim(text=cl.text, citation_chunk_ids=chunk_ids))
            if rep.limitations.strip():
                limitations.append(f"[{sq[:50]}] {rep.limitations.strip()}")
        return FinishArgs(summary=summary, claims=claims, limitations="\n".join(limitations))


def build_multi_agent(cfg: Config, store: VectorStore, max_subagents: int | None = None) -> MultiAgent:
    return MultiAgent(cfg, store, max_subagents=max_subagents or 4)
