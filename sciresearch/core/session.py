"""Multi-turn research session with in-session memory + optional cross-restart persistence.

The cleaned Q&A transcript IS the cross-turn memory: each turn the agent sees all prior
questions and answers, so follow-ups like "compare that with X" or "what are its limitations?"
resolve against earlier turns. We persist only the clean question/answer pairs (not every raw
tool exchange), so the session stays lean over many turns.

If a :class:`SessionStore` + ``session_id`` are provided, turns are saved to SQLite and replayed
on construction — so a server restart (or reopening with the same session id) restores the
conversation. Per-turn working state (budget, plan, loop-detection counters) is always FRESH, so
each answer's confidence reflects only that turn's evidence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sciresearch.core.prompts import SESSION_NOTE, system_prompt
from sciresearch.core.state import AgentState
from sciresearch.core.store import SessionStore, Turn
from sciresearch.tools.base import ToolContext

if TYPE_CHECKING:
    from sciresearch.core.multi import MultiAgent
    from sciresearch.core.orchestrator import Agent, EmitFn
    from sciresearch.schemas.report import Report


class Session:
    def __init__(
        self,
        agent: Agent,
        store: SessionStore | None = None,
        session_id: str | None = None,
    ) -> None:
        self.agent = agent
        content = system_prompt(agent.registry.names(), agent.store.doc_ids()) + SESSION_NOTE
        self._system: dict[str, Any] = {"role": "system", "content": content}
        self.transcript: list[dict[str, Any]] = [self._system]
        self.history: list[Turn] = []
        self._store = store
        self._session_id = session_id
        if store is not None and session_id is not None:
            self._replay(store.get(session_id))

    def _replay(self, turns: list[Turn]) -> None:
        for t in turns:
            self.transcript.append({"role": "user", "content": t.question})
            self.transcript.append({"role": "assistant", "content": t.answer})
            self.history.append(t)

    @property
    def total_tokens(self) -> int:
        return self.agent.llm.total_usage.total_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.agent.llm.total_cost_usd

    def reset(self) -> None:
        """Forget the conversation (keep the same agent/corpus); also clears any persisted copy."""
        self.transcript = [self._system]
        self.history = []
        if self._store is not None and self._session_id is not None:
            self._store.clear(self._session_id)

    async def ask(self, question: str, emit: EmitFn | None = None) -> Report:
        state = AgentState(goal=question, repeat_limit=self.agent.cfg.agent.repeat_limit)
        ctx = ToolContext(
            cfg=self.agent.cfg,
            store=self.agent.store,
            embedder=self.agent.embedder,
            llm=self.agent.llm,
            state=state,
            web=self.agent.web,
            vision=self.agent.vision,
            reranker=self.agent.reranker,
            verify_llm=self.agent.verify_llm,
        )
        # The turn works on a copy: prior clean history + this question. The loop appends its
        # raw tool exchanges to the copy only; we keep the persistent transcript lean.
        working = [*self.transcript, {"role": "user", "content": question}]
        report = await self.agent.run_turn(question, working, ctx, emit)

        turn = Turn(question=question, answer=report.summary, confidence=report.confidence)
        self.transcript.append({"role": "user", "content": question})
        self.transcript.append({"role": "assistant", "content": report.summary})
        self.history.append(turn)
        if self._store is not None and self._session_id is not None:
            self._store.append(self._session_id, turn)
        return report


class MultiSession:
    """A multi-turn session backed by the multi-agent orchestrator. Same memory model as
    ``Session`` (clean Q&A carried across turns), but the memory is fed to the lead agent's
    decompose/synthesize steps so follow-ups are resolved before fan-out to sub-agents."""

    def __init__(
        self,
        multi: MultiAgent,
        store: SessionStore | None = None,
        session_id: str | None = None,
    ) -> None:
        self.multi = multi
        self.memory: list[dict[str, Any]] = []  # clean Q&A messages for decompose context
        self.history: list[Turn] = []
        self._store = store
        self._session_id = session_id
        if store is not None and session_id is not None:
            for t in store.get(session_id):
                self.memory.append({"role": "user", "content": t.question})
                self.memory.append({"role": "assistant", "content": t.answer})
                self.history.append(t)

    @property
    def total_tokens(self) -> int:
        return self.multi.total_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.multi.total_cost_usd

    def reset(self) -> None:
        self.memory = []
        self.history = []
        if self._store is not None and self._session_id is not None:
            self._store.clear(self._session_id)

    async def ask(self, question: str, emit: EmitFn | None = None) -> Report:
        report = await self.multi.run_turn(question, list(self.memory), emit)
        turn = Turn(question=question, answer=report.summary, confidence=report.confidence)
        self.memory.append({"role": "user", "content": question})
        self.memory.append({"role": "assistant", "content": report.summary})
        self.history.append(turn)
        if self._store is not None and self._session_id is not None:
            self._store.append(self._session_id, turn)
        return report
