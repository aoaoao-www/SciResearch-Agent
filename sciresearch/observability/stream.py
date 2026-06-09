"""Bridge the synchronous ``emit`` callback to an async SSE event stream.

The work runs as a task and pushes events into a queue; the async generator drains the queue
and yields events as they happen, then a final ``report`` event. A Tracer persists the run.
Per-run token/cost is a delta of a caller-supplied counter, so it is correct whether the
underlying LLM provider is fresh (one-shot agent) or reused (a multi-turn session).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Any

from sciresearch.config import Config
from sciresearch.observability.tracer import Tracer

if TYPE_CHECKING:
    from sciresearch.core.multi import MultiAgent
    from sciresearch.core.orchestrator import Agent, EmitFn
    from sciresearch.core.session import MultiSession, Session
    from sciresearch.schemas.report import Report

# A runner takes the emit callback and returns the produced Report.
Runner = Callable[["EmitFn"], Awaitable["Report"]]
# A usage probe returns the cumulative (tokens, usd) so far.
UsageProbe = Callable[[], tuple[int, float]]


async def _event_stream(
    run: Runner, usage: UsageProbe, cfg: Config, question: str
) -> AsyncIterator[dict[str, Any]]:
    tracer = Tracer(cfg.abs_path(cfg.observability.trace_dir))
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    done = asyncio.Event()
    holder: dict[str, Any] = {}
    tok0, usd0 = usage()

    def emit(ev: dict[str, Any]) -> None:
        tracer.emit(ev)
        queue.put_nowait(ev)

    async def _run() -> None:
        try:
            holder["report"] = await run(emit)
        except Exception as e:  # surface as a stream error, not a 500
            holder["error"] = repr(e)
        finally:
            done.set()

    task = asyncio.create_task(_run())
    try:
        while not (done.is_set() and queue.empty()):
            try:
                yield await asyncio.wait_for(queue.get(), timeout=0.25)
            except TimeoutError:
                continue
        await task

        if "report" in holder:
            report = holder["report"]
            tok1, usd1 = usage()
            tokens, usd = tok1 - tok0, usd1 - usd0
            tracer.finalize(report, tokens, usd)
            yield {
                "type": "report",
                "report": report.model_dump(),
                "markdown": report.render_markdown(),
                "tokens": tokens,
                "usd": round(usd, 6),
            }
        else:
            yield {"type": "error", "error": holder.get("error", "unknown error")}
    finally:
        tracer.close()


def agent_event_stream(agent: Agent, cfg: Config, question: str) -> AsyncIterator[dict[str, Any]]:
    return _event_stream(
        lambda emit: agent.run(question, emit=emit),
        lambda: (agent.llm.total_usage.total_tokens, agent.llm.total_cost_usd),
        cfg,
        question,
    )


def session_event_stream(
    session: Session | MultiSession, cfg: Config, question: str
) -> AsyncIterator[dict[str, Any]]:
    return _event_stream(
        lambda emit: session.ask(question, emit=emit),
        lambda: (session.total_tokens, session.total_cost_usd),
        cfg,
        question,
    )


def multi_event_stream(multi: MultiAgent, cfg: Config, question: str) -> AsyncIterator[dict[str, Any]]:
    return _event_stream(
        lambda emit: multi.run(question, emit=emit),
        lambda: (multi.total_tokens, multi.total_cost_usd),
        cfg,
        question,
    )
