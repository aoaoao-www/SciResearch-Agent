"""FastAPI app: SSE trajectory streaming + a non-streaming /ask + the live trace viewer.

Deliberately thin (a "薄" routing layer §13). The store is loaded once at startup and
shared (read-only during a run); a fresh Agent is built per request so token/cost counters
and any per-run state are isolated.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from sciresearch.api.viewer import VIEWER_HTML
from sciresearch.config import get_config
from sciresearch.core.orchestrator import Agent, build_agent
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.observability.stream import agent_event_stream, session_event_stream
from sciresearch.tools.registry import build_registry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cfg = get_config()
    index_dir = cfg.abs_path(cfg.retrieval.index_dir)
    if not VectorStore.exists(index_dir):
        raise RuntimeError(
            f"No index at {index_dir}. Run `uv run sciresearch ingest` before serving."
        )
    from sciresearch.core.store import SessionStore

    app.state.cfg = cfg
    app.state.store = VectorStore.load(index_dir)
    app.state.sessions = {}  # session_id -> Session | MultiSession (live, in-process)
    # Conversations persist here so memory survives a server restart (reopen with same id).
    app.state.session_store = SessionStore(cfg.abs_path(".cache/sessions.sqlite"))
    yield


app = FastAPI(title="SciResearch-Agent", lifespan=lifespan)


def _new_agent(app: FastAPI) -> Agent:
    cfg = app.state.cfg
    return build_agent(cfg, build_registry(cfg), app.state.store)


def _get_session(app: FastAPI, session_id: str, multi: bool) -> object:
    """Get or lazily create the session for this id, replaying persisted memory from SQLite."""
    sessions = app.state.sessions
    if session_id not in sessions:
        cfg, store, sstore = app.state.cfg, app.state.store, app.state.session_store
        if multi:
            from sciresearch.core.multi import build_multi_agent
            from sciresearch.core.session import MultiSession

            sessions[session_id] = MultiSession(
                build_multi_agent(cfg, store), store=sstore, session_id=session_id
            )
        else:
            from sciresearch.core.session import Session

            sessions[session_id] = Session(
                build_agent(cfg, build_registry(cfg), store), store=sstore, session_id=session_id
            )
    return sessions[session_id]


class AskBody(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return VIEWER_HTML


@app.get("/healthz")
async def healthz(request: Request) -> dict:
    store: VectorStore = request.app.state.store
    return {"status": "ok", "docs": store.doc_ids(), "chunks": len(store.chunks)}


@app.get("/stream")
async def stream(
    request: Request, q: str, session: str | None = None, multi: bool = False
) -> EventSourceResponse:
    cfg = request.app.state.cfg
    if session:
        sess = _get_session(request.app, session, multi)
        source = session_event_stream(sess, cfg, q)  # type: ignore[arg-type]
    else:
        source = agent_event_stream(_new_agent(request.app), cfg, q)

    async def gen() -> AsyncIterator[dict]:
        async for ev in source:
            yield {"event": ev["type"], "data": json.dumps(ev, ensure_ascii=False)}

    return EventSourceResponse(gen())


@app.post("/reset")
async def reset(request: Request, session: str) -> dict:
    """Drop a conversation's session — both the live one and its persisted SQLite copy."""
    existed = request.app.state.sessions.pop(session, None) is not None
    request.app.state.session_store.clear(session)
    return {"status": "ok", "cleared": existed}


@app.get("/history")
async def history(request: Request, session: str) -> dict:
    """Persisted Q&A turns for a session id — lets the viewer repaint a reopened conversation."""
    turns = request.app.state.session_store.get(session)
    return {"turns": [{"question": t.question, "answer": t.answer, "confidence": t.confidence} for t in turns]}


@app.get("/sessions")
async def sessions(request: Request) -> dict:
    """All saved conversations (id + title + turn count) — powers the conversation picker."""
    return {"sessions": request.app.state.session_store.summaries()}


@app.post("/ask")
async def ask(request: Request, body: AskBody) -> JSONResponse:
    agent = _new_agent(request.app)
    report = await agent.run(body.question)
    return JSONResponse(
        {
            "report": report.model_dump(),
            "markdown": report.render_markdown(),
            "tokens": agent.llm.total_usage.total_tokens,
            "usd": round(agent.llm.total_cost_usd, 6),
        }
    )
