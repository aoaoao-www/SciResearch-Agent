"""Command-line entry point for running single research tasks (debugging + demo)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel

from sciresearch.config import get_config
from sciresearch.core.orchestrator import build_agent
from sciresearch.infra.indexer import ingest_to_disk
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.tools.registry import build_registry

# The trajectory UI uses Unicode glyphs (▶ ← ✓ •). Windows consoles default to GBK/cp936
# and would crash on those; force UTF-8 once here so the CLI works without PYTHONUTF8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

app = typer.Typer(add_completion=False, help="SciResearch-Agent CLI")
console = Console()


def _make_printer() -> Any:
    def printer(ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == "start":
            console.print(f"[bold cyan]▶ goal:[/] {ev['goal']}  [dim]({ev['trajectory_id']})[/]")
        elif t == "model_step":
            calls = ", ".join(ev["tool_calls"]) or "(no tool calls)"
            b = ev["budget"]
            console.print(
                f"[bold]· step {ev['step']}[/] → [yellow]{calls}[/] "
                f"[dim](tok={b['tokens']} steps={b['steps']})[/]"
            )
            if ev["text"].strip():
                console.print(f"  [dim]{ev['text'].strip()[:300]}[/]")
        elif t == "tool_call":
            console.print(f"  [green]→[/] {ev['tool']}  [dim]{ev['args']}[/]")
        elif t == "observation":
            mark = "[green]✓[/]" if ev["ok"] else "[red]✗[/]"
            console.print(f"  [blue]←[/] {mark} {ev['summary']} [dim]({ev['latency_ms']}ms)[/]")
        elif t == "loop_guard":
            console.print(f"  [red]⟳ loop guard tripped on {ev['tool']} — nudging[/]")
        elif t == "force_finish":
            console.print(f"  [red]‖ force finish: {ev['reason']}[/]")
        elif t == "plan":
            console.print(f"[bold magenta]⌗ decomposed into {len(ev['subquestions'])} sub-questions:[/]")
            for i, sq in enumerate(ev["subquestions"], 1):
                console.print(f"   {i}. [dim]{sq}[/]")
        elif t == "subagent_start":
            console.print(f"  [magenta]⇉ sub-agent {ev['index'] + 1} started[/] [dim]{ev['question'][:70]}[/]")
        elif t == "subagent_done":
            console.print(
                f"  [magenta]⇇ sub-agent {ev['index'] + 1} done[/] "
                f"[dim](conf={ev['confidence']:.2f} steps={ev['steps']})[/]"
            )
        elif t == "synthesize":
            console.print(f"[bold magenta]⊕ synthesizing {ev['n_subagents']} sub-reports[/]")
        elif t == "done":
            console.print(
                f"[bold cyan]■ done[/] confidence={ev['confidence']:.2f} "
                f"steps={ev['steps']} [dim]({ev['trajectory_id']})[/]"
            )

    return printer


def _load_store(cfg: Any) -> VectorStore:
    index_dir = cfg.abs_path(cfg.retrieval.index_dir)
    if not VectorStore.exists(index_dir):
        console.print(
            f"[red]No index found at {index_dir}.[/] Run [bold]uv run sciresearch ingest[/] first."
        )
        raise typer.Exit(code=1)
    return VectorStore.load(index_dir)


@app.command()
def ingest(
    config: str | None = typer.Option(None, help="Path to config.yaml"),
    corpus: str | None = typer.Option(None, help="Override corpus dir"),
) -> None:
    """Parse the corpus, chunk, embed, and build the FAISS index."""
    cfg = get_config(config)
    files = None
    if corpus:
        from sciresearch.infra.indexer import discover_corpus

        files = discover_corpus(Path(corpus))
    console.print("[cyan]Ingesting corpus…[/]")
    store, n = asyncio.run(ingest_to_disk(cfg, files))
    console.print(
        f"[green]Indexed {n} chunks across {len(store.doc_ids())} documents:[/] "
        f"{', '.join(store.doc_ids())}"
    )


@app.command(name="index-info")
def index_info(config: str | None = typer.Option(None)) -> None:
    """Show what's in the current index."""
    cfg = get_config(config)
    store = _load_store(cfg)
    console.print(f"[bold]{len(store.chunks)} chunks[/] across {len(store.doc_ids())} docs:")
    for did in store.doc_ids():
        n = sum(1 for c in store.chunks if c.doc_id == did)
        console.print(f"  • {did}  [dim]({n} chunks)[/]")


@app.command()
def ask(
    question: str,
    config: str | None = typer.Option(None, help="Path to config.yaml"),
    max_steps: int | None = typer.Option(None, help="Override agent max_steps"),
    show_trajectory: bool = typer.Option(True, help="Stream the agent's steps live"),
    multi: bool = typer.Option(False, "--multi", help="Use the multi-agent orchestrator"),
    langgraph: bool = typer.Option(
        False, "--langgraph", help="Use the LangGraph orchestration variant (needs the extra)"
    ),
) -> None:
    """Run the agent on a single research question and print the cited report."""
    cfg = get_config(config)
    if max_steps is not None:
        cfg.agent.max_steps = max_steps
    store = _load_store(cfg)

    from sciresearch.observability.tracer import Tracer

    tracer = Tracer(cfg.abs_path(cfg.observability.trace_dir))
    printer = _make_printer() if show_trajectory else None

    def emit(ev: dict[str, Any]) -> None:
        if printer is not None:
            printer(ev)
        tracer.emit(ev)

    if multi:
        from sciresearch.core.multi import build_multi_agent

        runner: Any = build_multi_agent(cfg, store)
    elif langgraph:
        try:
            from sciresearch.graph.agent import build_langgraph_agent
        except ImportError:
            console.print("[red]LangGraph not installed.[/] Run: [bold]uv sync --extra langgraph[/]")
            raise typer.Exit(code=1) from None
        runner = build_langgraph_agent(cfg, store)
    else:
        runner = build_agent(cfg, build_registry(cfg), store)

    report = asyncio.run(runner.run(question, emit=emit))
    tokens = runner.total_tokens if multi else runner.llm.total_usage.total_tokens
    cost = runner.total_cost_usd if multi else runner.llm.total_cost_usd
    trace_path = tracer.finalize(report, tokens, cost)
    tracer.close()

    console.print()
    console.print(Panel(report.render_markdown(), title="Report", border_style="cyan"))
    console.print(f"[dim]tokens={tokens} est_usd={cost:.4f} · trace={trace_path}[/]")


async def _chat_repl(session: Any, printer: Any) -> None:
    """Read-eval-print loop kept inside ONE event loop so the async LLM client is reused."""
    console.print(
        "[bold cyan]交互式研究会话[/] — 连续提问，agent 记得本轮会话的上下文。\n"
        "[dim]命令：/exit 退出 · /reset 清空记忆 · /history 看历史[/]"
    )
    while True:
        try:
            question = (await asyncio.to_thread(console.input, "\n[bold green]you ›[/] ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        low = question.lower()
        if low in ("/exit", "/quit", "exit", "quit"):
            break
        if low == "/reset":
            session.reset()
            console.print("[dim]（记忆已清空）[/]")
            continue
        if low == "/history":
            if not session.history:
                console.print("[dim]（还没有历史）[/]")
            for i, t in enumerate(session.history, 1):
                console.print(f"  {i}. {t.question}  [dim](conf={t.confidence:.2f})[/]")
            continue

        report = await session.ask(question, emit=printer)
        console.print()
        console.print(
            Panel(report.render_markdown(), title=f"Answer · turn {len(session.history)}", border_style="cyan")
        )
        console.print(
            f"[dim]session tokens={session.total_tokens} est_usd={session.total_cost_usd:.4f}[/]"
        )
    console.print("[dim]bye.[/]")


@app.command()
def chat(
    config: str | None = typer.Option(None, help="Path to config.yaml"),
    show_trajectory: bool = typer.Option(True, help="Stream each turn's steps live"),
    multi: bool = typer.Option(False, "--multi", help="Use the multi-agent orchestrator"),
    langgraph: bool = typer.Option(
        False, "--langgraph", help="Use the LangGraph engine (persists via SqliteSaver checkpoint)"
    ),
    session: str | None = typer.Option(
        None, "--session", help="Named session id: persists memory across restarts"
    ),
) -> None:
    """Interactive multi-turn research session with in-session memory (optionally persistent)."""
    import uuid

    cfg = get_config(config)
    vstore = _load_store(cfg)

    chat_session: Any
    if langgraph:
        # LangGraph engine: memory persists via the SqliteSaver checkpoint, keyed by thread_id.
        from sciresearch.graph.agent import build_langgraph_session

        thread_id = session or uuid.uuid4().hex[:12]
        chat_session = build_langgraph_session(cfg, vstore, thread_id)
        if session is not None:
            console.print(f"[dim]（LangGraph 会话 thread_id='{session}'，记忆存于 SqliteSaver）[/]")
    else:
        # Hand-written engine: memory persists via the SessionStore (clean Q&A in SQLite).
        sess_store = None
        if session is not None:
            from sciresearch.core.store import SessionStore

            sess_store = SessionStore(cfg.abs_path(".cache/sessions.sqlite"))
        if multi:
            from sciresearch.core.multi import build_multi_agent
            from sciresearch.core.session import MultiSession

            chat_session = MultiSession(
                build_multi_agent(cfg, vstore), store=sess_store, session_id=session
            )
        else:
            from sciresearch.core.session import Session

            agent = build_agent(cfg, build_registry(cfg), vstore)
            chat_session = Session(agent, store=sess_store, session_id=session)
        if session is not None and chat_session.history:
            console.print(f"[dim]（已载入会话 '{session}' 的 {len(chat_session.history)} 轮历史）[/]")

    printer = _make_printer() if show_trajectory else None
    asyncio.run(_chat_repl(chat_session, printer))


if __name__ == "__main__":
    app()
