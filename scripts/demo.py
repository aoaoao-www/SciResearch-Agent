"""Showcase demo: run the agent on a multi-hop + calculation question with live trajectory.

    uv run python scripts/demo.py
    uv run python scripts/demo.py "your own question"
"""

from __future__ import annotations

import asyncio
import sys

from rich.console import Console
from rich.panel import Panel
from sciresearch.config import get_config
from sciresearch.core.orchestrator import build_agent
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.tools.registry import build_registry

# Force UTF-8 stdout so the Unicode trajectory glyphs don't crash Windows GBK consoles.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

console = Console()

DEFAULT_Q = (
    "Compare the computational complexity in sequence length of the Transformer's "
    "self-attention versus Mamba's selective state space model, and use the python tool to "
    "compute how many times more operations self-attention needs at sequence length n=4096 "
    "(ignore the d factor)."
)


def _printer(ev: dict) -> None:
    t = ev.get("type")
    if t == "model_step":
        calls = ", ".join(ev["tool_calls"]) or "(thinking)"
        console.print(f"[bold]· step {ev['step']}[/] → [yellow]{calls}[/]")
    elif t == "observation":
        mark = "[green]✓[/]" if ev["ok"] else "[red]✗[/]"
        console.print(f"  [blue]←[/] {mark} {ev['summary']}")
    elif t == "done":
        console.print(f"[cyan]■ done[/] confidence={ev['confidence']:.2f} steps={ev['steps']}")


async def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_Q
    cfg = get_config()
    index_dir = cfg.abs_path(cfg.retrieval.index_dir)
    if not VectorStore.exists(index_dir):
        console.print("[red]No index. Run `uv run sciresearch ingest` first.[/]")
        return
    store = VectorStore.load(index_dir)
    agent = build_agent(cfg, build_registry(cfg), store)
    console.print(Panel(question, title="Question", border_style="cyan"))
    report = await agent.run(question, emit=_printer)
    console.print(Panel(report.render_markdown(), title="Report", border_style="green"))


if __name__ == "__main__":
    asyncio.run(main())
