"""Agent-level ablation (Plan B): does each improvement raise end-to-end task success?

Runs the full agent on the remote-sensing benchmark under 4 configs, each removing ONE thing
from the best setup, and grades answers with the LLM judge:

  full        MinerU index + rerank + read_figure
  -read_figure  (vision off)        -> isolates the figure tool
  -mineru     (PyMuPDF index)       -> isolates layout parsing (tables/figures/reading order)
  -rerank     (rerank off)          -> isolates the cross-encoder reranker

Reports success overall and split by visual (table/figure) vs text questions. Web is forced off
(closed corpus). Run: uv run python -m eval.ablation_agent
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from sciresearch.config import Config, get_config
from sciresearch.core.orchestrator import build_agent
from sciresearch.infra.indexer import build_index
from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.tools.registry import build_registry

from eval.judge import judge_answer

console = Console()
BENCH = Path(__file__).parent / "benchmark_rs.jsonl"
MAX_STEPS = 8


def _variant(base: Config, *, rerank: bool, vision: bool) -> Config:
    c = base.model_copy(deep=True)
    c.tools.web_search = False  # closed-corpus, fair across configs
    c.agent.max_steps = MAX_STEPS
    c.retrieval.rerank = rerank
    if not vision:
        c.vision = None
    return c


async def _run(cfg: Config, store: VectorStore, question: str) -> tuple[str, dict[str, Any]]:
    agent = build_agent(cfg, build_registry(cfg), store)
    steps = {"n": 0}

    def emit(ev: dict[str, Any]) -> None:
        if ev.get("type") == "model_step":
            steps["n"] = ev["step"]

    t0 = time.perf_counter()
    report = await agent.run(question, emit=emit)
    return report.summary, {
        "steps": steps["n"],
        "tokens": agent.llm.total_usage.total_tokens,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }


async def main() -> None:
    base = get_config()
    judge_llm = LLMProvider(base.model)
    questions = [json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines() if line.strip()]

    mineru = VectorStore.load(base.abs_path(base.retrieval.index_dir))
    pym_dir = base.abs_path(".index_pymupdf")
    if VectorStore.exists(pym_dir):
        pym = VectorStore.load(pym_dir)
    else:
        console.print("Building PyMuPDF index…")
        cfg_pym = base.model_copy(deep=True)
        cfg_pym.retrieval.parser = "pymupdf"
        pym = await build_index(cfg_pym)
        pym.save(pym_dir)

    configs = [
        ("full", _variant(base, rerank=True, vision=True), mineru),
        ("-read_figure", _variant(base, rerank=True, vision=False), mineru),
        ("-mineru", _variant(base, rerank=True, vision=True), pym),
        ("-rerank", _variant(base, rerank=False, vision=True), mineru),
    ]

    rows: list[dict[str, Any]] = []
    for name, cfg, store in configs:
        for q in questions:
            answer, cost = await _run(cfg, store, q["question"])
            grade = await judge_answer(
                judge_llm, q["question"], q["rubric"], answer, q.get("answerable", True)
            )
            rows.append({
                "config": name, "id": q["id"], "visual": q["needs_visual"],
                "passed": grade.passed, "score": grade.score, **cost,
            })
            console.print(
                f"  {name:13s} {q['id']:11s} {'PASS' if grade.passed else 'FAIL'} "
                f"score={grade.score:.2f} steps={cost['steps']} tok={cost['tokens']}"
            )

    # aggregate
    console.print("\n[bold]Config            success(all)   visual   text    avg_steps  avg_tok[/]")
    for name, _c, _s in configs:
        sub = [r for r in rows if r["config"] == name]
        vis = [r for r in sub if r["visual"]]
        txt = [r for r in sub if not r["visual"]]
        sr = sum(r["passed"] for r in sub) / len(sub)
        sv = (sum(r["passed"] for r in vis) / len(vis)) if vis else 0
        st = (sum(r["passed"] for r in txt) / len(txt)) if txt else 0
        ak = sum(r["steps"] for r in sub) / len(sub)
        at = sum(r["tokens"] for r in sub) / len(sub)
        console.print(f"  {name:15s} {sr:5.2f}        {sv:5.2f}    {st:5.2f}   {ak:6.1f}   {int(at)}")

    out = Path(__file__).parent / "results" / f"ablation_agent_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\n[green]saved[/] {out}")


if __name__ == "__main__":
    asyncio.run(main())
