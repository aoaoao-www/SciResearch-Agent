"""Run the benchmark against the agent and the fixed-RAG baseline, and report the comparison.

Metrics (§10): task success (LLM-judge vs rubric), citation precision/recall (doc-level),
faithfulness (verified-supported claim fraction), and trajectory cost (steps/tokens/USD/latency),
plus a confidence-calibration curve. Web search is forced OFF so both systems are evaluated on
the same closed corpus (otherwise the "insufficient-evidence" category is not testable).

Usage:
    uv run python eval/run_eval.py                  # full benchmark, agent + baseline
    uv run python eval/run_eval.py --limit 6        # first 6 questions
    uv run python eval/run_eval.py --category calculation
    uv run python eval/run_eval.py --ids cd1,calc1,ins1 --systems agent
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from sciresearch.config import Config, get_config
from sciresearch.core.orchestrator import Agent, build_agent
from sciresearch.core.verify import Verifier
from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Report
from sciresearch.tools.registry import build_registry

from eval.judge import Grade, judge_answer
from eval.metrics import calibration_curve, citation_precision_recall, mean

# Rich tables use box-drawing/Unicode glyphs; force UTF-8 so Windows GBK consoles don't crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

console = Console()
BENCHMARK = Path(__file__).parent / "benchmark.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


def load_benchmark() -> list[dict[str, Any]]:
    items = []
    for line in BENCHMARK.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


async def _run_agent(agent: Agent, question: str) -> tuple[Report, dict[str, Any]]:
    steps = {"n": 0}

    def emit(ev: dict[str, Any]) -> None:
        if ev.get("type") == "model_step":
            steps["n"] = ev["step"]

    tok0, usd0 = agent.llm.total_usage.total_tokens, agent.llm.total_cost_usd
    t0 = time.perf_counter()
    report = await agent.run(question, emit=emit)
    return report, {
        "steps": steps["n"],
        "tokens": agent.llm.total_usage.total_tokens - tok0,
        "usd": round(agent.llm.total_cost_usd - usd0, 6),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


async def _run_baseline(cfg: Config, store: VectorStore, question: str) -> tuple[Report, dict[str, Any]]:
    from baseline.fixed_rag import build_fixed_rag

    rag = build_fixed_rag(cfg, store)
    t0 = time.perf_counter()
    report = await rag.answer(question)
    return report, {
        "steps": 1,
        "tokens": rag.llm.total_usage.total_tokens,
        "usd": round(rag.llm.total_cost_usd, 6),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


async def _run_multi(cfg: Config, store: VectorStore, question: str) -> tuple[Report, dict[str, Any]]:
    from sciresearch.core.multi import build_multi_agent

    multi = build_multi_agent(cfg, store)
    t0 = time.perf_counter()
    report = await multi.run(question)
    return report, {
        "steps": multi.last_steps,
        "tokens": multi.total_tokens,
        "usd": round(multi.total_cost_usd, 6),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


async def eval_item(
    item: dict[str, Any],
    cfg: Config,
    store: VectorStore,
    judge_llm: LLMProvider,
    verifier: Verifier,
    systems: list[str],
) -> dict[str, Any]:
    row: dict[str, Any] = {"id": item["id"], "category": item["category"], "systems": {}}
    for sysname in systems:
        if sysname == "agent":
            agent = build_agent(cfg, build_registry(cfg), store)
            report, rm = await _run_agent(agent, item["question"])
        elif sysname == "multi":
            report, rm = await _run_multi(cfg, store, item["question"])
        else:
            report, rm = await _run_baseline(cfg, store, item["question"])
            report = await verifier.verify_report(report, store, judge_llm)

        grade: Grade = await judge_answer(
            judge_llm, item["question"], item["rubric"], report.summary, item["answerable"]
        )
        cited_docs = {c.doc_id for c in report.citations}
        prec, rec = citation_precision_recall(cited_docs, set(item["expected_doc_ids"]))
        faith = (
            sum(1 for c in report.claims if c.supported) / len(report.claims)
            if report.claims
            else 0.0
        )
        row["systems"][sysname] = {
            "passed": grade.passed,
            "score": grade.score,
            "reason": grade.reason,
            "confidence": report.confidence,
            "citation_precision": prec,
            "citation_recall": rec,
            "faithfulness": round(faith, 4),
            "cost": rm,
        }
        console.print(
            f"  [{item['id']}] {sysname:8s} "
            f"{'PASS' if grade.passed else 'FAIL'} score={grade.score:.2f} "
            f"conf={report.confidence:.2f} steps={rm['steps']} tok={rm['tokens']}"
        )
    return row


def aggregate(rows: list[dict[str, Any]], systems: list[str]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    categories = sorted({r["category"] for r in rows})
    for sysname in systems:
        per_cat: dict[str, Any] = {}
        for cat in ["ALL", *categories]:
            subset = [r for r in rows if cat == "ALL" or r["category"] == cat]
            cells = [r["systems"][sysname] for r in subset if sysname in r["systems"]]
            if not cells:
                continue
            per_cat[cat] = {
                "n": len(cells),
                "success_rate": round(mean([1.0 if c["passed"] else 0.0 for c in cells]), 4),
                "avg_score": round(mean([c["score"] for c in cells]), 4),
                "citation_precision": round(mean([c["citation_precision"] for c in cells]), 4),
                "citation_recall": round(mean([c["citation_recall"] for c in cells]), 4),
                "faithfulness": round(mean([c["faithfulness"] for c in cells]), 4),
                "avg_steps": round(mean([c["cost"]["steps"] for c in cells]), 2),
                "avg_tokens": round(mean([c["cost"]["tokens"] for c in cells]), 0),
                "avg_usd": round(mean([c["cost"]["usd"] for c in cells]), 6),
                "avg_latency_ms": round(mean([c["cost"]["latency_ms"] for c in cells]), 0),
            }
        # calibration over answerable items (those with expected evidence)
        pairs = [
            (r["systems"][sysname]["confidence"], 1.0 if r["systems"][sysname]["passed"] else 0.0)
            for r in rows
            if r["category"] != "insufficient" and sysname in r["systems"]
        ]
        agg[sysname] = {"by_category": per_cat, "calibration": calibration_curve(pairs)}
    return agg


def render_table(agg: dict[str, Any], systems: list[str]) -> str:
    table = Table(title="Agent vs Fixed-RAG — by category", show_lines=True)
    table.add_column("category")
    table.add_column("system")
    table.add_column("n", justify="right")
    table.add_column("success", justify="right")
    table.add_column("cite P/R", justify="right")
    table.add_column("faithful", justify="right")
    table.add_column("steps", justify="right")
    table.add_column("tokens", justify="right")
    table.add_column("lat ms", justify="right")

    cats = [
        "ALL",
        *sorted({c for s in systems for c in agg[s]["by_category"] if c != "ALL"}),
    ]
    md_lines = ["| category | system | n | success | cite P/R | faithful | steps | tokens | lat ms |",
                "|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    for cat in cats:
        for sysname in systems:
            cell = agg[sysname]["by_category"].get(cat)
            if not cell:
                continue
            pr = f"{cell['citation_precision']:.2f}/{cell['citation_recall']:.2f}"
            table.add_row(
                cat, sysname, str(cell["n"]), f"{cell['success_rate']:.2f}", pr,
                f"{cell['faithfulness']:.2f}", f"{cell['avg_steps']}",
                f"{int(cell['avg_tokens'])}", f"{int(cell['avg_latency_ms'])}",
            )
            md_lines.append(
                f"| {cat} | {sysname} | {cell['n']} | {cell['success_rate']:.2f} | {pr} | "
                f"{cell['faithfulness']:.2f} | {cell['avg_steps']} | {int(cell['avg_tokens'])} | "
                f"{int(cell['avg_latency_ms'])} |"
            )
    console.print(table)
    return "\n".join(md_lines)


async def main_async(args: argparse.Namespace) -> None:
    cfg = get_config(args.config)
    cfg.tools.web_search = False  # closed-corpus evaluation for both systems
    index_dir = cfg.abs_path(cfg.retrieval.index_dir)
    if not VectorStore.exists(index_dir):
        console.print("[red]No index. Run `uv run sciresearch ingest` first.[/]")
        return
    store = VectorStore.load(index_dir)
    judge_llm = LLMProvider(cfg.model)
    verifier = Verifier()
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]

    items = load_benchmark()
    if args.category:
        items = [i for i in items if i["category"] == args.category]
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",")}
        items = [i for i in items if i["id"] in wanted]
    if args.limit:
        items = items[: args.limit]

    console.print(f"[cyan]Evaluating {len(items)} questions · systems={systems}[/]")
    rows: list[dict[str, Any]] = []
    for item in items:
        console.print(f"[bold]{item['id']}[/] ({item['category']}): {item['question'][:70]}…")
        rows.append(await eval_item(item, cfg, store, judge_llm, verifier, systems))

    agg = aggregate(rows, systems)
    console.print()
    md_table = render_table(agg, systems)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_json = RESULTS_DIR / f"eval_{stamp}.json"
    out_json.write_text(
        json.dumps({"rows": rows, "aggregate": agg, "systems": systems}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    out_md = RESULTS_DIR / f"eval_{stamp}.md"
    out_md.write_text(f"# Eval results ({stamp})\n\n{md_table}\n", encoding="utf-8")
    console.print(f"[green]Saved[/] {out_json}  and  {out_md}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run the SciResearch-Agent benchmark.")
    p.add_argument("--config", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--category",
        default=None,
        choices=["single_hop", "cross_doc", "calculation", "insufficient", "multi_part"],
    )
    p.add_argument("--ids", default=None, help="comma-separated question ids")
    p.add_argument("--systems", default="agent,baseline", help="comma-separated: agent,baseline")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
