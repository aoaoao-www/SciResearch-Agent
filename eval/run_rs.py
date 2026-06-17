"""Self-built remote-sensing benchmark: agent vs fixed-RAG baseline.

Scored on what THIS project actually optimizes for — not just answer accuracy, but the
differentiators a generic QA benchmark would miss:

  * task success        — LLM-as-judge against a rubric (abstention graded separately)
  * traceability        — doc-level citation precision/recall vs expected_doc_ids
  * faithfulness        — fraction of claims the independent judge confirms (agent only)
  * calibration         — does confidence track correctness?
  * cost/latency        — tokens + wall-time, avg / p50 / p95

Closed corpus, web forced OFF so both systems are compared on the same evidence.
Run:  uv run python -m eval.run_rs                      # agent + baseline, full benchmark
      uv run python -m eval.run_rs --systems agent      # agent only
      uv run python -m eval.run_rs --ids m_castdet,calc_lae
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from baseline.fixed_rag import build_fixed_rag
from rich.console import Console
from sciresearch.config import Config, get_config
from sciresearch.core.orchestrator import build_agent
from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.report import Report
from sciresearch.tools.registry import build_registry

from eval.judge import judge_answer
from eval.metrics import calibration_curve, citation_precision_recall, mean

console = Console()
BENCH = Path(__file__).parent / "benchmark_rs.jsonl"


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _eval_cfg(base: Config, max_steps: int) -> Config:
    c = base.model_copy(deep=True)
    c.tools.web_search = False  # closed-corpus, fair across both systems
    c.agent.max_steps = max_steps
    return c


async def _run_system(cfg: Config, store: VectorStore, system: str, question: str) -> tuple[Report, int, int]:
    """Return (report, tokens, latency_ms) for one system on one question."""
    t0 = time.perf_counter()
    if system == "agent":
        agent = build_agent(cfg, build_registry(cfg), store)
        report = await agent.run(question)
        tokens = agent.total_tokens
    else:  # baseline
        rag = build_fixed_rag(cfg, store)
        report = await rag.answer(question)
        tokens = rag.llm.total_usage.total_tokens
    return report, tokens, round((time.perf_counter() - t0) * 1000)


async def main() -> None:
    ap = argparse.ArgumentParser(description="Run the SciResearch-Agent RS benchmark.")
    ap.add_argument("--systems", default="agent,baseline")
    ap.add_argument("--ids", default=None, help="comma-separated question ids")
    ap.add_argument("--category", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=12)
    args = ap.parse_args()

    base = get_config()
    cfg = _eval_cfg(base, args.max_steps)
    judge = LLMProvider(base.model)
    store = VectorStore.load(base.abs_path(base.retrieval.index_dir))

    questions = [json.loads(ln) for ln in BENCH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.ids:
        want = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in want]
    if args.category:
        questions = [q for q in questions if q.get("category") == args.category]
    if args.limit:
        questions = questions[: args.limit]
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]

    rows: list[dict[str, Any]] = []
    for system in systems:
        for q in questions:
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    report, tokens, latency = await _run_system(cfg, store, system, q["question"])
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    console.print(f"  [yellow]retry {attempt+1}/3 {q['id']} ({e})[/]")
                    await asyncio.sleep(5)
            if last_err is not None:
                console.print(f"  [red]SKIP {q['id']} after 3 attempts: {last_err}[/]")
                continue
            grade = await judge_answer(
                judge, q["question"], q["rubric"], report.summary, q.get("answerable", True)
            )
            cited = {c.doc_id for c in report.citations}
            cit_p, cit_r = citation_precision_recall(cited, set(q.get("expected_doc_ids", [])))
            rows.append({
                "system": system, "id": q["id"], "category": q.get("category", ""),
                "answerable": q.get("answerable", True), "needs_visual": q.get("needs_visual", False),
                "passed": grade.passed, "score": round(grade.score, 3),
                "cit_p": cit_p, "cit_r": cit_r,
                "faithfulness": report.confidence_signals.get("verify_pass_rate"),
                "confidence": report.confidence, "tokens": tokens, "latency_ms": latency,
                "answer": report.summary[:1000],  # first 1000 chars for debugging
            })
            console.print(
                f"  {system:8s} {q['id']:18s} {q.get('category',''):11s} "
                f"{'PASS' if grade.passed else 'FAIL'} score={grade.score:.2f} "
                f"citR={cit_r if cit_r is None else round(cit_r,2)} tok={tokens} {latency}ms"
            )

    # ---- aggregate -----------------------------------------------------------
    cats = sorted({q.get("category", "") for q in questions})
    console.print("\n[bold]system    success  " + "  ".join(f"{c[:9]:>9}" for c in cats)
                  + "   citP  citR  faith   p50tok  p95tok  p50ms  p95ms[/]")
    summary: dict[str, Any] = {}
    for system in systems:
        sub = [r for r in rows if r["system"] == system]
        sr = mean([1.0 if r["passed"] else 0.0 for r in sub])
        per_cat = {c: mean([1.0 if r["passed"] else 0.0 for r in sub if r["category"] == c]) for c in cats}
        citp = mean([r["cit_p"] for r in sub])
        citr = mean([r["cit_r"] for r in sub])
        faith = mean([r["faithfulness"] for r in sub])
        toks = [float(r["tokens"]) for r in sub]
        lats = [float(r["latency_ms"]) for r in sub]
        calib = calibration_curve([(r["confidence"], 1.0 if r["passed"] else 0.0) for r in sub])
        summary[system] = {
            "success": round(sr, 3), "per_category": {c: round(v, 3) for c, v in per_cat.items()},
            "citation_precision": round(citp, 3), "citation_recall": round(citr, 3),
            "faithfulness": round(faith, 3),
            "p50_tokens": int(_pct(toks, 0.5)), "p95_tokens": int(_pct(toks, 0.95)),
            "p50_latency_ms": int(_pct(lats, 0.5)), "p95_latency_ms": int(_pct(lats, 0.95)),
            "calibration": calib,
        }
        console.print(
            f"  {system:8s} {sr:6.2f}   " + "  ".join(f"{per_cat[c]:9.2f}" for c in cats)
            + f"   {citp:.2f}  {citr:.2f}  {faith:.2f}   "
            f"{int(_pct(toks,0.5)):6d}  {int(_pct(toks,0.95)):6d}  {int(_pct(lats,0.5)):5d}  {int(_pct(lats,0.95)):5d}"
        )

    out = Path(__file__).parent / "results" / f"rs_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\n[green]saved[/] {out}")


if __name__ == "__main__":
    asyncio.run(main())
