"""HotpotQA (distractor setting) evaluation: agent vs fixed-RAG baseline.

Each question ships with 10 pre-retrieved Wikipedia paragraphs (2 gold + 8 distractors).
We build a per-question in-memory VectorStore from those paragraphs so the evaluation
tests retrieval selectivity and multi-hop reasoning without touching the CV/OD index.

Metrics (standard SQuAD-style):
  EM  — exact match after normalization (lowercase, strip articles/punctuation)
  F1  — token-level harmonic mean of precision and recall

Published baselines for context:
  BERT (Devlin et al., 2019): F1=73.5  EM=59.0
  RoBERTa (distractor):       F1=83.3  EM=70.7
  GPT-3.5 zero-shot (est):    F1~72    EM~55

Run:
  uv run python -m eval.run_hotpot                       # agent + baseline, 200 questions
  uv run python -m eval.run_hotpot --systems agent       # agent only
  uv run python -m eval.run_hotpot --limit 50            # quick smoke-test
  uv run python -m eval.run_hotpot --qtype bridge        # bridge sub-type only
  uv run python -m eval.run_hotpot --resume <results.json>  # resume an interrupted run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

# Windows console is often GBK; HotpotQA contains non-BMP characters
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

from sciresearch.config import Config, get_config
from sciresearch.core.orchestrator import Agent
from sciresearch.infra.embeddings import Embedder
from sciresearch.infra.llm import LLMProvider
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.retrieval import StoredChunk
from sciresearch.tools.registry import build_registry

console = Console()

# ---------------------------------------------------------------------------
# Scoring — standard SQuAD / HotpotQA normalization
# ---------------------------------------------------------------------------

def _normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def _tokens(s: str) -> list[str]:
    return _normalize(s).split()


def token_f1(pred: str, gold: str) -> float:
    pt, gt = _tokens(pred), _tokens(gold)
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    return 2 * n / (len(pt) + len(gt))


def exact_match(pred: str, gold: str) -> float:
    return float(_normalize(pred) == _normalize(gold))


# ---------------------------------------------------------------------------
# Per-question in-memory VectorStore
# ---------------------------------------------------------------------------

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(title: str) -> str:
    return _SLUG_RE.sub("_", title.lower()).strip("_")[:40]


async def _build_store(
    paragraphs: list[tuple[str, str]], embedder: Embedder, dim: int
) -> VectorStore:
    texts = [text for _, text in paragraphs]
    vectors = await embedder.embed(texts)
    store = VectorStore(dim=dim)
    chunks: list[StoredChunk] = []
    for i, (title, text) in enumerate(paragraphs):
        doc_id = _slug(title) or f"doc_{i}"
        chunk_id = f"{doc_id}::p0::c0"
        chunks.append(StoredChunk(chunk_id=chunk_id, doc_id=doc_id, title=title, page=0, text=text))
        store.set_document(doc_id, title, {0: text})
    store.add(chunks, vectors)
    store.build_keyword_index()
    return store


# ---------------------------------------------------------------------------
# Answer extraction from verbose agent summary
# ---------------------------------------------------------------------------

def _extract_answer(summary: str) -> str:
    """Pull a short final answer out of a verbose agent report."""
    s = summary.strip()

    # yes / no at the very start (comparison questions)
    m = re.match(r"^(yes|no)\b", s, re.I)
    if m:
        return m.group(1).lower()

    # Explicit "Answer:" / "the answer is" patterns
    for pat in [
        r"(?:the\s+)?(?:final\s+)?answer\s+is\s+[\"']?(.+?)[\"']?[.\n]",
        r"(?:final\s+)?answer\s*[:：]\s*[\"']?(.+?)[\"']?[.\n]",
        r"\*\*(?:Answer|Final answer)\*\*\s*[:：]?\s*[\"']?(.+?)[\"']?[.\n]",
    ]:
        m2 = re.search(pat, s, re.I)
        if m2:
            return m2.group(1).strip()

    # First bold entity e.g. "The series is **Animorphs**, a sci-fi..."
    m3 = re.search(r"\*\*([^*\n]{1,80})\*\*", s)
    if m3:
        return m3.group(1).strip()

    # First sentence fallback
    first = re.split(r"[.!?\n]", s)[0]
    return first.strip()


# ---------------------------------------------------------------------------
# Run one question for one system
# ---------------------------------------------------------------------------

async def _run_one(
    cfg: Config,
    system: str,
    question: str,
    store: VectorStore,
    llm: LLMProvider,
    embedder: Embedder,
    reranker: Any | None,
) -> tuple[str, int, int]:
    """Return (summary, tokens, latency_ms)."""
    t0 = time.perf_counter()
    if system == "agent":
        agent = Agent(
            cfg=cfg,
            llm=llm,
            store=store,
            embedder=embedder,
            registry=build_registry(cfg),
            reranker=reranker,
        )
        report = await agent.run(question)
        tokens = agent.total_tokens
    else:
        from baseline.fixed_rag import FixedRAG

        rag = FixedRAG(cfg, store, llm, embedder)
        report = await rag.answer(question)
        tokens = rag.llm.total_usage.total_tokens
    latency = round((time.perf_counter() - t0) * 1000)
    return report.summary, tokens, latency


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    ap = argparse.ArgumentParser(description="HotpotQA distractor evaluation.")
    ap.add_argument("--systems", default="agent,baseline")
    ap.add_argument("--limit", type=int, default=200, help="total questions (split evenly by type)")
    ap.add_argument("--qtype", default=None, help="bridge | comparison (default: both)")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--resume", default=None, help="path to a previous results JSON to resume from")
    args = ap.parse_args()

    cfg = get_config()
    cfg.tools.web_search = False
    cfg.agent.max_steps = args.max_steps

    console.print("[bold]Loading HotpotQA distractor (validation)…[/]")
    try:
        from datasets import load_dataset
    except ImportError:
        console.print("[red]datasets not installed — run: uv add datasets[/]")
        return

    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    all_qs = list(ds)

    bridge = [q for q in all_qs if q["type"] == "bridge"]
    comparison = [q for q in all_qs if q["type"] == "comparison"]

    if args.qtype == "bridge":
        sample = bridge[: args.limit]
    elif args.qtype == "comparison":
        sample = comparison[: args.limit]
    else:
        half = args.limit // 2
        sample = bridge[:half] + comparison[:half]

    console.print(
        f"  {len(sample)} questions  "
        f"(bridge={sum(1 for q in sample if q['type']=='bridge')}  "
        f"comparison={sum(1 for q in sample if q['type']=='comparison')})"
    )

    embedder = Embedder(cfg.embedding, cfg.abs_path(cfg.embedding.cache_dir))
    dim = cfg.embedding.dim
    llm = LLMProvider(cfg.model)

    reranker = None
    if cfg.retrieval.rerank:
        from sciresearch.infra.reranker import Reranker
        reranker = Reranker(
            cfg.embedding.base_url, cfg.embedding.api_key, cfg.retrieval.rerank_model
        )

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]

    # Load prior results when resuming
    rows: list[dict[str, Any]] = []
    if args.resume:
        prior = json.loads(Path(args.resume).read_text(encoding="utf-8"))
        rows = prior.get("rows", [])
        console.print(f"  resuming from {args.resume!r} — {len(rows)} rows already done")

    done_keys: set[tuple[str, str]] = {(r["system"], r["id"]) for r in rows}

    # Incremental output — survives crashes mid-run
    out = Path(args.resume) if args.resume else Path(__file__).parent / "results" / f"hotpot_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    def _save() -> None:
        out.write_text(
            json.dumps({"rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    for system in systems:
        console.print(f"\n[bold cyan]── {system} ──[/]")
        for i, q in enumerate(sample):
            if (system, q["id"]) in done_keys:
                continue  # already completed in a prior run
            # Assemble the 10 context paragraphs
            paragraphs = [
                (title, " ".join(sents))
                for title, sents in zip(
                    q["context"]["title"], q["context"]["sentences"]
                )
            ]
            store = await _build_store(paragraphs, embedder, dim)

            last_err: Exception | None = None
            summary = pred = ""
            tokens = latency = 0
            for attempt in range(3):
                try:
                    summary, tokens, latency = await _run_one(
                        cfg, system, q["question"], store, llm, embedder, reranker
                    )
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    console.print(f"  [yellow]retry {attempt+1}/3 ({e})[/]")
                    await asyncio.sleep(5)

            if last_err is not None:
                console.print(f"  [red]SKIP {q['id'][:16]} after 3 attempts: {last_err}[/]")
                continue

            pred = _extract_answer(summary)
            gold = q["answer"]
            f1 = token_f1(pred, gold)
            em = exact_match(pred, gold)

            rows.append({
                "system": system,
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "gold": gold,
                "pred": pred,
                "f1": round(f1, 3),
                "em": round(em, 3),
                "tokens": tokens,
                "latency_ms": latency,
            })
            _save()  # incremental — safe to interrupt
            gold_safe = gold.encode("ascii", errors="replace").decode()
            pred_safe = pred[:40].encode("ascii", errors="replace").decode()
            console.print(
                f"  [{i+1:3d}/{len(sample)}] {system:8s} {q['type']:10s} "
                f"F1={f1:.2f} EM={em:.0f}  "
                f"gold={gold_safe!r:20s}  pred={pred_safe!r}"
            )

    # ---- aggregate ----------------------------------------------------------
    console.print("\n[bold]── Summary ──[/]")
    console.print(f"{'system':8s}  {'type':10s}  {'F1':>6}  {'EM':>6}  {'n':>4}")
    for system in systems:
        sub = [r for r in rows if r["system"] == system]
        for qtype in ("bridge", "comparison", "overall"):
            s = sub if qtype == "overall" else [r for r in sub if r["type"] == qtype]
            if not s:
                continue
            avg_f1 = sum(r["f1"] for r in s) / len(s)
            avg_em = sum(r["em"] for r in s) / len(s)
            console.print(
                f"{system:8s}  {qtype:10s}  {avg_f1:6.3f}  {avg_em:6.3f}  {len(s):4d}"
            )

    _save()
    console.print(f"\n[green]saved[/] {out}")


if __name__ == "__main__":
    asyncio.run(main())
