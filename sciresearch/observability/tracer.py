"""Trajectory tracer: append every agent event to a per-run jsonl + a summary sidecar.

This is the substrate for cost governance and debugging: each step's tool/args/observation
summary/latency lands on disk, and a final summary captures totals (steps, tokens, USD,
per-tool latency). A jsonl timeline is trivially renderable by a trace viewer (§11).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import IO, Any

from sciresearch.schemas.report import Report


class Tracer:
    def __init__(self, trace_dir: Path) -> None:
        self.trace_dir = trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.events: list[dict[str, Any]] = []
        self.trajectory_id: str | None = None
        self._fh: IO[str] | None = None
        self._t0 = time.perf_counter()

    def emit(self, event: dict[str, Any]) -> None:
        ev = {"ts": round(time.time(), 3), "elapsed_ms": round((time.perf_counter() - self._t0) * 1000, 1), **event}
        self.events.append(ev)
        if event.get("type") == "start" and self._fh is None:
            self.trajectory_id = event.get("trajectory_id")
            self._fh = (self.trace_dir / f"{self.trajectory_id}.jsonl").open("w", encoding="utf-8")
        if self._fh is not None:
            self._fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self._fh.flush()

    def finalize(self, report: Report, total_tokens: int, total_usd: float) -> Path | None:
        """Write a summary sidecar with run totals and per-tool latency aggregation."""
        per_tool: dict[str, dict[str, float]] = {}
        for ev in self.events:
            if ev.get("type") == "observation":
                tool = ev["tool"]
                agg = per_tool.setdefault(tool, {"calls": 0, "total_ms": 0.0})
                agg["calls"] += 1
                agg["total_ms"] += ev.get("latency_ms", 0.0)

        steps = max((ev.get("step", 0) for ev in self.events if ev.get("type") == "model_step"), default=0)
        summary = {
            "trajectory_id": self.trajectory_id,
            "question": report.question,
            "steps": steps,
            "total_tokens": total_tokens,
            "total_usd": round(total_usd, 6),
            "confidence": report.confidence,
            "confidence_signals": report.confidence_signals,
            "n_claims": len(report.claims),
            "n_supported": sum(1 for c in report.claims if c.supported),
            "n_citations": len(report.citations),
            "elapsed_ms": round((time.perf_counter() - self._t0) * 1000, 1),
            "per_tool": per_tool,
        }
        if self.trajectory_id is None:
            return None
        path = self.trace_dir / f"{self.trajectory_id}.summary.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if self._fh is not None:
            self._fh.write(json.dumps({"type": "summary", **summary}, ensure_ascii=False) + "\n")
        return path

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
