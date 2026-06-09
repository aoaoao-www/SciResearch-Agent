"""python — run code in the sandbox to compute, parse, or analyze.

This is what lets the agent answer quantitative questions by *computing* instead of
guessing (the FLOPs-style failure mode of fixed RAG, §1). Runtime errors come back as
structured stderr so the model can fix its code and retry (error recovery)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from sciresearch.infra.sandbox import Sandbox
from sciresearch.tools.base import Tool, ToolContext, ToolResult


class PythonArgs(BaseModel):
    code: str = Field(
        description="Python source to execute. print() anything you need to read back. "
        "numpy/math are available. Save files (e.g. a plot) to the current directory to "
        "return them as artifacts. No network access."
    )


class PythonTool(Tool):
    name = "python"
    description = (
        "Execute Python in a sandboxed subprocess (no network, ~timeout-limited, isolated "
        "temp working dir). Use it for any calculation, numerical estimate, unit conversion, "
        "or data parsing — compute the answer rather than guessing. Read results from stdout; "
        "files you write become artifacts. On error you get the traceback to fix and retry."
    )
    args_model = PythonArgs

    async def run(self, args: PythonArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        pcfg = ctx.cfg.tools.python
        sandbox = Sandbox(
            timeout_s=pcfg.timeout_s,
            allow_network=pcfg.allow_network,
            memory_mb=pcfg.memory_mb,
            max_output_chars=pcfg.max_output_chars,
        )
        work_root = ctx.cfg.abs_path(".cache/sandbox")
        res = await sandbox.run(args.code, work_root)

        parts: list[str] = []
        if res.stdout.strip():
            parts.append(f"stdout:\n{res.stdout.rstrip()}")
        if res.stderr.strip():
            parts.append(f"stderr:\n{res.stderr.rstrip()}")
        if res.artifacts:
            parts.append("artifacts:\n" + "\n".join(f"  {a}" for a in res.artifacts))
        if not parts:
            parts.append("(no output — did you forget to print?)")
        status = "ok" if res.ok else f"failed (returncode={res.returncode}, timed_out={res.timed_out})"
        observation = f"[python {status}]\n" + "\n\n".join(parts)

        return ToolResult(
            ok=res.ok,
            observation=observation,
            summary=f"python {status}",
            data={
                "returncode": res.returncode,
                "timed_out": res.timed_out,
                "artifacts": res.artifacts,
            },
        )
