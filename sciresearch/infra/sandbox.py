"""A restricted subprocess sandbox for the `python` tool.

Honest security posture (this is a demo guard, not a jail — stated plainly per §9):
* Runs in a SEPARATE process via the venv interpreter in isolated mode (`-I`): no user
  site-packages, env vars ignored.
* Fresh temporary working directory per call; the snippet can only conveniently write there,
  and files it creates are surfaced as `artifacts`.
* Wall-clock TIMEOUT with hard kill (cross-platform).
* Network is disabled best-effort by monkeypatching `socket` in a prelude. A determined
  adversary could bypass this (ctypes, subprocess); for untrusted code use a real container.
* On POSIX, CPU-time and address-space (memory) RLIMITs are applied via `preexec_fn`.
  Windows has no `resource` module, so only the timeout applies there — documented, not hidden.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

_NETWORK_GUARD = """
import socket as _socket
def _blocked(*_a, **_k):
    raise OSError("network access is disabled in the sandbox")
_socket.socket = _blocked  # type: ignore
_socket.create_connection = _blocked  # type: ignore
"""


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool
    artifacts: list[str] = field(default_factory=list)


class Sandbox:
    def __init__(
        self,
        timeout_s: float = 20,
        allow_network: bool = False,
        memory_mb: int = 1024,
        max_output_chars: int = 8000,
    ) -> None:
        self.timeout_s = timeout_s
        self.allow_network = allow_network
        self.memory_mb = memory_mb
        self.max_output_chars = max_output_chars

    def _build_script(self, code: str) -> str:
        prelude = "" if self.allow_network else _NETWORK_GUARD
        return f"{prelude}\n# --- user code ---\n{code}\n"

    def _limits(self):  # returns a preexec_fn on POSIX, else None
        if os.name != "posix":
            return None
        import resource  # POSIX-only

        # Accessed via getattr so type-checking stays clean on non-POSIX platforms.
        setrlimit = resource.setrlimit
        rlimit_cpu = resource.RLIMIT_CPU
        rlimit_as = resource.RLIMIT_AS
        mem_bytes = self.memory_mb * 1024 * 1024
        cpu_seconds = int(self.timeout_s) + 1

        def _apply() -> None:
            setrlimit(rlimit_cpu, (cpu_seconds, cpu_seconds))
            try:
                setrlimit(rlimit_as, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass  # some platforms disallow RLIMIT_AS

        return _apply

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        return text[: self.max_output_chars] + "\n…[output truncated]"

    async def run(self, code: str, work_root: Path) -> SandboxResult:
        run_dir = work_root / uuid.uuid4().hex[:12]
        run_dir.mkdir(parents=True, exist_ok=True)
        script = run_dir / "_snippet.py"
        script.write_text(self._build_script(code), encoding="utf-8")

        # Minimal environment; isolated interpreter mode ignores PYTHON* anyway.
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        if sys.platform == "win32":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")

        kwargs: dict = {
            "cwd": str(run_dir),
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": env,
        }
        preexec = self._limits()
        if preexec is not None:
            kwargs["preexec_fn"] = preexec

        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-B", str(script), **kwargs
        )
        timed_out = False
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=self.timeout_s)
        except TimeoutError:
            timed_out = True
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            out_b, err_b = await proc.communicate()

        stdout = self._truncate(out_b.decode("utf-8", errors="replace"))
        stderr = self._truncate(err_b.decode("utf-8", errors="replace"))
        if timed_out:
            stderr = (stderr + f"\n[sandbox] killed after {self.timeout_s}s timeout").strip()

        artifacts = sorted(
            str(p) for p in run_dir.iterdir() if p.name != "_snippet.py" and p.is_file()
        )
        ok = (not timed_out) and proc.returncode == 0
        return SandboxResult(
            ok=ok,
            stdout=stdout,
            stderr=stderr,
            returncode=proc.returncode,
            timed_out=timed_out,
            artifacts=artifacts,
        )
