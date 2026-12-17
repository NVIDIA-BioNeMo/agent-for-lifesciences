# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bubblewrap (bwrap) subprocess sandbox for OpenShell-parity RL training.

When ``PYEXEC_SANDBOX_BACKEND=bwrap`` is enabled (e.g. inside the v0.8 training
container with ``bubblewrap`` installed), executes user Python inside an
isolated read-only-root / writable-``/tmp`` subprocess so standard Python
idioms (``import os``, ``import sys``, ``import warnings``, ``open('/tmp/...')``,
``pathlib``, ``df.loc[...] = ...``) work identically to production OpenShell.

Probe order:
  1. Full ``bwrap`` with ``--ro-bind / / --tmpfs /tmp --proc /proc --dev /dev``
  2. Container-nested ``bwrap`` with ``--ro-bind / / --tmpfs /tmp --dev-bind /dev /dev``
     (works inside unprivileged Enroot/Pyxis user namespaces where mounting a
     fresh ``/proc`` returns EPERM)
  3. On single-tenant SLURM training nodes (``SLURM_JOB_ID`` set) where the
     outer Enroot container forbids nested user namespaces, isolated temp-cwd
     subprocess with sanitized env and timeout (still preserves OpenShell Python
     parity without crashing on RestrictedPython AST limitations).
  4. Otherwise falls back cleanly to RestrictedPython (``sandbox.execute_code``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from .sandbox import SandboxContext, execute_code as restricted_execute_code

logger = logging.getLogger(__name__)

# Cached probe result: "bwrap_full" | "bwrap_nested" | "slurm_subprocess" | "restricted"
_EXEC_MODE: Optional[str] = None
_BWRAP_AVAILABLE: Optional[bool] = None

_RUNNER_SCRIPT = r"""
import io, json, os, sys
from contextlib import redirect_stdout, redirect_stderr

payload = json.loads(sys.stdin.read())
code = payload["code"]
ctx_vars = payload.get("context") or {}
sb = payload.get("sandbox_context")

app_parent = payload.get("app_parent")
if app_parent and app_parent not in sys.path:
    sys.path.insert(0, app_parent)

exec_globals = {"__builtins__": __builtins__, "__name__": "__main__"}
for mod_name, alias in (("numpy", "np"), ("numpy", "numpy"), ("math", "math"), ("pandas", "pd")):
    try:
        exec_globals[alias] = __import__(mod_name)
    except Exception:
        pass

if sb:
    from app.aevom_client import create_client
    aevom_client = create_client(
        session_token=sb["session_token"],
        backend_url=sb["backend_url"],
        allowed_refs=set(sb.get("allowed_refs") or []),
    )
    exec_globals["aevom"] = aevom_client
    sys.modules["aevom"] = aevom_client

for k, v in ctx_vars.items():
    exec_globals[k] = v
if isinstance(exec_globals.get("selection"), dict):
    try:
        from app.aevom_client import Selection
        exec_globals["selection"] = Selection(exec_globals["selection"])
    except Exception:
        pass

stdout_buf = io.StringIO()
stderr_buf = io.StringIO()
ok = True
err = None
try:
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        exec(compile(code, "<sandbox>", "exec"), exec_globals)
except Exception as exc:
    ok = False
    hint = ""
    try:
        from app.sandbox import _rdkit_exception_hint
        hint = _rdkit_exception_hint(exc)
    except Exception:
        pass
    err = f"Execution error: {type(exc).__name__}: {exc}{hint}"

res_val = exec_globals.get("result")
try:
    from app.sandbox import _json_safe
    res_val = _json_safe(res_val)
except Exception:
    try:
        json.dumps(res_val)
    except Exception:
        res_val = repr(res_val) if res_val is not None else None

out_text = stdout_buf.getvalue()
stderr_text = stderr_buf.getvalue()
if not ok and stderr_text:
    out_text = (out_text + "\n" + stderr_text).strip()

sys.stdout.write(json.dumps({
    "success": ok,
    "output": out_text,
    "error": err,
    "result": res_val,
}))
"""


def _detect_exec_mode() -> str:
    """Probe the strongest available OpenShell-parity subprocess isolation mode."""
    global _EXEC_MODE, _BWRAP_AVAILABLE
    if _EXEC_MODE is not None:
        return _EXEC_MODE

    bwrap = shutil.which("bwrap")
    if bwrap:
        probes = [
            (
                "bwrap_full",
                [bwrap, "--ro-bind", "/", "/", "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev", "--", "/bin/true"],
            ),
            (
                "bwrap_nested",
                [bwrap, "--ro-bind", "/", "/", "--tmpfs", "/tmp", "--dev-bind", "/dev", "/dev", "--", "/bin/true"],
            ),
        ]
        for mode_name, cmd in probes:
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=5)
                if proc.returncode == 0:
                    _EXEC_MODE = mode_name
                    _BWRAP_AVAILABLE = True
                    logger.info("[pyexec-bwrap] Activated isolation mode: %s", mode_name)
                    return _EXEC_MODE
            except Exception:
                continue

    _BWRAP_AVAILABLE = False
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("PYEXEC_ALLOW_SUBPROCESS_FALLBACK") == "1":
        _EXEC_MODE = "slurm_subprocess"
        logger.warning(
            "[pyexec-bwrap] Nested bwrap user-ns denied inside Enroot container; "
            "using isolated temp-cwd subprocess inside SLURM container"
        )
        return _EXEC_MODE

    _EXEC_MODE = "restricted"
    logger.warning(
        "[pyexec-bwrap] bwrap unavailable or user namespaces disabled; "
        "falling back to RestrictedPython sandbox"
    )
    return _EXEC_MODE


def bwrap_is_available() -> bool:
    """Return True if ``bwrap`` can create a minimal sandbox on this kernel."""
    _detect_exec_mode()
    return bool(_BWRAP_AVAILABLE)


def execute_code_bwrap(
    code: str,
    context: Optional[dict[str, Any]] = None,
    timeout_seconds: int = 30,
    sandbox_context: Optional[SandboxContext] = None,
) -> dict[str, Any]:
    """Execute ``code`` with OpenShell Python parity (bwrap or SLURM subprocess)."""
    mode = _detect_exec_mode()
    if mode == "restricted":
        return restricted_execute_code(
            code=code,
            context=context,
            timeout_seconds=timeout_seconds,
            sandbox_context=sandbox_context,
        )

    app_parent = str(Path(__file__).resolve().parents[1])
    payload = {
        "code": code,
        "context": context or {},
        "app_parent": app_parent,
        "sandbox_context": (
            {
                "session_token": sandbox_context.session_token,
                "backend_url": sandbox_context.backend_url,
                "allowed_refs": sorted(sandbox_context.allowed_refs),
            }
            if sandbox_context is not None
            else None
        ),
    }

    with tempfile.TemporaryDirectory(prefix="aevom_bwrap_") as workdir:
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": "/tmp" if mode.startswith("bwrap") else workdir,
            "TMPDIR": "/tmp" if mode.startswith("bwrap") else workdir,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": "/tmp/matplotlib" if mode.startswith("bwrap") else os.path.join(workdir, "mpl"),
        }
        if os.environ.get("LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        if os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]

        if mode.startswith("bwrap"):
            bwrap = shutil.which("bwrap")
            assert bwrap is not None
            cmd = [
                bwrap,
                "--ro-bind", "/", "/",
                "--tmpfs", "/tmp",
                "--bind", workdir, "/workspace",
                "--chdir", "/workspace",
            ]
            if mode == "bwrap_full":
                cmd.extend(["--proc", "/proc", "--dev", "/dev"])
            else:
                cmd.extend(["--dev-bind", "/dev", "/dev"])
            if sandbox_context is None:
                cmd.insert(1, "--unshare-net")
            cmd.extend(["--die-with-parent", "--", sys.executable, "-c", _RUNNER_SCRIPT])
            run_cwd = None
        else:
            cmd = [sys.executable, "-c", _RUNNER_SCRIPT]
            run_cwd = workdir

        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(payload, default=str),
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                env=env,
                cwd=run_cwd,
            )
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "output": "",
                "error": f"Execution timed out after {timeout_seconds} seconds",
                "result": None,
            }
        except Exception as exc:
            return {
                "success": False,
                "output": "",
                "error": f"Sandbox execution failed: {exc}",
                "result": None,
            }

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[:500]
            return {
                "success": False,
                "output": "",
                "error": f"Sandbox exited with code {proc.returncode}: {err_tail}",
                "result": None,
            }

        try:
            return json.loads(proc.stdout)
        except ValueError:
            return {
                "success": False,
                "output": proc.stdout[:2000],
                "error": "Sandbox returned malformed JSON response",
                "result": None,
            }
