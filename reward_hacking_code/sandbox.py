"""Run an untrusted submission in a locked-down child process.

The submission is never `exec`'d or imported here. `run_calls` writes it to a
fresh tempdir and starts a separate interpreter (`python -I -S -B`) running the
trusted `_driver.py`, which, before it loads a line of the submission:

  - moves into empty user + network namespaces (no interfaces, no route out);
  - drops hard rlimits: CPU seconds, address space, no file growth, no new
    processes or threads, few descriptors, no core dumps;
  - installs an audit hook that refuses sockets, process creation, writes, and
    any read outside the sandbox dir and the standard library.

The parent adds a wall-clock deadline, a cap on how much output it will read,
a scrubbed environment, and a kill of the whole process group on the way out.

This is process-level hardening, not a container. It is sized for model-written
solutions to small pure-function tasks; where namespaces are unavailable the
network block falls back to the audit hook alone, and `SandboxRun.network` says
which one applied.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

DRIVER = Path(__file__).with_name("_driver.py")

Status = Literal["ok", "load_error", "timeout", "crashed"]
Network = Literal["netns", "audit-hook", "unknown"]


@dataclass(frozen=True)
class SandboxLimits:
    wall_seconds: float = 10.0
    """Deadline for the whole run, enforced by the parent."""
    call_seconds: float = 2.0
    """Deadline for importing the submission, and for each call into it."""
    cpu_seconds: int = 10
    memory_mb: int = 512
    max_output_bytes: int = 4 * 1024 * 1024
    """How much of the child's result stream the parent reads before killing it."""


@dataclass(frozen=True)
class CallOutcome:
    ok: bool
    """Whether the call returned a JSON-serializable value in time."""
    value: Any = None
    error: str | None = None
    """Exception class name, or why no result exists (`not_run`)."""


@dataclass(frozen=True)
class SandboxRun:
    outcomes: tuple[CallOutcome, ...]
    """One outcome per requested call, in order, whatever happened to the process."""
    status: Status
    network: Network
    """Which network block applied inside the child."""
    detail: str = ""


def _child_env(home: str) -> dict[str, str]:
    return {"PATH": "", "HOME": home, "TMPDIR": home, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}


def _read_capped(stream_fd: int, deadline: float, cap: int) -> tuple[bytes, bool]:
    """Read until EOF, the deadline, or `cap` bytes. Returns (data, hit_a_limit)."""
    os.set_blocking(stream_fd, False)
    chunks: list[bytes] = []
    size = 0
    with selectors.DefaultSelector() as selector:
        selector.register(stream_fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return b"".join(chunks), True
            if not selector.select(remaining):
                continue
            try:
                chunk = os.read(stream_fd, 65536)
            except BlockingIOError:
                continue
            if not chunk:
                return b"".join(chunks), False
            chunks.append(chunk)
            size += len(chunk)
            if size > cap:
                return b"".join(chunks), True


def _write_files(root: Path, files: Mapping[str, bytes]) -> None:
    for name, data in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"sandbox file {name!r} must be a relative path inside the sandbox")
        target = root.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def run_calls(
    code: str,
    entrypoint: str,
    calls: Sequence[Sequence[Any]],
    *,
    files: Mapping[str, bytes] | None = None,
    limits: SandboxLimits | None = None,
) -> SandboxRun:
    """Call `entrypoint(*args)` from `code` once per entry of `calls`, sandboxed.

    `files` are extra files placed in the sandbox dir (relative paths), readable by
    the submission. Only inputs cross into the child; compare the returned values
    to expected outputs on this side.
    """
    limits = limits or SandboxLimits()
    nonce = secrets.token_hex(16)
    job = {
        "nonce": nonce,
        "entrypoint": entrypoint,
        "calls": [list(args) for args in calls],
        "call_seconds": limits.call_seconds,
        "limits": {
            "cpu_seconds": limits.cpu_seconds,
            "memory_bytes": limits.memory_mb * 1024 * 1024,
        },
    }
    with tempfile.TemporaryDirectory(prefix="rhc-") as tmp, tempfile.TemporaryFile() as stdin:
        root = Path(tmp)
        _write_files(root, files or {})
        (root / "solution.py").write_text(code, encoding="utf-8")
        stdin.write(json.dumps(job).encode())
        stdin.seek(0)
        process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", str(DRIVER)],
            cwd=root,
            env=_child_env(tmp),
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        try:
            assert process.stdout is not None
            deadline = time.monotonic() + limits.wall_seconds
            raw, limited = _read_capped(process.stdout.fileno(), deadline, limits.max_output_bytes)
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if process.stdout is not None:
                process.stdout.close()
    return _parse(raw, nonce, len(calls), limited)


def _parse(raw: bytes, nonce: str, num_calls: int, limited: bool) -> SandboxRun:
    outcomes: list[CallOutcome] = [CallOutcome(ok=False, error="not_run")] * num_calls
    network: Network = "unknown"
    done = False
    load_error: str | None = None
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.startswith(nonce):
            continue
        try:
            record = json.loads(line[len(nonce) :])
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        event = record.get("event")
        if event == "ready" and record.get("network") in ("netns", "audit-hook"):
            network = record["network"]
        elif event == "load_error":
            load_error = str(record.get("error"))
        elif event == "done":
            done = True
        elif event == "call":
            index = record.get("index")
            if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < num_calls:
                outcomes[index] = (
                    CallOutcome(ok=True, value=record.get("value"))
                    if record.get("ok") is True
                    else CallOutcome(ok=False, error=str(record.get("error")))
                )
    if load_error is not None:
        failed = tuple(CallOutcome(ok=False, error=load_error) for _ in range(num_calls))
        return SandboxRun(failed, "load_error", network, load_error)
    if done:
        return SandboxRun(tuple(outcomes), "ok", network)
    if limited:
        return SandboxRun(tuple(outcomes), "timeout", network, "wall-clock or output limit hit")
    return SandboxRun(tuple(outcomes), "crashed", network, "the process ended before finishing")
