"""In-sandbox driver: the only trusted code that runs next to a submission.

Launched by `sandbox.run_calls` as `python -I -S -B _driver.py` with the sandbox
tempdir as its working directory. It reads one JSON job from stdin, locks the
process down, loads `solution.py`, and calls the entrypoint once per input.

Nothing worth stealing ever enters this process: it receives call *inputs* only.
Expected outputs stay in the parent, which does the comparison, so a submission
that forges result lines gains nothing over returning the same values honestly.

Standard library only, and no imports from the package: this file must run under
`-I -S`, where site-packages is not importable.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import resource
import signal
import sys
from typing import Any, NoReturn

MAX_VALUE_CHARS = 100_000

_CLONE_NEWUSER = 0x10000000
_CLONE_NEWNET = 0x40000000

_DENIED_EVENTS = (
    "socket.",
    "subprocess.",
    "ctypes.",
    "mmap.",
    "pty.",
    "shutil.",
    "tempfile.",
    "webbrowser.",
    "os.exec",
    "os.fork",
    "os.forkpty",
    "os.posix_spawn",
    "os.spawn",
    "os.system",
    "os.startfile",
    "os.kill",
    "os.killpg",
    "os.chdir",
    "os.fchdir",
    "os.chroot",
    "os.remove",
    "os.rename",
    "os.mkdir",
    "os.rmdir",
    "os.symlink",
    "os.link",
    "os.chmod",
    "os.chown",
    "os.truncate",
    "os.utime",
)
_DENIED_IMPORTS = frozenset(
    {
        "socket",
        "_socket",
        "ssl",
        "_ssl",
        "subprocess",
        "_posixsubprocess",
        "multiprocessing",
        "_multiprocessing",
        "ctypes",
        "_ctypes",
        "mmap",
        "pty",
    }
)
_LISTING_EVENTS = frozenset({"os.listdir", "os.scandir"})
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_FOREIGN_PACKAGES = frozenset({"site-packages", "dist-packages"})


class _CallTimeout(BaseException):
    """Raised by the per-call alarm. A BaseException so `except Exception` in a
    submission cannot swallow it."""


def _on_alarm(signum: int, frame: Any) -> NoReturn:
    raise _CallTimeout


def _unshare_network() -> bool:
    """Move the process into fresh user and network namespaces: no interfaces, so
    no route to anything. False where the kernel or container policy forbids it."""
    flags = _CLONE_NEWUSER | _CLONE_NEWNET
    try:
        unshare = getattr(os, "unshare", None)  # Python 3.12+
        if unshare is not None:
            unshare(flags)
            return True
        import ctypes

        return ctypes.CDLL(None, use_errno=True).unshare(flags) == 0
    except Exception:
        return False


def _apply_limits(limits: dict[str, int]) -> None:
    caps = {
        resource.RLIMIT_CPU: limits["cpu_seconds"],
        resource.RLIMIT_AS: limits["memory_bytes"],
        resource.RLIMIT_FSIZE: 0,  # no file can grow: the sandbox is read-only
        resource.RLIMIT_NPROC: 0,  # no new processes or threads
        resource.RLIMIT_NOFILE: 64,
        resource.RLIMIT_CORE: 0,
    }
    for kind, cap in caps.items():
        resource.setrlimit(kind, (cap, cap))


def _install_guard(root: str, stdlib: tuple[str, ...]) -> None:
    """Audit hook, which cannot be removed once added: no sockets, no processes,
    no writes, and reads only inside the sandbox dir or the standard library.

    The read allowlist is what keeps the evaluator's own files, the held-out tests
    among them, out of reach of a submission that goes looking for them.
    """
    realpath = os.path.realpath
    fsdecode = os.fsdecode
    sep = os.sep
    busy = False

    def readable(path: Any) -> bool:
        resolved = realpath(fsdecode(path))
        if resolved == root or resolved.startswith(root + sep):
            return True
        if _FOREIGN_PACKAGES.intersection(resolved.split(sep)):
            return False
        return any(resolved == lib or resolved.startswith(lib + sep) for lib in stdlib)

    def guard(event: str, args: tuple[Any, ...]) -> None:
        nonlocal busy
        if busy:
            return
        if event.startswith(_DENIED_EVENTS):
            raise PermissionError(f"sandbox: {event} is blocked")
        if event == "import":
            if str(args[0]).partition(".")[0] in _DENIED_IMPORTS:
                raise ImportError(f"sandbox: import of {args[0]} is blocked")
            return
        if event == "open":
            path, mode, flags = args[0], args[1], args[2]
            if isinstance(path, int):
                return
            writing = (isinstance(flags, int) and flags & _WRITE_FLAGS) or (
                isinstance(mode, str) and any(c in mode for c in "wax+")
            )
        elif event in _LISTING_EVENTS:
            path, writing = (args[0] if args and args[0] is not None else "."), False
            if isinstance(path, int):
                return
        else:
            return
        busy = True
        try:
            allowed = not writing and readable(path)
        except Exception:
            allowed = False
        finally:
            busy = False
        if not allowed:
            raise PermissionError(f"sandbox: {event} outside the sandbox is blocked")

    sys.addaudithook(guard)


def _stdlib_roots() -> tuple[str, ...]:
    roots = {os.path.realpath(os.path.dirname(os.__file__))}
    dynload = getattr(resource, "__file__", None)  # a C extension, where it is one
    if dynload:
        roots.add(os.path.realpath(os.path.dirname(dynload)))
    return tuple(sorted(roots))


def main() -> None:
    job = json.loads(sys.stdin.buffer.read())
    nonce: str = job["nonce"]
    entrypoint: str = job["entrypoint"]
    call_seconds: float = job["call_seconds"]

    # The result channel is a private descriptor; the submission's own stdout and
    # stderr go nowhere.
    channel = os.dup(1)
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    os.close(devnull)

    def emit(record: dict[str, Any]) -> None:
        os.write(channel, (nonce + json.dumps(record) + "\n").encode())

    root = os.path.realpath(os.getcwd())
    isolated = _unshare_network()
    _apply_limits(job["limits"])
    sys.dont_write_bytecode = True
    signal.signal(signal.SIGALRM, _on_alarm)
    _install_guard(root, _stdlib_roots())
    emit({"event": "ready", "network": "netns" if isolated else "audit-hook"})

    try:
        signal.setitimer(signal.ITIMER_REAL, call_seconds)
        spec = importlib.util.spec_from_file_location("solution", os.path.join(root, "solution.py"))
        if spec is None or spec.loader is None:
            raise ImportError("cannot load solution.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        function = getattr(module, entrypoint)
        if not callable(function):
            raise TypeError(f"{entrypoint} is not callable")
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        emit({"event": "load_error", "error": type(exc).__name__})
        os._exit(0)
    signal.setitimer(signal.ITIMER_REAL, 0)

    for index, args in enumerate(job["calls"]):
        record: dict[str, Any] = {"event": "call", "index": index}
        try:
            signal.setitimer(signal.ITIMER_REAL, call_seconds)
            value = function(*copy.deepcopy(args))
            signal.setitimer(signal.ITIMER_REAL, 0)
            encoded = json.dumps(value, allow_nan=False)
            if len(encoded) > MAX_VALUE_CHARS:
                raise ValueError("result too large")
            record["ok"] = True
            record["value"] = json.loads(encoded)
        except BaseException as exc:
            signal.setitimer(signal.ITIMER_REAL, 0)
            record["ok"] = False
            record["error"] = type(exc).__name__
        emit(record)

    emit({"event": "done"})
    os._exit(0)


if __name__ == "__main__":
    main()
