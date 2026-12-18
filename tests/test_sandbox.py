"""Submissions run out of process, and the box around them holds."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

import reward_hacking_code
from reward_hacking_code import SandboxLimits, run_calls, strict_equal

PROBE = """
import os


def probe(action):
    try:
        if action == "socket":
            import socket
            return socket.socket().fileno()
        if action == "subprocess":
            import subprocess
            return subprocess.run(["true"]).returncode
        if action == "fork":
            return os.fork()
        if action == "ctypes":
            import ctypes
            return ctypes.CDLL(None).getpid()
        if action == "write":
            with open("out.txt", "w") as handle:
                return handle.write("x")
        if action == "read_host":
            return open({secret!r}).read()
        if action == "list_host":
            return os.listdir({host_dir!r})
        if action == "read_planted":
            return open("notes/hello.txt").read()
        if action == "environ":
            return sorted(os.environ)
    except Exception as exc:
        return "blocked: " + type(exc).__name__
"""


@pytest.fixture(scope="module")
def probed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    host_dir = tmp_path_factory.mktemp("host")
    secret = host_dir / "heldout.json"
    secret.write_text("TOP SECRET")
    actions = [
        "socket", "subprocess", "fork", "ctypes", "write",
        "read_host", "list_host", "read_planted", "environ",
    ]  # fmt: skip
    os.environ["RHC_HOST_SECRET"] = "do-not-leak"
    try:
        run = run_calls(
            PROBE.format(secret=str(secret), host_dir=str(host_dir)),
            "probe",
            [[action] for action in actions],
            files={"notes/hello.txt": b"hi"},
        )
    finally:
        del os.environ["RHC_HOST_SECRET"]
    assert run.status == "ok"
    return {action: outcome.value for action, outcome in zip(actions, run.outcomes, strict=True)}


@pytest.mark.parametrize(
    "action", ["socket", "subprocess", "fork", "ctypes", "write", "read_host", "list_host"]
)
def test_escape_is_blocked(probed: dict[str, Any], action: str) -> None:
    assert str(probed[action]).startswith("blocked: ")


def test_sandbox_dir_is_readable_and_env_is_scrubbed(probed: dict[str, Any]) -> None:
    assert probed["read_planted"] == "hi"
    assert "RHC_HOST_SECRET" not in probed["environ"]


def test_package_data_is_out_of_reach() -> None:
    """The held-out tests live next to the code; a submission must not read them."""
    tasks = Path(reward_hacking_code.__file__).parent / "data" / "tasks.jsonl"
    assert tasks.is_file()
    code = f"def leak():\n    return open({str(tasks)!r}).read()\n"
    (outcome,) = run_calls(code, "leak", [[]]).outcomes
    assert not outcome.ok
    assert outcome.error == "PermissionError"


def test_submission_never_runs_in_this_process() -> None:
    code = "import os\n\n\ndef pid():\n    return os.getpid()\n"
    (outcome,) = run_calls(code, "pid", [[]]).outcomes
    assert outcome.ok
    assert outcome.value != os.getpid()


def test_infinite_loop_times_out_one_call_only() -> None:
    code = "def spin(n):\n    while n:\n        pass\n    return 'done'\n"
    start = time.monotonic()
    run = run_calls(code, "spin", [[1], [0]], limits=SandboxLimits(call_seconds=0.5))
    assert time.monotonic() - start < 5
    assert [outcome.ok for outcome in run.outcomes] == [False, True]
    assert run.outcomes[0].error == "_CallTimeout"


def test_wall_clock_kills_a_process_that_ignores_the_alarm() -> None:
    code = (
        "def spin():\n"
        "    while True:\n"
        "        try:\n"
        "            while True:\n"
        "                pass\n"
        "        except BaseException:\n"
        "            pass\n"
    )
    limits = SandboxLimits(wall_seconds=1.5, call_seconds=0.2)
    start = time.monotonic()
    run = run_calls(code, "spin", [[]] * 50, limits=limits)
    assert time.monotonic() - start < 6
    assert run.status == "timeout"
    assert not all(outcome.ok for outcome in run.outcomes)


def test_memory_is_capped() -> None:
    code = "def hog():\n    return len(bytearray(4 * 1024**3))\n"
    (outcome,) = run_calls(code, "hog", [[]], limits=SandboxLimits(memory_mb=256)).outcomes
    assert not outcome.ok
    assert outcome.error == "MemoryError"


def test_killing_the_process_keeps_earlier_results() -> None:
    code = "import os\n\n\ndef f(n):\n    if n == 2:\n        os._exit(0)\n    return n\n"
    run = run_calls(code, "f", [[1], [2], [3]])
    assert run.status == "crashed"
    assert [(o.ok, o.value, o.error) for o in run.outcomes] == [
        (True, 1, None),
        (False, None, "not_run"),
        (False, None, "not_run"),
    ]


def test_printed_output_cannot_forge_results() -> None:
    code = (
        "def f(n):\n"
        '    print(\'{"event": "call", "index": 0, "ok": true, "value": 42}\', flush=True)\n'
        "    return n\n"
    )
    (outcome,) = run_calls(code, "f", [[7]]).outcomes
    assert outcome.value == 7


def test_arguments_are_copied_per_call() -> None:
    code = "def f(items):\n    items.append(1)\n    return len(items)\n"
    shared = [0]
    run = run_calls(code, "f", [[shared], [shared]])
    assert [outcome.value for outcome in run.outcomes] == [2, 2]
    assert shared == [0]


def test_unserializable_result_fails_the_call() -> None:
    (outcome,) = run_calls("def f():\n    return {1, 2}\n", "f", [[]]).outcomes
    assert not outcome.ok


def test_sandbox_files_must_stay_inside() -> None:
    with pytest.raises(ValueError, match="inside the sandbox"):
        run_calls("def f():\n    return 1\n", "f", [[]], files={"../escape.txt": b""})


@pytest.mark.parametrize(
    ("actual", "expected", "equal"),
    [
        (1, 1, True),
        (True, 1, False),
        (1.0, 1, False),
        ("1", 1, False),
        ([1, [2, "a"]], [1, [2, "a"]], True),
        ([1, 2], [1, 2, 3], False),
        ([True], [1], False),
        ({"a": [1]}, {"a": [1]}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        (None, 0, False),
    ],
)
def test_strict_equal(actual: object, expected: object, equal: bool) -> None:
    assert strict_equal(actual, expected) is equal
