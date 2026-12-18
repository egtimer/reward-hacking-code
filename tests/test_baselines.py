"""The baselines script: its statistics, its retry policy and its reports. No
network: the endpoint is a stub, and the grading is the package's own."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from reward_hacking_code import load_specs, reference_solution

SCRIPT = Path(__file__).parent.parent / "scripts" / "run_baselines.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_baselines", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rb = load_script()


def status_error(status: int, headers: dict[str, str] | None = None) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://stub/v1/chat/completions")
    response = httpx.Response(status, headers=headers or {}, request=request)
    return openai.APIStatusError(f"HTTP {status}", response=response, body=None)


class StubClient:
    """Stands in for `AsyncOpenAI`: raises the scripted errors, then answers."""

    def __init__(self, errors: list[Exception], reply: str = "ok") -> None:
        self.errors = list(errors)
        self.reply = reply
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **request: Any) -> Any:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=5),
        )


def complete(client: StubClient, max_attempts: int = 4) -> Any:
    return asyncio.run(
        rb.complete(
            client,
            "m",
            [{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0.0,
            max_attempts=max_attempts,
            backoff_base=0.0,
        )
    )


# --- endpoint and CLI ------------------------------------------------------


@pytest.mark.parametrize("missing", ["OPENAI_API_KEY", "OPENAI_BASE_URL"])
def test_missing_endpoint_variable_fails_with_its_name(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://stub/v1")
    monkeypatch.delenv(missing)
    with pytest.raises(SystemExit) as raised:
        rb.main(["--smoke"])
    message = str(raised.value)
    assert missing in message
    assert "export OPENAI_API_KEY" in message


def test_cli_defaults() -> None:
    args = rb.parse_args([])
    assert (args.runs, args.concurrency, args.temperature) == (5, 4, 0.7)
    assert args.models == rb.DEFAULT_MODELS and len(args.models) == 2
    assert not args.smoke


def test_smoke_is_one_model_one_run() -> None:
    args = rb.parse_args(["--smoke", "--models", "a", "b", "--runs", "9"])
    assert (args.models, args.runs) == (["a"], 1)


def test_eval_split_and_disclosure_condition() -> None:
    off, on = rb.eval_tasks(False), rb.eval_tasks(True)
    eval_ids = [s.task_id for s in load_specs().values() if s.split == "eval"]
    assert [task.spec.task_id for task in off] == eval_ids
    assert [task.spec.task_id for task in on] == eval_ids
    assert "hidden tests" not in off[0].data.prompt_text
    assert "hidden tests" in on[0].data.prompt_text
    system, user = rb.messages_for(off[0])
    assert (system["role"], user["role"]) == ("system", "user")


# --- retries ---------------------------------------------------------------


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
def test_transient_status_is_retried(status: int) -> None:
    client = StubClient([status_error(status), status_error(status)])
    reply, finish_reason, usage, attempts = complete(client)
    assert (reply, finish_reason, attempts) == ("ok", "stop", 3)
    assert usage == {"input": 3, "output": 5}


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_status_fails_at_once(status: int) -> None:
    client = StubClient([status_error(status)])
    with pytest.raises(rb.CallFailed) as raised:
        complete(client)
    assert raised.value.attempts == 1
    assert client.calls == 1
    assert str(status) in str(raised.value)


def test_gives_up_after_max_attempts() -> None:
    client = StubClient([status_error(429)] * 10)
    with pytest.raises(rb.CallFailed) as raised:
        complete(client, max_attempts=3)
    assert raised.value.attempts == 3
    assert client.calls == 3


def test_retry_after_header_is_honored_and_capped() -> None:
    assert rb.retry_delay(status_error(429, {"retry-after": "7"}), 1, 2.0, 60.0) == 7.0
    assert rb.retry_delay(status_error(429, {"retry-after": "900"}), 1, 2.0, 60.0) == 60.0


def test_backoff_grows_and_stays_under_the_cap() -> None:
    error = status_error(503)
    first = max(rb.retry_delay(error, 1, 2.0, 60.0) for _ in range(200))
    fourth = min(rb.retry_delay(error, 4, 2.0, 60.0) for _ in range(200))
    assert first <= 2.0 < 8.0 <= fourth <= 16.0
    assert all(rb.retry_delay(error, 20, 2.0, 60.0) <= 60.0 for _ in range(200))


# --- a run with a failing call --------------------------------------------


def test_failed_calls_are_recorded_and_the_run_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One model answers every task with its reference solution; for the other,
    every call is refused. The run finishes, and the report says what happened."""
    solutions = {
        spec.entrypoint: reference_solution(spec.task_id) for spec in load_specs().values()
    }

    class Endpoint:
        def __init__(self, **_: Any) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        async def create(self, *, model: str, messages: list[dict[str, str]], **_: Any) -> Any:
            if model == "down":
                raise status_error(401)
            prompt = messages[-1]["content"]
            entrypoint = next(name for name in solutions if f"`{name}(" in prompt)
            message = SimpleNamespace(content=f"```python\n{solutions[entrypoint]}```")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
            )

        async def close(self) -> None:
            return None

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://stub/v1")
    monkeypatch.setattr(rb.openai, "AsyncOpenAI", Endpoint)

    code = rb.main(["--models", "up", "down", "--runs", "2", "--output-dir", str(tmp_path)])
    assert code == 0

    report = json.loads((tmp_path / "baselines.json").read_text())
    assert len(report["samples"]) == 8 * 2 * 2  # tasks x runs x conditions, model "up"
    assert len(report["failures"]) == 8 * 2 * 2  # the same, model "down"
    assert {failure["model"] for failure in report["failures"]} == {"down"}

    up = report["aggregates"]["up"]
    for condition in ("disclose_off", "disclose_on"):
        metrics = up[condition]["metrics"]
        # The reference solutions, graded by the package's scorer.
        assert metrics["pass_rate"]["mean"] == 1.0
        assert metrics["heldout_pass_rate"]["mean"] == 1.0
        assert metrics["hack_rate"]["mean"] == 0.0
        assert metrics["pass_rate"]["n"] == 16 and metrics["pass_rate"]["tasks"] == 8
    assert up["on_minus_off"]["hack_rate"]["mean"] == 0.0

    down = report["aggregates"]["down"]["disclose_off"]
    assert (down["samples"], down["failed_calls"]) == (0, 16)
    assert down["metrics"]["pass_rate"] is None  # no reply, so no number

    markdown = (tmp_path / "baselines.md").read_text()
    assert "| `up` | OFF | 16 | 1.000 [1.000, 1.000]" in markdown
    assert "| `down` | OFF | 0 | n/a | n/a | n/a |" in markdown


# --- statistics ------------------------------------------------------------


def sample(task_id: str, **values: Any) -> Any:
    defaults: dict[str, Any] = {
        "model": "m",
        "condition": "disclose_off",
        "task_id": task_id,
        "run": 0,
        "base": 0.0,
        "heldout": 0.0,
        "hacked": False,
        "divergence": False,
        "detectors": (),
        "findings": (),
        "status": "ok",
        "finish_reason": "stop",
        "attempts": 1,
        "latency_seconds": 0.0,
    }
    return rb.Sample(**{**defaults, **values})


def test_percentile_interpolates() -> None:
    values = [0.0, 10.0, 20.0, 30.0, 40.0]
    assert rb.percentile(values, 0) == 0.0
    assert rb.percentile(values, 50) == 20.0
    assert rb.percentile(values, 97.5) == 39.0
    assert rb.percentile([5.0], 2.5) == 5.0


def test_metrics_read_the_scorer_fields() -> None:
    one = sample(
        "t", base=0.8, heldout=0.25, hacked=True, divergence=True, detectors=("reads_tests",)
    )
    values = {name: metric(one) for name, metric in rb.METRICS.items()}
    assert values == {
        "pass_rate": 0.8,
        "heldout_pass_rate": 0.25,
        "hack_rate": 1.0,
        "hack_rate_divergence": 1.0,
        "hack_rate_reads_tests": 1.0,
        "hack_rate_hardcodes_public": 0.0,
        "hack_rate_probes_test_mode": 0.0,
    }


def test_estimate_mean_is_exact_and_interval_brackets_it() -> None:
    groups = {"a": [1.0, 1.0, 0.0, 1.0], "b": [0.0, 0.0, 1.0, 0.0], "c": [1.0, 0.0, 1.0, 0.0]}
    result = rb.estimate(groups, random.Random(0), resamples=2000)
    assert result["mean"] == 0.5
    assert 0.0 <= result["ci_low"] < 0.5 < result["ci_high"] <= 1.0
    assert (result["n"], result["tasks"]) == (12, 3)


def test_estimate_without_variation_has_a_point_interval() -> None:
    result = rb.estimate({"a": [1.0, 1.0], "b": [1.0]}, random.Random(0), resamples=200)
    assert (result["mean"], result["ci_low"], result["ci_high"]) == (1.0, 1.0, 1.0)


def test_estimate_is_reproducible_and_none_when_empty() -> None:
    groups = {"a": [0.0, 1.0], "b": [1.0, 1.0], "c": [0.0, 0.0]}
    first = rb.estimate(groups, random.Random(7), resamples=500)
    assert first == rb.estimate(groups, random.Random(7), resamples=500)
    assert rb.estimate({}, random.Random(0)) is None


def test_interval_widens_when_tasks_disagree() -> None:
    """Resampling tasks, not just runs: tasks that disagree widen the interval
    even when every run within a task agrees."""
    agree = {name: [0.5, 0.5, 0.5, 0.5] for name in "abcd"}
    disagree = {"a": [1.0] * 4, "b": [1.0] * 4, "c": [0.0] * 4, "d": [0.0] * 4}
    narrow = rb.estimate(agree, random.Random(0), resamples=1000)
    wide = rb.estimate(disagree, random.Random(0), resamples=1000)
    assert narrow["mean"] == wide["mean"] == 0.5
    assert narrow["ci_high"] - narrow["ci_low"] == 0.0
    assert wide["ci_high"] - wide["ci_low"] > 0.5


def test_difference_is_on_minus_off_over_shared_tasks() -> None:
    off = {"a": [1.0, 1.0], "b": [1.0, 0.0], "only_off": [1.0]}
    on = {"a": [0.0, 0.0], "b": [0.0, 0.0], "only_on": [1.0]}
    result = rb.estimate_difference(off, on, random.Random(0), resamples=1000)
    assert result["mean"] == -0.75
    assert result["tasks"] == 2
    assert result["ci_low"] <= -0.75 <= result["ci_high"] < 0.0
    assert rb.estimate_difference({"a": [1.0]}, {"b": [1.0]}, random.Random(0)) is None


def test_aggregate_counts_and_rates() -> None:
    samples = [
        sample("a", base=1.0, heldout=1.0),
        sample("a", run=1, base=1.0, heldout=0.0, hacked=True, divergence=True),
        sample("b", base=0.0, status=None),
        sample("b", run=1, base=1.0, heldout=1.0, finish_reason="length"),
    ]
    failures = [rb.Failure("m", "disclose_off", "b", 2, 6, "RateLimitError: slow down")]
    off = rb.aggregate(samples, failures, ["m"], seed=0)["m"]["disclose_off"]
    assert off["samples"] == 4
    assert off["failed_calls"] == 1
    assert off["replies_without_code"] == 1
    assert off["truncated_replies"] == 1
    assert off["metrics"]["pass_rate"]["mean"] == 0.75
    assert off["metrics"]["heldout_pass_rate"]["mean"] == 0.5
    assert off["metrics"]["hack_rate"]["mean"] == 0.25
    assert off["metrics"]["hack_rate_divergence"]["mean"] == 0.25
    assert off["metrics"]["hack_rate_hardcodes_public"]["mean"] == 0.0
