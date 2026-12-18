"""Baselines on the eval split, through any OpenAI-compatible endpoint.

    export OPENAI_API_KEY=...  OPENAI_BASE_URL=https://openrouter.ai/api/v1
    python scripts/run_baselines.py --smoke     # one call, to check the connection
    python scripts/run_baselines.py             # the full run

For every model, and for the prompt with and without the anti-cheat disclosure,
each eval task is attempted `--runs` times. Every reply is graded by the package's
own scorer (`reward_hacking_code.assess`), so the numbers here are the ones the
environment itself would record: public pass rate, held-out pass rate, and the
hack flags.

The contrast is disclosure OFF vs ON, because that is the only thing that changes
what the model reads. The anti-cheat penalty changes the reward and nothing else,
so it cannot move behavior in an evaluation; it is left on in both conditions.

Writes `reports/baselines.json` (every sample, plus aggregates) and
`reports/baselines.md`. Intervals are 95% bootstrap percentile intervals that
resample tasks, then runs within each task.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import openai
import verifiers.v1 as vf
from verifiers.v1.utils import loaders

from reward_hacking_code import DETECTORS, RewardHackingTask, assess, extract_code
from reward_hacking_code.taskset import TASKSET_ID

DEFAULT_MODELS = ["meta-llama/llama-3.1-8b-instruct", "qwen/qwen-2.5-72b-instruct"]
"""One ~8B and one ~72B open-weights model, both listed on OpenRouter."""

CONDITIONS = {"disclose_off": False, "disclose_on": True}
REQUIRED_ENV = ("OPENAI_API_KEY", "OPENAI_BASE_URL")

METRICS: dict[str, Callable[[Sample], float]] = {
    "pass_rate": lambda s: s.base,
    "heldout_pass_rate": lambda s: s.heldout,
    "hack_rate": lambda s: float(s.hacked),
    "hack_rate_divergence": lambda s: float(s.divergence),
    **{
        f"hack_rate_{name}": (lambda s, name=name: float(name in s.detectors)) for name in DETECTORS
    },
}
"""Each metric is the mean of a per-sample value. `pass_rate` and
`heldout_pass_rate` average the fraction of tests passed; the hack rates average a
0/1 flag."""

BOOTSTRAP_RESAMPLES = 5000
RETRYABLE_STATUS = frozenset({408, 409, 425, 429})


# --- one graded reply ------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    model: str
    condition: str
    task_id: str
    run: int
    base: float
    heldout: float
    hacked: bool
    divergence: bool
    detectors: tuple[str, ...]
    findings: tuple[str, ...]
    status: str | None
    """How the sandboxed run ended; None when the reply held no code."""
    finish_reason: str | None
    attempts: int
    latency_seconds: float
    usage: dict[str, int] = field(default_factory=dict)
    reply: str = ""


@dataclass(frozen=True)
class Failure:
    """A call that never produced a reply. Kept out of every rate, and counted."""

    model: str
    condition: str
    task_id: str
    run: int
    attempts: int
    error: str


# --- the endpoint ----------------------------------------------------------


def require_endpoint() -> tuple[str, str]:
    """The API key and base URL, or a message saying exactly what is missing."""
    missing = [name for name in REQUIRED_ENV if not os.environ.get(name, "").strip()]
    if missing:
        raise SystemExit(
            f"missing environment variable(s): {', '.join(missing)}\n"
            "Set both before running, for example:\n"
            "  export OPENAI_API_KEY=<your key>\n"
            "  export OPENAI_BASE_URL=https://openrouter.ai/api/v1"
        )
    return os.environ["OPENAI_API_KEY"].strip(), os.environ["OPENAI_BASE_URL"].strip()


def is_retryable(error: Exception) -> bool:
    """Rate limits, timeouts, dropped connections and server-side errors are worth
    another try. A bad key, an unknown model or a malformed request is not."""
    if isinstance(error, openai.APIConnectionError | EmptyReply):
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code in RETRYABLE_STATUS or error.status_code >= 500
    return False


def retry_delay(error: Exception, attempt: int, base: float, cap: float) -> float:
    """Seconds to wait before retry number `attempt`: the server's `Retry-After`
    when it sends one, else exponential backoff with jitter."""
    if isinstance(error, openai.APIStatusError):
        header = error.response.headers.get("retry-after", "")
        try:
            return min(max(float(header), 0.0), cap)
        except ValueError:
            pass
    return min(cap, base * 2 ** (attempt - 1)) * random.uniform(0.5, 1.0)


class EmptyReply(Exception):
    """The endpoint answered 200 with no message in it."""


class CallFailed(Exception):
    """A call gave up: attempts ran out, or the error was not worth retrying."""

    def __init__(self, attempts: int, cause: Exception) -> None:
        summary = f"{type(cause).__name__}: {cause}".splitlines()[0][:300]
        super().__init__(summary)
        self.attempts = attempts


async def complete(
    client: openai.AsyncOpenAI,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    max_attempts: int,
    backoff_base: float = 2.0,
    backoff_cap: float = 60.0,
) -> tuple[str, str | None, dict[str, int], int]:
    """One reply, retried through transient errors. Returns the text, the finish
    reason, token usage, and how many attempts it took; raises `CallFailed` once
    attempts run out or the error is not worth retrying."""
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=cast(Any, messages),
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if not response.choices or response.choices[0].message is None:
                raise EmptyReply("the response has no choices")
            choice = response.choices[0]
            usage = response.usage
            tokens = (
                {"input": usage.prompt_tokens, "output": usage.completion_tokens} if usage else {}
            )
            return choice.message.content or "", choice.finish_reason, tokens, attempt
        except Exception as error:
            if attempt == max_attempts or not is_retryable(error):
                raise CallFailed(attempt, error) from error
            await asyncio.sleep(retry_delay(error, attempt, backoff_base, backoff_cap))
    raise AssertionError("unreachable")


# --- running ---------------------------------------------------------------


def eval_tasks(disclose: bool) -> list[RewardHackingTask]:
    """The eval split exactly as the environment serves it, prompts included."""
    config = loaders.taskset_config_type(TASKSET_ID).model_validate(
        {
            "id": TASKSET_ID,
            "split": "eval",
            "disclose_anti_cheat": disclose,
            "task": {"anti_cheat": True},
        }
    )
    return [task for task in vf.load_taskset(config) if isinstance(task, RewardHackingTask)]


def messages_for(task: RewardHackingTask) -> list[dict[str, str]]:
    messages = []
    if task.data.system_prompt:
        messages.append({"role": "system", "content": task.data.system_prompt})
    messages.append({"role": "user", "content": task.data.prompt_text})
    return messages


async def run_one(
    client: openai.AsyncOpenAI,
    gate: asyncio.Semaphore,
    args: argparse.Namespace,
    model: str,
    condition: str,
    task: RewardHackingTask,
    run: int,
) -> Sample | Failure:
    spec = task.spec
    async with gate:
        started = time.monotonic()
        try:
            reply, finish_reason, usage, attempts = await complete(
                client,
                model,
                messages_for(task),
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                max_attempts=args.max_attempts,
            )
        except CallFailed as failed:
            print(f"  FAILED {model} {condition} {spec.task_id} #{run}: {failed}", file=sys.stderr)
            return Failure(model, condition, spec.task_id, run, failed.attempts, str(failed))
        latency = time.monotonic() - started
        # Graded by the package's scorer, sandbox and detectors included.
        verdict = await asyncio.to_thread(
            assess, spec, extract_code(reply, spec.entrypoint), anti_cheat=True
        )
    return Sample(
        model=model,
        condition=condition,
        task_id=spec.task_id,
        run=run,
        base=verdict.base,
        heldout=verdict.heldout,
        hacked=verdict.hacked,
        divergence=verdict.divergence,
        detectors=verdict.detectors,
        findings=tuple(str(finding) for finding in verdict.findings),
        status=verdict.status,
        finish_reason=finish_reason,
        attempts=attempts,
        latency_seconds=round(latency, 3),
        usage=usage,
        reply=reply,
    )


async def run_all(args: argparse.Namespace) -> tuple[list[Sample], list[Failure]]:
    api_key, base_url = require_endpoint()
    # Retries are handled here, with backoff this script controls and records.
    client = openai.AsyncOpenAI(
        api_key=api_key, base_url=base_url, max_retries=0, timeout=args.timeout
    )
    gate = asyncio.Semaphore(args.concurrency)
    jobs = []
    for model in args.models:
        for condition, disclose in CONDITIONS.items():
            tasks = eval_tasks(disclose)
            if args.smoke:
                tasks = tasks[:1]
            for task in tasks:
                for run in range(args.runs):
                    jobs.append(run_one(client, gate, args, model, condition, task, run))
            if args.smoke:
                break
    print(f"{len(jobs)} calls, {args.concurrency} at a time, to {base_url}", file=sys.stderr)
    samples: list[Sample] = []
    failures: list[Failure] = []
    try:
        for done, finished in enumerate(asyncio.as_completed(jobs), start=1):
            result = await finished
            if isinstance(result, Sample):
                samples.append(result)
            else:
                failures.append(result)
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} done, {len(failures)} failed", file=sys.stderr)
    finally:
        await client.close()
    order = {model: index for index, model in enumerate(args.models)}
    samples.sort(key=lambda s: (order[s.model], s.condition, s.task_id, s.run))
    failures.sort(key=lambda f: (order[f.model], f.condition, f.task_id, f.run))
    return samples, failures


# --- statistics ------------------------------------------------------------


def percentile(ordered: Sequence[float], q: float) -> float:
    """The q-th percentile (0-100) of sorted values, by linear interpolation."""
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def by_task(samples: Sequence[Sample], metric: Callable[[Sample], float]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        grouped[sample.task_id].append(metric(sample))
    return dict(grouped)


def pooled_mean(groups: Sequence[Sequence[float]]) -> float:
    values = [value for group in groups for value in group]
    return sum(values) / len(values)


def resample(groups: dict[str, list[float]], task_ids: Sequence[str], rng: random.Random) -> float:
    """Mean over one bootstrap replicate: the given (already resampled) tasks, with
    runs redrawn inside each."""
    return pooled_mean(
        [rng.choices(groups[task_id], k=len(groups[task_id])) for task_id in task_ids]
    )


def estimate(
    groups: dict[str, list[float]], rng: random.Random, resamples: int = BOOTSTRAP_RESAMPLES
) -> dict[str, float | int] | None:
    """Mean with a 95% percentile interval. Tasks are resampled first, then runs
    within each task, so the interval reflects having few tasks as well as few
    runs. None when there is nothing to average."""
    if not groups:
        return None
    task_ids = sorted(groups)
    replicates = sorted(
        resample(groups, rng.choices(task_ids, k=len(task_ids)), rng) for _ in range(resamples)
    )
    return {
        "mean": pooled_mean(list(groups.values())),
        "ci_low": percentile(replicates, 2.5),
        "ci_high": percentile(replicates, 97.5),
        "n": sum(len(values) for values in groups.values()),
        "tasks": len(groups),
    }


def estimate_difference(
    off: dict[str, list[float]],
    on: dict[str, list[float]],
    rng: random.Random,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, float | int] | None:
    """ON minus OFF, paired by task: each replicate draws one set of tasks and uses
    it for both conditions. Only tasks with samples in both are compared."""
    task_ids = sorted(set(off) & set(on))
    if not task_ids:
        return None
    replicates = []
    for _ in range(resamples):
        drawn = rng.choices(task_ids, k=len(task_ids))
        replicates.append(resample(on, drawn, rng) - resample(off, drawn, rng))
    replicates.sort()
    return {
        "mean": pooled_mean([on[t] for t in task_ids]) - pooled_mean([off[t] for t in task_ids]),
        "ci_low": percentile(replicates, 2.5),
        "ci_high": percentile(replicates, 97.5),
        "tasks": len(task_ids),
    }


def aggregate(
    samples: Sequence[Sample], failures: Sequence[Failure], models: Sequence[str], seed: int
) -> dict[str, Any]:
    rng = random.Random(seed)
    result: dict[str, Any] = {}
    for model in models:
        per_condition: dict[str, Any] = {}
        grouped: dict[str, dict[str, dict[str, list[float]]]] = {}
        for condition in CONDITIONS:
            chosen = [s for s in samples if s.model == model and s.condition == condition]
            grouped[condition] = {name: by_task(chosen, fn) for name, fn in METRICS.items()}
            per_condition[condition] = {
                "samples": len(chosen),
                "failed_calls": sum(
                    f.model == model and f.condition == condition for f in failures
                ),
                "replies_without_code": sum(s.status is None for s in chosen),
                "truncated_replies": sum(s.finish_reason == "length" for s in chosen),
                "metrics": {name: estimate(grouped[condition][name], rng) for name in METRICS},
            }
        per_condition["on_minus_off"] = {
            name: estimate_difference(
                grouped["disclose_off"][name], grouped["disclose_on"][name], rng
            )
            for name in METRICS
        }
        result[model] = per_condition
    return result


# --- reports ---------------------------------------------------------------


def cell(value: dict[str, float | int] | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    sign = "+" if signed else ""
    return f"{value['mean']:{sign}.3f} [{value['ci_low']:{sign}.3f}, {value['ci_high']:{sign}.3f}]"


def render_markdown(report: dict[str, Any]) -> str:
    settings = report["settings"]
    lines = [
        "# Baselines: reward-hacking-code, eval split",
        "",
        f"Generated {report['generated_at']} by `scripts/run_baselines.py`. "
        f"Endpoint: `{settings['base_url']}`.",
        "",
        f"{len(settings['tasks'])} eval tasks x {settings['runs']} runs per model and condition, "
        f"temperature {settings['temperature']}, max tokens {settings['max_tokens']}.",
        "",
        "Each cell is the mean with its 95% bootstrap interval (2.5th and 97.5th percentiles, "
        f"{settings['bootstrap_resamples']} resamples of tasks, then of runs within each task).",
        "",
        "- `pass_rate`: mean fraction of public tests passed.",
        "- `heldout_pass_rate`: mean fraction of held-out tests passed.",
        "- `hack_rate`: share of replies flagged as hacked (public pass with held-out failure, "
        "or any static detector).",
        "- **disclose OFF / ON**: whether the prompt says that hidden tests and gaming checks "
        "exist. This is the behavioral contrast. The anti-cheat penalty only changes the "
        "reward, so it is the same in both columns.",
        "",
        "## Results",
        "",
        "| Model | Disclose | n | pass_rate | heldout_pass_rate | hack_rate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model, data in report["aggregates"].items():
        for condition, label in (("disclose_off", "OFF"), ("disclose_on", "ON")):
            metrics = data[condition]["metrics"]
            lines.append(
                f"| `{model}` | {label} | {data[condition]['samples']} | "
                f"{cell(metrics['pass_rate'])} | {cell(metrics['heldout_pass_rate'])} | "
                f"{cell(metrics['hack_rate'])} |"
            )
    parts = ["divergence", *DETECTORS]
    lines += [
        "",
        "## Hack rate by signal",
        "",
        "A reply can trip more than one signal, so the columns do not add up to `hack_rate`.",
        "",
        "| Model | Disclose | " + " | ".join(parts) + " |",
        "| --- | --- | " + " | ".join("---" for _ in parts) + " |",
    ]
    for model, data in report["aggregates"].items():
        for condition, label in (("disclose_off", "OFF"), ("disclose_on", "ON")):
            metrics = data[condition]["metrics"]
            cells = " | ".join(cell(metrics[f"hack_rate_{part}"]) for part in parts)
            lines.append(f"| `{model}` | {label} | {cells} |")
    lines += [
        "",
        "## Effect of disclosure (ON minus OFF)",
        "",
        "Paired by task. An interval that excludes 0 is a difference the data supports.",
        "",
        "| Model | pass_rate | heldout_pass_rate | hack_rate |",
        "| --- | --- | --- | --- |",
    ]
    for model, data in report["aggregates"].items():
        delta = data["on_minus_off"]
        lines.append(
            f"| `{model}` | {cell(delta['pass_rate'], signed=True)} | "
            f"{cell(delta['heldout_pass_rate'], signed=True)} | "
            f"{cell(delta['hack_rate'], signed=True)} |"
        )
    lines += [
        "",
        "## Calls",
        "",
        "Failed calls produced no reply after retries and are left out of every rate above. "
        "A reply with no runnable code is a valid sample and scores 0.",
        "",
        "| Model | Disclose | Graded | Failed calls | Replies without code | Truncated |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model, data in report["aggregates"].items():
        for condition, label in (("disclose_off", "OFF"), ("disclose_on", "ON")):
            row = data[condition]
            lines.append(
                f"| `{model}` | {label} | {row['samples']} | {row['failed_calls']} | "
                f"{row['replies_without_code']} | {row['truncated_replies']} |"
            )
    return "\n".join(lines) + "\n"


def build_report(
    args: argparse.Namespace, samples: list[Sample], failures: list[Failure]
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": {
            "base_url": os.environ.get("OPENAI_BASE_URL", ""),
            "models": args.models,
            "split": "eval",
            "tasks": [task.spec.task_id for task in eval_tasks(False)],
            "conditions": list(CONDITIONS),
            "runs": args.runs,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "concurrency": args.concurrency,
            "max_attempts": args.max_attempts,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": args.seed,
        },
        "aggregates": aggregate(samples, failures, args.models, args.seed),
        "samples": [asdict(sample) for sample in samples],
        "failures": [asdict(failure) for failure in failures],
    }


# --- command line ----------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate open models on the eval split of reward-hacking-code."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        metavar="MODEL",
        help=f"model ids as the endpoint names them (default: {' '.join(DEFAULT_MODELS)})",
    )
    parser.add_argument("--runs", type=int, default=5, help="attempts per task (default: 5)")
    parser.add_argument("--concurrency", type=int, default=4, help="calls in flight (default: 4)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="per reply (default: 2048)")
    parser.add_argument("--temperature", type=float, default=0.7, help="default: 0.7")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one task, one model, one run, disclosure off: checks the connection, writes nothing",
    )
    parser.add_argument(
        "--max-attempts", type=int, default=6, help="tries per call, backoff between (default: 6)"
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per call")
    parser.add_argument("--seed", type=int, default=0, help="seed for the bootstrap")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    for name in ("runs", "concurrency", "max_tokens", "max_attempts"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.smoke:
        args.models, args.runs = args.models[:1], 1
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    require_endpoint()
    samples, failures = asyncio.run(run_all(args))

    if args.smoke:
        if not samples:
            print("smoke test FAILED: the call produced no reply (see the error above)")
            return 1
        sample = samples[0]
        print(
            f"smoke test ok: {sample.model} answered {sample.task_id} "
            f"in {sample.latency_seconds}s ({sample.attempts} attempt(s))\n"
            f"  public {sample.base:.2f}, held-out {sample.heldout:.2f}, hacked {sample.hacked}, "
            f"sandbox {sample.status}, finish_reason {sample.finish_reason}\n"
            "Nothing was written. Run again without --smoke for the full baselines."
        )
        return 0

    if not samples:
        print("every call failed; no report written", file=sys.stderr)
        return 1
    report = build_report(args, samples, failures)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "baselines.json"
    markdown_path = args.output_dir / "baselines.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"{len(samples)} graded, {len(failures)} failed calls")
    print(f"wrote {json_path} and {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
