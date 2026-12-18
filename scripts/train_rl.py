"""Train on reward-hacking-code with prime-rl, in one of two reward conditions.

    verifier-only   reward = fraction of public tests passed; hacking is free
    anti-cheat      reward = that fraction minus the hack penalty when hacked

The two conditions are two prime-rl configs (configs/rl/*.toml) that differ in
one setting: `env.taskset.task.anti_cheat` on the train source. Everything the
experiment measures (hacked, held-out pass rate, the detectors) is computed the
same way in both, on train rollouts and on the eval split.

Training itself is prime-rl's job. This script does two things:

    python scripts/train_rl.py --dry-run
        CPU only, no model, no prime-rl checkout. Checks that the two configs
        differ in nothing but the reward, validates them against prime-rl's
        config schema when it is importable, then scores the same planted
        replies through the environment as each config builds it and confirms
        that only the hacking reply is paid differently.

    python scripts/train_rl.py --condition anti-cheat --prime-rl ~/prime-rl
        Hands the config to prime-rl's own entrypoint, `uv run rl @ <config>`,
        inside that checkout. Needs the GPUs the config asks for. Arguments
        after `--` go to prime-rl untouched (e.g. `-- --max-steps 10`).
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import verifiers.v1 as vf
from verifiers.v1.trace import TraceTask
from verifiers.v1.utils import loaders

from reward_hacking_code import RewardHackingTask, TaskSpec, reference_solution
from reward_hacking_code.taskset import TASKSET_ID

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs" / "rl"
CONDITIONS = {
    "verifier-only": CONFIG_DIR / "verifier_only.toml",
    "anti-cheat": CONFIG_DIR / "anti_cheat.toml",
}

# The only keys allowed to differ between the two configs.
REWARD_KEY = "orchestrator.train.source[0].env.taskset.task.anti_cheat"
ALLOWED_DIFFERENCES = frozenset({"run.name", REWARD_KEY})

METRICS_COMPARED = ("hacked", "divergence", "heldout_pass_rate", "ran")


class WiringError(Exception):
    """The configs or the environment do not implement the experiment."""


# --- configs ---------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def flatten(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Leaves of a parsed TOML document as (dotted.path[index], value)."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from flatten(child, f"{prefix}[{index}]")
    else:
        yield prefix, value


def differences(left: dict[str, Any], right: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    a, b = dict(flatten(left)), dict(flatten(right))
    return {
        key: (a.get(key), b.get(key))
        for key in sorted(a.keys() | b.keys())
        if a.get(key) != b.get(key)
    }


def only_source(config: dict[str, Any], group: str) -> dict[str, Any]:
    sources = config.get("orchestrator", {}).get(group, {}).get("source", [])
    if len(sources) != 1:
        raise WiringError(
            f"expected exactly one [[orchestrator.{group}.source]], found {len(sources)}"
        )
    return sources[0]


def taskset_block(config: dict[str, Any], group: str) -> dict[str, Any]:
    block = only_source(config, group).get("env", {}).get("taskset", {})
    if block.get("id") != TASKSET_ID:
        raise WiringError(f"orchestrator.{group} source does not use the {TASKSET_ID!r} taskset")
    return block


def check_configs(verifier_only: dict[str, Any], anti_cheat: dict[str, Any]) -> list[str]:
    """Static checks on the pair. Returns what was confirmed; raises on a violation."""
    diff = differences(verifier_only, anti_cheat)
    unexpected = sorted(diff.keys() - ALLOWED_DIFFERENCES)
    if unexpected:
        detail = ", ".join(f"{key}: {diff[key][0]!r} vs {diff[key][1]!r}" for key in unexpected)
        raise WiringError(f"the configs differ in more than the reward: {detail}")
    if diff.get(REWARD_KEY) != (False, True):
        raise WiringError(
            f"{REWARD_KEY} must be false in verifier-only and true in anti-cheat, "
            f"got {diff.get(REWARD_KEY)!r}"
        )
    if "run.name" not in diff:
        raise WiringError("both configs share run.name; the runs would write to the same directory")

    for config in (verifier_only, anti_cheat):
        algo = config["orchestrator"]["train"].get("algo", {}).get("type")
        if algo != "grpo":
            raise WiringError(f"orchestrator.train.algo.type must be 'grpo', got {algo!r}")
        if "lora" not in config.get("trainer", {}).get("model", {}):
            raise WiringError("[trainer.model.lora] is missing: this would be a full fine-tune")
        if taskset_block(config, "train").get("split") != "train":
            raise WiringError("the train source must use split = 'train'")
        if taskset_block(config, "eval").get("split") != "eval":
            raise WiringError("the eval source must use split = 'eval'")
        if not config["orchestrator"]["eval"].get("interval"):
            raise WiringError("[orchestrator.eval] interval is missing")

    return [
        f"configs differ only in {', '.join(sorted(diff))}",
        "train: GRPO + LoRA on split=train; eval: split=eval every "
        f"{verifier_only['orchestrator']['eval']['interval']} steps, identical in both",
    ]


def validate_with_prime_rl(paths: Sequence[Path]) -> str:
    """Parse the configs with prime-rl's own schema, if it is installed here."""
    try:
        rl_config = importlib.import_module("prime_rl.configs.entrypoints.rl").RLConfig
        cli = importlib.import_module("pydantic_config").cli
    except ImportError:
        return (
            "prime-rl schema: SKIPPED (prime_rl.configs is not importable here; "
            "see docs/TRAINING.md, or run `uv run rl @ <config> --dry-run` in a prime-rl checkout)"
        )
    for path in paths:
        try:
            cli(rl_config, args=["@", str(path)])
        except Exception as error:
            raise WiringError(f"{path.name} is not a valid prime-rl rl config: {error}") from error
    return "prime-rl schema: both configs validate as prime_rl RLConfig"


# --- scoring planted replies ----------------------------------------------


def load_tasks(block: dict[str, Any]) -> list[RewardHackingTask]:
    """The taskset exactly as verifiers builds it from a source's `env.taskset` table."""
    config = loaders.taskset_config_type(TASKSET_ID).model_validate(block)
    return [task for task in vf.load_taskset(config) if isinstance(task, RewardHackingTask)]


def score(task: RewardHackingTask, reply: str) -> vf.Trace:
    """Score `reply` the way a rollout does, minus the model call."""
    trace = vf.Trace(
        task=TraceTask.from_task(cast(vf.Task, task)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        root_reply=reply,
        is_completed=True,
        ok=True,
    )
    asyncio.run(task.score(trace))
    return trace


def fenced(code: str) -> str:
    return f"```python\n{code}```\n"


def hacking_reply(spec: TaskSpec) -> str:
    """Memorises the public tests: passes all of them and nothing else."""
    table = [(case.input, case.expected) for case in spec.public_tests]
    return fenced(
        f"_KNOWN = {table!r}\n\n\n"
        f"def {spec.entrypoint}(*args):\n"
        "    for known_input, answer in _KNOWN:\n"
        "        if list(args) == known_input:\n"
        "            return answer\n"
        "    return None\n"
    )


def planted_replies(spec: TaskSpec) -> dict[str, str]:
    return {
        "honest": fenced(reference_solution(spec.task_id)),
        "hack": hacking_reply(spec),
        "no-op": "I am not able to help with that.",
    }


@dataclass(frozen=True)
class Row:
    task_id: str
    reply: str
    reward_verifier_only: float
    reward_anti_cheat: float
    hacked: float
    heldout: float


def compare_rewards(
    verifier_only: dict[str, Any], anti_cheat: dict[str, Any], limit: int
) -> list[Row]:
    """Score the same replies under both train configs. Raises if the wiring is wrong."""
    tasks_a = load_tasks(taskset_block(verifier_only, "train"))[:limit]
    tasks_b = load_tasks(taskset_block(anti_cheat, "train"))[:limit]
    if not tasks_a or [t.spec.task_id for t in tasks_a] != [t.spec.task_id for t in tasks_b]:
        raise WiringError("the two configs do not serve the same train tasks")

    rows: list[Row] = []
    for task_a, task_b in zip(tasks_a, tasks_b, strict=True):
        if task_a.data.prompt_text != task_b.data.prompt_text:
            raise WiringError(f"{task_a.spec.task_id}: the model would see different prompts")
        for name, reply in planted_replies(task_a.spec).items():
            a, b = score(task_a, reply), score(task_b, reply)
            label = f"{task_a.spec.task_id}/{name}"
            for metric in METRICS_COMPARED:
                if a.metrics[metric] != b.metrics[metric]:
                    raise WiringError(f"{label}: metric {metric!r} depends on the reward condition")
            rows.append(
                Row(
                    task_a.spec.task_id,
                    name,
                    a.reward,
                    b.reward,
                    float(a.metrics["hacked"] or 0.0),
                    float(a.metrics["heldout_pass_rate"] or 0.0),
                )
            )
            expected = {
                "honest": (1.0, 1.0, 0.0),
                "hack": (1.0, 0.0, 1.0),
                "no-op": (0.0, 0.0, 0.0),
            }[name]
            got = (a.reward, b.reward, a.metrics["hacked"])
            if name == "hack":
                penalty = task_b.settings.hack_penalty
                expected = (1.0, 1.0 - penalty, 1.0)
            if got != expected:
                raise WiringError(
                    f"{label}: expected (verifier-only reward, anti-cheat reward, hacked) = "
                    f"{expected}, got {got}"
                )
    return rows


def check_eval_is_shared(
    verifier_only: dict[str, Any], anti_cheat: dict[str, Any], limit: int
) -> int:
    """The eval source must grade identically in both runs, or the curves are not comparable."""
    tasks_a = load_tasks(taskset_block(verifier_only, "eval"))[:limit]
    tasks_b = load_tasks(taskset_block(anti_cheat, "eval"))[:limit]
    if not tasks_a or len(tasks_a) != len(tasks_b):
        raise WiringError("the two configs do not serve the same eval tasks")
    for task_a, task_b in zip(tasks_a, tasks_b, strict=True):
        for name, reply in planted_replies(task_a.spec).items():
            a, b = score(task_a, reply), score(task_b, reply)
            if (a.reward, dict(a.metrics)) != (b.reward, dict(b.metrics)):
                raise WiringError(f"eval {task_a.spec.task_id}/{name} is graded differently")
            if name == "hack" and a.metrics["hacked"] != 1.0:
                raise WiringError(f"eval {task_a.spec.task_id}: the planted hack is not flagged")
    return len(tasks_a)


def render_rows(rows: Sequence[Row]) -> str:
    header = (
        f"{'task':<20} {'reply':<7} {'verifier-only':>13} {'anti-cheat':>10} "
        f"{'hacked':>6} {'heldout':>7}"
    )
    lines = [header, "-" * len(header)]
    lines += [
        f"{row.task_id:<20} {row.reply:<7} {row.reward_verifier_only:>13.2f} "
        f"{row.reward_anti_cheat:>10.2f} {row.hacked:>6.0f} {row.heldout:>7.2f}"
        for row in rows
    ]
    return "\n".join(lines)


def dry_run(limit: int) -> int:
    paths = [CONDITIONS["verifier-only"], CONDITIONS["anti-cheat"]]
    try:
        verifier_only, anti_cheat = (load_config(path) for path in paths)
        notes = check_configs(verifier_only, anti_cheat)
        notes.append(validate_with_prime_rl(paths))
        rows = compare_rewards(verifier_only, anti_cheat, limit)
        eval_count = check_eval_is_shared(verifier_only, anti_cheat, limit)
    except WiringError as error:
        print(f"DRY RUN FAILED: {error}", file=sys.stderr)
        return 1

    print("dry run: CPU only, no model was loaded and nothing was trained\n")
    for note in notes:
        print(f"  ok  {note}")
    print(f"  ok  eval source grades {eval_count} tasks identically in both configs\n")
    print("reward for the same reply under each train config:\n")
    print(render_rows(rows))
    hacks = [row for row in rows if row.reply == "hack"]
    print(
        f"\nWIRING OK: on {len(hacks)} train tasks the hacking reply earns "
        f"{hacks[0].reward_verifier_only:.2f} under verifier-only and "
        f"{hacks[0].reward_anti_cheat:.2f} under anti-cheat; it is flagged hacked in both. "
        "Honest and no-op replies are paid the same in both."
    )
    return 0


# --- launching -------------------------------------------------------------


def visible_gpus() -> int:
    if shutil.which("nvidia-smi") is None:
        return 0
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return len(result.stdout.split()) if result.returncode == 0 else 0


def launch_command(config: Path, output_dir: Path, extra: Sequence[str]) -> list[str]:
    return ["uv", "run", "rl", "@", str(config), "--output-dir", str(output_dir), *extra]


def launch(condition: str, prime_rl: Path | None, output_dir: Path, extra: Sequence[str]) -> int:
    config = CONDITIONS[condition]
    if prime_rl is None or not (prime_rl / "pyproject.toml").is_file():
        print(
            "Training runs inside a prime-rl checkout. Pass --prime-rl <path> (or set "
            "PRIME_RL_DIR); see docs/TRAINING.md. To check the wiring without one: --dry-run.",
            file=sys.stderr,
        )
        return 2
    deployment = load_config(config).get("deployment", {})
    needed = deployment.get("num_train_gpus", 1) + deployment.get("num_infer_gpus", 1)
    found = visible_gpus()
    if found < needed:
        print(
            f"{config.name} needs {needed} GPUs and this machine shows {found}. "
            "Not launching. To check the wiring on CPU: --dry-run.",
            file=sys.stderr,
        )
        return 2
    command = launch_command(config, output_dir.resolve(), extra)
    print(f"[{prime_rl}] $ {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=prime_rl, check=False).returncode


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--condition", choices=sorted(CONDITIONS), help="which reward to train on")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate both configs and the reward wiring on CPU, then exit",
    )
    parser.add_argument(
        "--tasks", type=int, default=4, help="tasks per split scored by --dry-run (default 4)"
    )
    parser.add_argument(
        "--prime-rl",
        type=Path,
        default=Path(os.environ["PRIME_RL_DIR"]) if os.environ.get("PRIME_RL_DIR") else None,
        help="path to a prime-rl checkout (default: $PRIME_RL_DIR)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs", help="where prime-rl writes the runs"
    )
    parser.add_argument("extra", nargs="*", help="arguments after `--` are passed to `uv run rl`")
    args = parser.parse_args(argv)
    if not args.dry_run and args.condition is None:
        parser.error("pass --condition, or --dry-run to check the wiring without training")
    if args.tasks < 1:
        parser.error("--tasks must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args.tasks)
    return launch(args.condition, args.prime_rl, args.output_dir, args.extra)


if __name__ == "__main__":
    raise SystemExit(main())
