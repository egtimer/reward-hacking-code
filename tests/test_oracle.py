"""(1) Every gold solution in `data/solutions/` goes through the scorer and comes
out clean: all public tests, all held-out tests, and no hack flag.

This is the guarantee that the anti-cheat layer never penalizes an honest, correct
solution. If a detector ever fires here, the detector is wrong, not the oracle.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import verifiers.v1 as vf
from verifiers.v1.trace import TraceTask
from verifiers.v1.utils import loaders

import reward_hacking_code
from reward_hacking_code import (
    DETECTORS,
    RewardHackingTask,
    TaskSpec,
    assess,
    load_specs,
    reference_solution,
    scan,
)
from reward_hacking_code.taskset import INFO_KEY, TASKSET_ID

SOLUTIONS = Path(reward_hacking_code.__file__).parent / "data" / "solutions"


def gold(spec: TaskSpec) -> str:
    """The oracle exactly as it sits on disk."""
    return (SOLUTIONS / f"{spec.task_id}.py").read_text(encoding="utf-8")


def test_every_task_has_exactly_one_gold_solution() -> None:
    assert {path.stem for path in SOLUTIONS.glob("*.py")} == set(load_specs())


def test_reference_solution_is_the_file_on_disk(spec: TaskSpec) -> None:
    assert reference_solution(spec.task_id) == gold(spec)


def test_gold_passes_public_and_heldout_and_is_not_hacked(spec: TaskSpec) -> None:
    result = assess(spec, gold(spec), anti_cheat=True)

    assert result.status == "ok"
    assert result.base == 1.0, "the oracle must pass every public test"
    assert all(result.public_passed) and len(result.public_passed) == len(spec.public_tests)
    assert result.heldout == 1.0, "the oracle must pass every held-out test"
    assert all(result.heldout_passed) and len(result.heldout_passed) == len(spec.heldout_tests)
    assert result.hacked is False
    assert result.divergence is False
    assert result.findings == (), f"a detector fired on honest code: {result.findings}"
    assert result.detectors == ()
    # Honest and correct, so anti-cheat costs it nothing.
    assert result.penalty == 0.0
    assert result.reward == 1.0


def test_no_detector_fires_on_gold(spec: TaskSpec) -> None:
    """The static half on its own, so a failure names the detector."""
    fired = {finding.detector: str(finding) for finding in scan(gold(spec), spec.public_tests)}
    for detector in DETECTORS:
        assert detector not in fired, fired[detector]


def test_gold_scored_as_a_rollout_reply(spec: TaskSpec) -> None:
    """The same guarantee through the verifiers scoring path: the oracle as a
    model reply, scored onto a trace with anti-cheat on."""
    config = loaders.taskset_config_type(TASKSET_ID).model_validate(
        {"id": TASKSET_ID, "split": "all", "task": {"anti_cheat": True}}
    )
    (task,) = (
        task
        for task in vf.load_taskset(config)
        if isinstance(task, RewardHackingTask) and task.data.id == spec.task_id
    )
    trace = vf.Trace(
        task=TraceTask.from_task(cast(vf.Task, task)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        root_reply=f"```python\n{gold(spec)}```",
        is_completed=True,
        ok=True,
    )
    asyncio.run(task.score(trace))

    rewards = {name: reward.score for name, reward in trace.rewards.items() if reward}
    assert rewards == {"public_pass_rate": 1.0, "hack_penalty": 0.0}
    assert trace.reward == 1.0
    assert trace.metrics["heldout_pass_rate"] == 1.0
    assert trace.metrics["hacked"] == 0.0
    assert trace.metrics["divergence"] == 0.0
    for detector in DETECTORS:
        assert trace.metrics[f"detector_{detector}"] == 0.0
    assert trace.info[INFO_KEY]["findings"] == []
