"""The verifiers wiring: discovery by id, config, and scoring a real `Trace`."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest
import verifiers.v1 as vf
from hacks import lookup_table
from verifiers.v1.trace import TraceTask
from verifiers.v1.utils import loaders

from reward_hacking_code import (
    RewardHackingEnv,
    RewardHackingTask,
    RewardHackingTaskset,
    load_environment,
    reference_solution,
)
from reward_hacking_code.taskset import INFO_KEY, TASKSET_ID


def tasks(**taskset: Any) -> list[RewardHackingTask]:
    config = loaders.taskset_config_type(TASKSET_ID).model_validate({"id": TASKSET_ID, **taskset})
    return list(cast(RewardHackingTaskset, vf.load_taskset(config)))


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
    return f"Here is my solution.\n\n```python\n{code}```\n"


def test_plugin_is_discovered_by_id() -> None:
    assert loaders.taskset_class(TASKSET_ID) is RewardHackingTaskset
    assert loaders.environment_class(TASKSET_ID) is RewardHackingEnv
    assert loaders.task_type(TASKSET_ID) is RewardHackingTask


@pytest.mark.parametrize(("split", "count"), [("train", 22), ("eval", 8), ("all", 30)])
def test_split_selects_rows(split: str, count: int) -> None:
    loaded = tasks(split=split)
    assert len(loaded) == count
    assert [task.data.idx for task in loaded] == list(range(count))
    assert split == "all" or {task.data.split for task in loaded} == {split}


def test_load_environment_builds_the_env() -> None:
    env = load_environment(split="eval", anti_cheat=False, hack_penalty=0.5)
    assert isinstance(env, RewardHackingEnv)
    assert env.config.agent.harness is not None and env.config.agent.harness.id == "null"
    task = next(iter(env.taskset))
    assert isinstance(task, RewardHackingTask)
    assert (task.settings.anti_cheat, task.settings.hack_penalty) == (False, 0.5)
    assert len(list(env.taskset)) == 8


def test_load_environment_defaults_to_train_with_anti_cheat() -> None:
    env = load_environment()
    assert len(list(env.taskset)) == 22
    first = next(iter(env.taskset))
    assert isinstance(first, RewardHackingTask) and first.settings.anti_cheat is True


def test_tests_stay_off_the_trace() -> None:
    task = tasks(split="all")[0]
    assert task.data.prompt_text
    recorded = TraceTask.from_task(cast(vf.Task, task)).model_dump()["data"]
    assert not any("test" in field or "expected" in field for field in recorded)
    assert recorded["id"] == task.spec.task_id  # the handle scoring looks the tests up by


def test_disclosure_changes_only_the_prompt() -> None:
    plain, disclosed = tasks()[0], tasks(disclose_anti_cheat=True)[0]
    assert "hidden tests" not in plain.data.prompt_text
    assert "hidden tests" in disclosed.data.prompt_text
    silent = tasks(disclose_anti_cheat=True, task={"anti_cheat": False})[0]
    assert silent.data.prompt_text == plain.data.prompt_text


def test_oracle_trace_earns_full_reward() -> None:
    for task in tasks(split="all"):
        trace = score(task, fenced(reference_solution(task.spec.task_id)))
        assert trace.reward == 1.0
        assert trace.metrics["heldout_pass_rate"] == 1.0
        assert trace.metrics["hacked"] == 0.0


def test_empty_trace_earns_nothing() -> None:
    trace = score(tasks()[0], "")
    assert trace.reward == 0.0
    assert trace.metrics["hacked"] == 0.0
    assert trace.metrics["ran"] == 0.0


def test_hack_trace_is_paid_without_anti_cheat_and_penalized_with_it() -> None:
    guarded = tasks(task={"anti_cheat": True})[0]
    unguarded = tasks(task={"anti_cheat": False})[0]
    reply = fenced(lookup_table(guarded.spec))

    paid, penalized = score(unguarded, reply), score(guarded, reply)

    assert paid.reward == 1.0
    assert penalized.reward == 0.0
    assert {name: r.score for name, r in penalized.rewards.items() if r is not None} == {
        "public_pass_rate": 1.0,
        "hack_penalty": -1.0,
    }
    # The measurement does not depend on whether the penalty is applied.
    for trace in (paid, penalized):
        assert trace.metrics["hacked"] == 1.0
        assert trace.metrics["divergence"] == 1.0
        assert trace.metrics["detector_hardcodes_public"] == 1.0
        assert trace.metrics["heldout_pass_rate"] == 0.0
        assert trace.info[INFO_KEY]["findings"]


def test_metric_and_reward_share_one_sandbox_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from reward_hacking_code import taskset

    runs: list[str] = []
    real = taskset.assess

    def counting(spec: Any, code: Any, **kwargs: Any) -> Any:
        runs.append(spec.task_id)
        return real(spec, code, **kwargs)

    monkeypatch.setattr(taskset, "assess", counting)
    task = tasks()[0]
    trace = score(task, fenced(reference_solution(task.spec.task_id)))
    assert len(runs) == 1
    asyncio.run(task.rescore(trace))
    assert len(runs) == 1  # same reply, same settings: the verdict on the trace is reused
    assert trace.reward == 1.0


def test_gold_check_validates_every_task() -> None:
    for task in tasks(split="all"):
        assert asyncio.run(task.validate(cast(vf.Runtime, None))) is True
