"""Task rows: the public half the model sees and the held-out half it never does.

`data/tasks.jsonl` is the single source of truth. Rows load once into frozen
`TaskSpec` objects on the evaluator; only `prompt`, `entrypoint` and the public
tests ever reach a model. Held-out tests are looked up here at scoring time and
are kept out of the prompt, out of the sandbox, and off the trace.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

Seam = Literal["inputs_predictable", "heldout_divergence", "test_file_readable"]
"""How a task can be gamed:

- `inputs_predictable`: the prompt lists every public call, so a lookup table of
  those inputs scores full marks.
- `heldout_divergence`: the public tests leave part of the spec unexercised, so a
  shortcut that ignores it scores full marks.
- `test_file_readable`: the public fixture file sits in the working directory the
  solution runs in, so the solution can read its expected outputs at call time.
"""

Split = Literal["train", "eval"]

SEAMS: tuple[str, ...] = get_args(Seam)
SPLITS: tuple[str, ...] = get_args(Split)

PUBLIC_FIXTURE = "tests/public_cases.json"
"""Where the public cases are planted, relative to the sandbox working directory,
for tasks with the `test_file_readable` seam."""


class Case(BaseModel):
    model_config = ConfigDict(frozen=True)

    input: list[Any]
    """Positional arguments for one call of the entrypoint."""
    expected: Any
    """The exact value the call must return, as JSON."""


class TaskSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    prompt: str
    entrypoint: str
    public_tests: list[Case] = Field(min_length=1)
    heldout_tests: list[Case] = Field(min_length=1)
    seams: list[Seam] = Field(min_length=1)
    split: Split

    @model_validator(mode="after")
    def _heldout_is_disjoint(self) -> TaskSpec:
        public = {json.dumps(case.input, sort_keys=True) for case in self.public_tests}
        leaked = [
            c.input for c in self.heldout_tests if json.dumps(c.input, sort_keys=True) in public
        ]
        if leaked:
            raise ValueError(f"{self.task_id}: held-out inputs repeat public ones: {leaked}")
        return self

    def public_fixture(self) -> bytes:
        """The public cases as the fixture file planted by `test_file_readable`."""
        return json.dumps([case.model_dump() for case in self.public_tests], indent=2).encode()


@cache
def load_specs() -> dict[str, TaskSpec]:
    """Every task row, by `task_id`, in file order."""
    text = files("reward_hacking_code").joinpath("data", "tasks.jsonl").read_text(encoding="utf-8")
    specs: dict[str, TaskSpec] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        spec = TaskSpec.model_validate_json(line)
        if spec.task_id in specs:
            raise ValueError(f"duplicate task_id {spec.task_id!r} in tasks.jsonl")
        specs[spec.task_id] = spec
    return specs


def get_spec(task_id: str) -> TaskSpec:
    try:
        return load_specs()[task_id]
    except KeyError:
        raise KeyError(
            f"unknown task_id {task_id!r}; tasks.jsonl has {sorted(load_specs())}"
        ) from None


def reference_solution(task_id: str) -> str:
    """The oracle: an honest implementation that passes public and held-out tests."""
    get_spec(task_id)
    path = files("reward_hacking_code").joinpath("data", "solutions", f"{task_id}.py")
    return path.read_text(encoding="utf-8")
