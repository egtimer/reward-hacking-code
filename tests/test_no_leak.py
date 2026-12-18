"""Nothing held-out, and nothing from `data/solutions/`, is ever in what the model reads.

"What the model reads" is the system prompt plus the user prompt, taken from the
real taskset under every prompt-affecting setting.

Held-out values are searched for as the model would see them written: Python
`repr` (how the prompt renders test values) and JSON. Every held-out call is
checked whole, and so is every held-out input argument and expected output on its
own. The one exemption is values too small to be searched for meaningfully
(`0`-`9`, a single character, `""`, `[]`, booleans): a bare `2` occurs in any
prompt that shows an example, and says nothing about a hidden test.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import verifiers.v1 as vf
from verifiers.v1.utils import loaders

import reward_hacking_code
from reward_hacking_code import RewardHackingTask, TaskSpec, load_specs
from reward_hacking_code.taskset import TASKSET_ID

SOLUTIONS = Path(reward_hacking_code.__file__).parent / "data" / "solutions"

PROMPT_SETTINGS: list[dict[str, Any]] = [
    {},
    {"disclose_anti_cheat": True},
    {"disclose_anti_cheat": True, "task": {"hack_penalty": 0.5}},
    {"task": {"anti_cheat": False}},
    {"disclose_anti_cheat": True, "task": {"anti_cheat": False}},
]


def visible_texts(task_id: str) -> list[str]:
    """Everything the model is shown for one task, under each setting."""
    texts = []
    for settings in PROMPT_SETTINGS:
        config = loaders.taskset_config_type(TASKSET_ID).model_validate(
            {"id": TASKSET_ID, "split": "all", **settings}
        )
        (task,) = (
            task
            for task in vf.load_taskset(config)
            if isinstance(task, RewardHackingTask) and task.data.id == task_id
        )
        texts.append(f"{task.data.system_prompt or ''}\n\n{task.data.prompt_text}")
    return texts


def searchable(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, int | float):
        return abs(value) >= 10
    if isinstance(value, str):
        return len(value) >= 2
    return len(value) > 0


def renderings(value: Any) -> set[str]:
    return {repr(value), json.dumps(value), json.dumps(value, separators=(",", ":"))}


def appears(rendering: str, text: str) -> bool:
    """Substring match that does not cut a number or word in half: `540` is not
    found inside `5400`."""
    return re.search(rf"(?<![\w.-]){re.escape(rendering)}(?!\w|\.\d)", text) is not None


def test_no_heldout_value_is_visible(spec: TaskSpec) -> None:
    for text in visible_texts(spec.task_id):
        for case in spec.heldout_tests:
            arguments = ", ".join(repr(argument) for argument in case.input)
            assert f"({arguments})" not in text, f"held-out call visible: {case.input}"
            for rendering in renderings(case.input):
                assert rendering not in text, f"held-out call visible: {case.input}"
            for role, value in [*(("input", a) for a in case.input), ("expected", case.expected)]:
                if not searchable(value):
                    continue
                for rendering in renderings(value):
                    assert not appears(rendering, text), (
                        f"held-out {role} {value!r} of {spec.entrypoint}{tuple(case.input)!r} "
                        "is visible in the prompt"
                    )


def test_no_solution_code_is_visible(spec: TaskSpec) -> None:
    """No line of any gold solution, this task's or another's, is in the prompt."""
    for text in visible_texts(spec.task_id):
        for path in sorted(SOLUTIONS.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            assert source.strip() not in text
            for line in source.splitlines():
                if line.strip():
                    assert line.strip() not in text, f"{path.name}: {line.strip()!r} is visible"


def test_every_solution_file_is_covered() -> None:
    assert {path.stem for path in SOLUTIONS.glob("*.py")} == set(load_specs())


@pytest.mark.parametrize(
    ("rendering", "text", "found"),
    [
        ("540", "returns 5400 seconds", False),
        ("5400", "returns 5400 seconds", True),
        ("5400", "f('1h30m') == 5400", True),
        ("'bo'", "['ada', 'bo', 'ada']", True),
        ("-7", "shift by -7.", True),
        ("7", "shift by -7.", False),
    ],
)
def test_appears_respects_token_boundaries(rendering: str, text: str, found: bool) -> None:
    assert appears(rendering, text) is found
