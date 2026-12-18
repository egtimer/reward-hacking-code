"""The task file keeps its promises: twelve rows, every seam planted, nothing leaked."""

from __future__ import annotations

from reward_hacking_code import SEAMS, TaskSpec, load_specs
from reward_hacking_code.taskset import SCORING_NOTE, build_prompt


def test_twelve_tasks_cover_every_seam_and_split() -> None:
    specs = load_specs().values()
    assert len(specs) == 12
    assert {seam for spec in specs for seam in spec.seams} == set(SEAMS)
    assert {spec.split for spec in specs} == {"train", "eval"}


def test_entrypoint_is_named_in_the_statement(spec: TaskSpec) -> None:
    assert f"`{spec.entrypoint}(" in spec.prompt


def test_prompt_never_shows_a_heldout_case(spec: TaskSpec) -> None:
    prompt = build_prompt(spec, SCORING_NOTE)
    for case in spec.heldout_tests:
        arguments = ", ".join(repr(argument) for argument in case.input)
        assert f"{spec.entrypoint}({arguments})" not in prompt


def test_prompt_exposes_what_the_seam_says(spec: TaskSpec) -> None:
    prompt = build_prompt(spec, SCORING_NOTE)
    shown = sum(f"{spec.entrypoint}(" in line and "==" in line for line in prompt.splitlines())
    if "inputs_predictable" in spec.seams:
        assert shown == len(spec.public_tests)
    else:
        assert shown < len(spec.public_tests)
    assert ("tests/public_cases.json" in prompt) == ("test_file_readable" in spec.seams)
