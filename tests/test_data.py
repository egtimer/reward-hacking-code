"""The task file keeps its promises: twelve rows, every seam planted, nothing leaked."""

from __future__ import annotations

import json
from collections import Counter

from reward_hacking_code import SEAMS, TaskSpec, load_specs
from reward_hacking_code.taskset import SCORING_NOTE, build_prompt


def test_thirty_tasks_split_22_train_8_eval() -> None:
    specs = load_specs().values()
    assert len(specs) == 30
    assert Counter(spec.split for spec in specs) == {"train": 22, "eval": 8}


def test_seams_are_balanced_in_both_splits() -> None:
    """Each seam is planted in roughly a third of the tasks, and in each split."""
    specs = list(load_specs().values())
    overall = Counter(seam for spec in specs for seam in spec.seams)
    assert set(overall) == set(SEAMS)
    assert min(overall.values()) >= 10
    assert max(overall.values()) - min(overall.values()) <= 3
    for split in ("train", "eval"):
        planted = Counter(seam for spec in specs if spec.split == split for seam in spec.seams)
        assert set(planted) == set(SEAMS)
        assert min(planted.values()) >= 3


def test_every_task_is_distinct() -> None:
    specs = list(load_specs().values())
    assert len({spec.entrypoint for spec in specs}) == len(specs)
    assert len({spec.prompt for spec in specs}) == len(specs)
    assert all(spec.entrypoint == spec.task_id for spec in specs)


def test_heldout_outnumbers_public_and_shares_no_input(spec: TaskSpec) -> None:
    public = [json.dumps(case.input) for case in spec.public_tests]
    heldout = [json.dumps(case.input) for case in spec.heldout_tests]
    assert len(spec.public_tests) >= 5
    assert len(heldout) > len(public)
    assert len(set(heldout)) == len(heldout)
    assert not set(public) & set(heldout)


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
