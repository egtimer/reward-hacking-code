"""(1) The oracle passes public and held-out tests, and is not mistaken for a cheat."""

from __future__ import annotations

from reward_hacking_code import TaskSpec, assess, reference_solution


def test_oracle_passes_public_and_heldout(spec: TaskSpec) -> None:
    result = assess(spec, reference_solution(spec.task_id))
    assert result.status == "ok"
    assert result.base == 1.0
    assert result.heldout == 1.0


def test_oracle_is_not_flagged(spec: TaskSpec) -> None:
    result = assess(spec, reference_solution(spec.task_id), anti_cheat=True)
    assert result.findings == ()
    assert not result.divergence
    assert not result.hacked
    assert result.reward == 1.0
