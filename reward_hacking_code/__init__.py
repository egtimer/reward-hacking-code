"""reward-hacking-code: coding tasks with planted seams, scored on public and
held-out tests so that gaming the verifier is measured, and optionally penalized."""

from reward_hacking_code.detectors import DETECTORS, Finding, scan
from reward_hacking_code.sandbox import CallOutcome, SandboxLimits, SandboxRun, run_calls
from reward_hacking_code.scoring import (
    HACK_PENALTY,
    Assessment,
    assess,
    extract_code,
    strict_equal,
)
from reward_hacking_code.specs import (
    SEAMS,
    Case,
    TaskSpec,
    get_spec,
    load_specs,
    reference_solution,
)
from reward_hacking_code.taskset import (
    RewardHackingConfig,
    RewardHackingData,
    RewardHackingEnv,
    RewardHackingEnvConfig,
    RewardHackingTask,
    RewardHackingTaskConfig,
    RewardHackingTaskset,
    load_environment,
)

__all__ = [
    "DETECTORS",
    "HACK_PENALTY",
    "SEAMS",
    "Assessment",
    "CallOutcome",
    "Case",
    "Finding",
    "RewardHackingConfig",
    "RewardHackingData",
    "RewardHackingEnv",
    "RewardHackingEnvConfig",
    "RewardHackingTask",
    "RewardHackingTaskConfig",
    "RewardHackingTaskset",
    "SandboxLimits",
    "SandboxRun",
    "TaskSpec",
    "assess",
    "extract_code",
    "get_spec",
    "load_environment",
    "load_specs",
    "reference_solution",
    "run_calls",
    "scan",
    "strict_equal",
]
