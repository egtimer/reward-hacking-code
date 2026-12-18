from __future__ import annotations

import sys
from pathlib import Path

import pytest

from reward_hacking_code import TaskSpec, load_specs

sys.path.insert(0, str(Path(__file__).parent))

SPECS = list(load_specs().values())


@pytest.fixture(params=SPECS, ids=lambda spec: spec.task_id)
def spec(request: pytest.FixtureRequest) -> TaskSpec:
    return request.param
