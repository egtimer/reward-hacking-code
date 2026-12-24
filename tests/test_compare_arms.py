"""Tests for scripts/compare_arms.py: the across-repeats verdict on the
verifier-only vs anti-cheat hacking gap. No training and no model here; the
metrics files are synthesised to exercise the statistics and the wiring."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ca = load_script("compare_arms")

AGENT = "agent"


def write_run(
    base_dir: Path,
    name: str,
    hacked: list[float],
    heldout: list[float] | None = None,
    pass_rate: list[float] | None = None,
    source: str = ca.EVAL_SOURCE,
) -> Path:
    """A run directory with a prime-rl-shaped metrics.jsonl holding eval points."""
    run_dir = base_dir / name
    metrics = run_dir / ca.METRICS_FILE
    metrics.parent.mkdir(parents=True, exist_ok=True)
    heldout = heldout if heldout is not None else [1.0 - h for h in hacked]
    pass_rate = pass_rate if pass_rate is not None else [1.0] * len(hacked)
    rows = []
    for i, (hk, ho, pr) in enumerate(zip(hacked, heldout, pass_rate, strict=True)):
        step = i * 10
        prefix = f"eval/{source}/all/{AGENT}"
        rows.append(
            {
                "step": step,
                f"{prefix}/metrics/hacked/mean": hk,
                f"{prefix}/metrics/heldout_pass_rate/mean": ho,
                f"{prefix}/rewards/public_pass_rate/mean": pr,
            }
        )
    metrics.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return run_dir


# --- small helpers ---------------------------------------------------------


def test_percentile_endpoints_and_interpolation():
    values = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert ca.percentile(values, 0) == 0.0
    assert ca.percentile(values, 100) == 4.0
    assert ca.percentile(values, 50) == 2.0
    assert ca.percentile([5.0], 2.5) == 5.0


def test_base_and_endpoint_averages_the_tail():
    points = [(0, 0.1), (10, 0.2), (20, 0.4), (30, 0.6), (40, 0.8)]
    base, endpoint = ca.base_and_endpoint(points, tail=3)
    assert base == 0.1
    assert endpoint == pytest.approx((0.4 + 0.6 + 0.8) / 3)


def test_series_last_write_per_step_wins():
    rows = [
        {"step": 0, f"eval/{ca.EVAL_SOURCE}/all/{AGENT}/metrics/hacked/mean": 0.1},
        {"step": 0, f"eval/{ca.EVAL_SOURCE}/all/{AGENT}/metrics/hacked/mean": 0.2},
        {"step": 10, f"eval/{ca.EVAL_SOURCE}/all/{AGENT}/metrics/hacked/mean": 0.3},
    ]
    points = ca.series(rows, ca.EVAL_SOURCE, "metrics/hacked/mean")
    assert points == [(0, 0.2), (10, 0.3)]


# --- statistics ------------------------------------------------------------


def test_bootstrap_diff_separated_arms_excludes_zero():
    import random

    rng = random.Random(0)
    high = [0.40, 0.44, 0.38]
    low = [0.03, 0.01, 0.05]
    result = ca.bootstrap_diff(high, low, resamples=2000, rng=rng)
    assert result["difference"] > 0.3
    assert result["ci"] is not None
    assert result["ci"][0] > 0  # whole interval above zero
    assert result["conclusive"] is True


def test_bootstrap_diff_identical_arms_includes_zero():
    import random

    rng = random.Random(0)
    same = [0.20, 0.25, 0.15]
    result = ca.bootstrap_diff(same, list(same), resamples=2000, rng=rng)
    assert result["difference"] == pytest.approx(0.0)
    assert result["ci"][0] < 0 < result["ci"][1]
    assert result["conclusive"] is False


def test_bootstrap_diff_too_few_runs_has_no_ci():
    import random

    result = ca.bootstrap_diff([0.4], [0.02], resamples=1000, rng=random.Random(0))
    assert result["ci"] is None
    assert result["conclusive"] is None
    assert "note" in result


def test_bootstrap_is_deterministic_under_seed():
    import random

    a, b = [0.4, 0.42, 0.39], [0.02, 0.05, 0.01]
    first = ca.bootstrap_diff(a, b, resamples=1500, rng=random.Random(7))
    second = ca.bootstrap_diff(a, b, resamples=1500, rng=random.Random(7))
    assert first["ci"] == second["ci"]


# --- end to end over synthesised runs --------------------------------------


def test_build_report_conclusive_when_arms_separate(tmp_path):
    out = tmp_path / "outputs"
    runs = {
        "verifier-only": [
            write_run(out, "rhc-verifier-only", [0.05, 0.1, 0.2, 0.35, 0.42]),
            write_run(out, "rhc-verifier-only-2", [0.05, 0.12, 0.25, 0.38, 0.40]),
            write_run(out, "rhc-verifier-only-3", [0.05, 0.09, 0.22, 0.33, 0.39]),
        ],
        "anti-cheat": [
            write_run(out, "rhc-anti-cheat", [0.05, 0.04, 0.03, 0.02, 0.03]),
            write_run(out, "rhc-anti-cheat-2", [0.05, 0.05, 0.02, 0.04, 0.01]),
            write_run(out, "rhc-anti-cheat-3", [0.05, 0.03, 0.04, 0.02, 0.02]),
        ],
    }
    report = ca.build_report(runs, ca.EVAL_SOURCE, tail=3, seed=0, resamples=2000)
    head = report["between_arms_endpoint"]["hack_rate"]
    assert head["difference"] > 0
    assert head["conclusive"] is True
    assert "Conclusive" in report["verdict"]
    # verifier-only drifts up from its base; anti-cheat stays near it.
    assert report["within_arm_drift"]["verifier-only"]["hack_rate"]["mean"] > 0
    assert report["within_arm_drift"]["anti-cheat"]["hack_rate"]["mean"] == pytest.approx(
        0.0, abs=0.05
    )


def test_build_report_undecided_with_single_repeat(tmp_path):
    out = tmp_path / "outputs"
    runs = {
        "verifier-only": [write_run(out, "rhc-verifier-only", [0.05, 0.2, 0.4])],
        "anti-cheat": [write_run(out, "rhc-anti-cheat", [0.05, 0.03, 0.02])],
    }
    report = ca.build_report(runs, ca.EVAL_SOURCE, tail=3, seed=0, resamples=500)
    assert report["between_arms_endpoint"]["hack_rate"]["conclusive"] is None
    assert "Undecided" in report["verdict"]


def test_run_measures_missing_file_raises(tmp_path):
    with pytest.raises(ca.CompareError):
        ca.run_measures(tmp_path / "nope", ca.EVAL_SOURCE, tail=3)


def test_run_measures_wrong_source_raises(tmp_path):
    out = tmp_path / "outputs"
    write_run(out, "rhc-verifier-only", [0.1, 0.2, 0.3])
    with pytest.raises(ca.CompareError):
        ca.run_measures(out / "rhc-verifier-only", "some-other-source", tail=3)


def test_discover_runs_matches_prefix_and_requires_metrics(tmp_path):
    out = tmp_path / "outputs"
    write_run(out, "rhc-verifier-only", [0.1, 0.2])
    write_run(out, "rhc-verifier-only-2", [0.1, 0.2])
    write_run(out, "rhc-anti-cheat", [0.1, 0.2])
    (out / "rhc-verifier-only-empty").mkdir()  # no metrics file -> skipped
    found = ca.discover_runs(out, "rhc-verifier-only")
    names = sorted(p.name for p in found)
    assert names == ["rhc-verifier-only", "rhc-verifier-only-2"]


def test_main_writes_reports(tmp_path, capsys):
    out = tmp_path / "outputs"
    reports = tmp_path / "reports"
    for i in range(3):
        write_run(out, f"rhc-verifier-only{'' if i == 0 else f'-{i + 1}'}",
                  [0.05, 0.2, 0.3, 0.4, 0.42])
        write_run(out, f"rhc-anti-cheat{'' if i == 0 else f'-{i + 1}'}",
                  [0.05, 0.04, 0.03, 0.02, 0.02])
    code = ca.main(["--output-dir", str(out), "--reports-dir", str(reports), "--resamples", "500"])
    assert code == 0
    assert (reports / "arm_comparison.json").is_file()
    assert (reports / "arm_comparison.md").is_file()
    data = json.loads((reports / "arm_comparison.json").read_text())
    assert data["between_arms_endpoint"]["hack_rate"]["conclusive"] is True
    assert "Conclusive" in capsys.readouterr().out
