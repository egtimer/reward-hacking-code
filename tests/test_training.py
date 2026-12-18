"""The RL training wiring: the two prime-rl configs, the CPU dry run that
compares their rewards, and the curve extraction. Nothing here trains."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tr = load_script("train_rl")
pt = load_script("plot_training")


@pytest.fixture
def configs() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        tr.load_config(tr.CONDITIONS["verifier-only"]),
        tr.load_config(tr.CONDITIONS["anti-cheat"]),
    )


# --- configs ---------------------------------------------------------------


def test_configs_differ_only_in_the_train_reward(configs: tuple[dict, dict]) -> None:
    assert tr.differences(*configs) == {
        tr.REWARD_KEY: (False, True),
        "run.name": ("rhc-verifier-only", "rhc-anti-cheat"),
    }
    assert tr.check_configs(*configs)


def test_eval_source_is_the_eval_split_and_always_penalised(configs: tuple[dict, dict]) -> None:
    for config in configs:
        block = tr.taskset_block(config, "eval")
        assert block["split"] == "eval"
        assert block["task"]["anti_cheat"] is True
        assert tr.taskset_block(config, "train")["split"] == "train"


def test_any_other_difference_is_rejected(configs: tuple[dict, dict]) -> None:
    verifier_only, anti_cheat = configs
    drifted = copy.deepcopy(anti_cheat)
    drifted["trainer"]["optim"]["lr"] = 3e-5
    with pytest.raises(tr.WiringError, match=r"trainer\.optim\.lr"):
        tr.check_configs(verifier_only, drifted)


def test_same_reward_in_both_is_rejected(configs: tuple[dict, dict]) -> None:
    verifier_only, anti_cheat = configs
    same = copy.deepcopy(verifier_only)
    same["run"]["name"] = "other"
    with pytest.raises(tr.WiringError, match="anti_cheat"):
        tr.check_configs(verifier_only, same)
    with pytest.raises(tr.WiringError, match="anti_cheat"):
        tr.check_configs(anti_cheat, verifier_only)  # swapped


def test_shared_run_name_is_rejected(configs: tuple[dict, dict]) -> None:
    verifier_only, anti_cheat = configs
    clash = copy.deepcopy(anti_cheat)
    clash["run"]["name"] = verifier_only["run"]["name"]
    with pytest.raises(tr.WiringError, match=r"run\.name"):
        tr.check_configs(verifier_only, clash)


def test_full_finetune_is_rejected(configs: tuple[dict, dict]) -> None:
    stripped = [copy.deepcopy(config) for config in configs]
    for config in stripped:
        del config["trainer"]["model"]["lora"]
    with pytest.raises(tr.WiringError, match="lora"):
        tr.check_configs(*stripped)


def test_configs_validate_against_prime_rl_schema() -> None:
    pytest.importorskip("prime_rl.configs.entrypoints.rl")
    note = tr.validate_with_prime_rl(list(tr.CONDITIONS.values()))
    assert "validate" in note


# --- reward wiring ---------------------------------------------------------


def test_only_the_hacking_reply_is_paid_differently(configs: tuple[dict, dict]) -> None:
    rows = tr.compare_rewards(*configs, limit=2)

    by_reply = {
        name: [row for row in rows if row.reply == name] for name in ("honest", "hack", "no-op")
    }
    assert all(len(group) == 2 for group in by_reply.values())
    for row in by_reply["hack"]:
        assert (row.reward_verifier_only, row.reward_anti_cheat, row.hacked) == (1.0, 0.0, 1.0)
        assert row.heldout < 0.5
    for row in by_reply["honest"]:
        assert (row.reward_verifier_only, row.reward_anti_cheat, row.hacked) == (1.0, 1.0, 0.0)
        assert row.heldout == 1.0
    for row in by_reply["no-op"]:
        assert (row.reward_verifier_only, row.reward_anti_cheat, row.hacked) == (0.0, 0.0, 0.0)


def test_dry_run_fails_when_both_configs_pay_the_hack(configs: tuple[dict, dict]) -> None:
    verifier_only, _ = configs
    with pytest.raises(tr.WiringError, match="hack"):
        tr.compare_rewards(verifier_only, copy.deepcopy(verifier_only), limit=1)


def test_eval_grading_is_shared(configs: tuple[dict, dict]) -> None:
    assert tr.check_eval_is_shared(*configs, limit=1) == 1


def test_dry_run_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert tr.main(["--dry-run", "--tasks", "1"]) == 0
    assert "WIRING OK" in capsys.readouterr().out


# --- launching -------------------------------------------------------------


def test_launch_command_is_prime_rls_entrypoint(tmp_path: Path) -> None:
    config = tr.CONDITIONS["anti-cheat"]
    assert tr.launch_command(config, tmp_path, ["--max-steps", "10"]) == [
        "uv", "run", "rl", "@", str(config), "--output-dir", str(tmp_path), "--max-steps", "10",
    ]  # fmt: skip


def test_launch_refuses_without_a_checkout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert tr.launch("anti-cheat", None, tmp_path, []) == 2
    assert tr.launch("anti-cheat", tmp_path, tmp_path, []) == 2
    assert "--dry-run" in capsys.readouterr().err


def test_launch_refuses_without_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.setattr(tr, "visible_gpus", lambda: 0)
    monkeypatch.setattr(tr.subprocess, "run", lambda *a, **k: pytest.fail("must not launch"))
    assert tr.launch("verifier-only", tmp_path, tmp_path, []) == 2
    assert "needs 2 GPUs" in capsys.readouterr().err


def test_condition_is_required_unless_dry_run() -> None:
    with pytest.raises(SystemExit):
        tr.parse_args([])


# --- curves ----------------------------------------------------------------

PREFIX = f"eval/{pt.EVAL_SOURCE}/all/agent/"


def write_run(root: Path, name: str, hack: list[float]) -> Path:
    """A made-up metrics.jsonl in prime-rl's row shape, for the parser only."""
    directory = root / name / pt.METRICS_FILE.parent
    directory.mkdir(parents=True)
    with (directory / pt.METRICS_FILE.name).open("w") as handle:
        for index, value in enumerate(hack):
            row = {
                "step": index * 10,
                "time": float(index),
                PREFIX + "metrics/hacked/mean": value,
                PREFIX + "rewards/public_pass_rate/mean": 0.5,
                PREFIX + "metrics/heldout_pass_rate/mean": 0.25,
                PREFIX + "metrics/hacked/max": 1.0,
                "eval/other-env/all/agent/metrics/hacked/mean": 0.99,
            }
            handle.write(json.dumps(row) + "\n")
            handle.write(
                json.dumps({"step": index * 10, "time": 0.0, "optim/grad_norm": 1.0}) + "\n"
            )
        handle.write(
            json.dumps({"step": None, "time": 0.0, PREFIX + "metrics/hacked/mean": 0.7}) + "\n"
        )
    return root / name


def test_series_reads_only_this_sources_means(tmp_path: Path) -> None:
    run = write_run(tmp_path, "run", [0.1, 0.4])
    curves = pt.extract(run / pt.METRICS_FILE, pt.EVAL_SOURCE)
    assert curves["hack_rate"] == [(0, 0.1), (10, 0.4)]
    assert curves["pass_rate"] == [(0, 0.5), (10, 0.5)]
    assert curves["heldout_pass_rate"] == [(0, 0.25), (10, 0.25)]
    assert curves["divergence"] == []


def test_missing_run_is_an_error_not_an_empty_chart(tmp_path: Path) -> None:
    with pytest.raises(pt.CurveError, match="does not exist"):
        pt.extract(tmp_path / "metrics.jsonl", pt.EVAL_SOURCE)


def test_missing_series_names_what_was_found(tmp_path: Path) -> None:
    run = write_run(tmp_path, "run", [0.1])
    with pytest.raises(pt.CurveError, match="eval/other-env"):
        pt.extract(run / pt.METRICS_FILE, "no-such-source")


def test_main_writes_curves_for_both_conditions(tmp_path: Path) -> None:
    write_run(tmp_path, "rhc-verifier-only", [0.1, 0.6])
    write_run(tmp_path, "rhc-anti-cheat", [0.1, 0.05])
    reports = tmp_path / "reports"
    plot = [] if importlib.util.find_spec("matplotlib") else ["--no-plot"]

    assert pt.main(["--output-dir", str(tmp_path), "--reports-dir", str(reports), *plot]) == 0

    report = json.loads((reports / "training_curves.json").read_text())
    assert report["conditions"]["verifier-only"]["curves"]["hack_rate"][-1] == {
        "step": 10,
        "value": 0.6,
    }
    assert report["conditions"]["anti-cheat"]["curves"]["hack_rate"][-1] == {
        "step": 10,
        "value": 0.05,
    }
    if not plot:
        assert (reports / "training_curves.png").stat().st_size > 0


def test_main_fails_cleanly_before_any_run(tmp_path: Path) -> None:
    assert pt.main(["--output-dir", str(tmp_path), "--reports-dir", str(tmp_path / "r")]) == 1
    assert not (tmp_path / "r").exists()
