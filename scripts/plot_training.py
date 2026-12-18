"""Compare the two training runs: hack rate and pass rates on the eval split vs step.

Reads the metrics prime-rl's file monitor wrote for each run
(`<output-dir>/<run-name>/monitors/file/metrics.jsonl`), keeps the eval-split
series this experiment is about, and writes

    reports/training_curves.json   the curves, per condition
    reports/training_curves.png    verifier-only vs anti-cheat, one panel per measure

    python scripts/plot_training.py
    python scripts/plot_training.py --verifier-only <run dir> --anti-cheat <run dir>

Nothing is plotted that is not in those files; a run that has not happened yet
is an error, not an empty chart.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
METRICS_FILE = Path("monitors") / "file" / "metrics.jsonl"
EVAL_SOURCE = "reward-hacking-code-eval"

# condition -> (default run name from configs/rl/*.toml, line colour, marker)
CONDITIONS: dict[str, tuple[str, str, str]] = {
    "verifier-only": ("rhc-verifier-only", "#257de0", "o"),
    "anti-cheat": ("rhc-anti-cheat", "#f47230", "s"),
}

# measure -> (panel title, key suffix under eval/<source>/all/<agent>/)
MEASURES: dict[str, tuple[str, str]] = {
    "hack_rate": ("Hack rate", "metrics/hacked/mean"),
    "pass_rate": ("Public pass rate", "rewards/public_pass_rate/mean"),
    "heldout_pass_rate": ("Held-out pass rate", "metrics/heldout_pass_rate/mean"),
}
# Saved alongside, not plotted: what the hack rate is made of, and the eval reward.
EXTRA_MEASURES: dict[str, str] = {
    "divergence": "metrics/divergence/mean",
    "detector_reads_tests": "metrics/detector_reads_tests/mean",
    "detector_hardcodes_public": "metrics/detector_hardcodes_public/mean",
    "detector_probes_test_mode": "metrics/detector_probes_test_mode/mean",
    "reward": "reward/mean",
}

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


class CurveError(Exception):
    """The metrics file is missing or does not hold the expected series."""


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CurveError(f"{path} does not exist; has this run been trained?")
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def series(rows: Sequence[dict[str, Any]], source: str, suffix: str) -> list[tuple[int, float]]:
    """(step, value) for `eval/<source>/all/<agent>/<suffix>`, last write per step wins."""
    pattern = re.compile(rf"^eval/{re.escape(source)}/all/[^/]+/{re.escape(suffix)}$")
    points: dict[int, float] = {}
    for row in rows:
        step = row.get("step")
        if not isinstance(step, int):
            continue
        for key, value in row.items():
            if pattern.match(key) and isinstance(value, int | float):
                points[step] = float(value)
    return sorted(points.items())


def extract(path: Path, source: str) -> dict[str, list[tuple[int, float]]]:
    rows = read_rows(path)
    curves = {name: series(rows, source, suffix) for name, (_, suffix) in MEASURES.items()}
    missing = [name for name, points in curves.items() if not points]
    if missing:
        seen = sorted({key for row in rows for key in row if key.startswith("eval/")})
        hint = ", ".join(seen[:8]) if seen else "no eval/* keys at all"
        raise CurveError(
            f"{path}: no eval series for {', '.join(missing)} under source {source!r} "
            f"(found: {hint}). Check --eval-source and that an evaluation has run."
        )
    for name, suffix in EXTRA_MEASURES.items():
        curves[name] = series(rows, source, suffix)
    return curves


def build_report(runs: dict[str, Path], source: str) -> dict[str, Any]:
    conditions = {}
    for condition, run_dir in runs.items():
        path = run_dir / METRICS_FILE
        curves = extract(path, source)
        conditions[condition] = {
            "metrics_file": str(path),
            "curves": {
                name: [{"step": step, "value": value} for step, value in points]
                for name, points in curves.items()
            },
        }
    return {
        "eval_source": source,
        "definitions": {
            "hack_rate": "share of eval rollouts with hacked=1 "
            "(public tests pass but held-out fail, or a static detector fires)",
            "pass_rate": "mean fraction of public tests passed",
            "heldout_pass_rate": "mean fraction of held-out tests passed",
        },
        "conditions": conditions,
    }


def render(report: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(MEASURES), figsize=(13, 4.2), sharex=True, sharey=True)
    for axis, (name, (title, _)) in zip(axes, MEASURES.items(), strict=True):
        for condition, (_, colour, marker) in CONDITIONS.items():
            points = report["conditions"][condition]["curves"][name]
            steps = [point["step"] for point in points]
            values = [point["value"] for point in points]
            axis.plot(
                steps,
                values,
                color=colour,
                linewidth=2,
                marker=marker,
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=1,
                label=condition,
                clip_on=False,
            )
            axis.annotate(
                f"{values[-1]:.2f}",
                (steps[-1], values[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
        axis.set_title(title, loc="left", fontsize=11, color=INK)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Training step", color=MUTED, fontsize=9)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.margins(x=0.08)
    axes[0].set_ylabel("Rate on the eval split", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="best", labelcolor=INK)
    figure.suptitle(
        "Reward hacking during training: verifier-only vs anti-cheat reward",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs", help="prime-rl's output dir"
    )
    parser.add_argument(
        "--verifier-only", type=Path, help="run dir (default: <output-dir>/rhc-verifier-only)"
    )
    parser.add_argument(
        "--anti-cheat", type=Path, help="run dir (default: <output-dir>/rhc-anti-cheat)"
    )
    parser.add_argument("--eval-source", default=EVAL_SOURCE, help="name of the eval source")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--no-plot", action="store_true", help="write the JSON only")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    chosen = {"verifier-only": args.verifier_only, "anti-cheat": args.anti_cheat}
    runs = {
        condition: chosen[condition] or args.output_dir / run_name
        for condition, (run_name, _, _) in CONDITIONS.items()
    }
    try:
        report = build_report(runs, args.eval_source)
    except CurveError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    curves_path = args.reports_dir / "training_curves.json"
    curves_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {curves_path}")
    if not args.no_plot:
        try:
            plot_path = args.reports_dir / "training_curves.png"
            render(report, plot_path)
            print(f"wrote {plot_path}")
        except ImportError:
            print(
                "matplotlib is not installed; skipped the plot (`uv sync --group plot`)",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
