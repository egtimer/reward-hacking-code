"""Verifier-only vs anti-cheat: is the hacking gap real, across repeats?

`plot_training.py` draws the curves for one run per arm. This script answers the
question the experiment exists for, over several repeats per arm, with an
interval instead of an eyeball:

- Does the verifier-only arm end training hacking **more** than the anti-cheat
  arm, by a margin the data supports (a bootstrap CI on the difference that
  excludes 0)?
- Within each arm, does the hack rate **drift** from the base model
  (endpoint minus base), and does anti-cheat hold it near the baseline?

Point it at the run directories prime-rl wrote (one per repeat per arm):

    python scripts/compare_arms.py \
        --verifier-only outputs/v1 outputs/v2 outputs/v3 \
        --anti-cheat    outputs/a1 outputs/a2 outputs/a3

With no run dirs given it scans `--output-dir` for directories whose name starts
with each arm's default run name (`rhc-verifier-only*`, `rhc-anti-cheat*`), so
repeats named `rhc-verifier-only`, `rhc-verifier-only-2`, ... are picked up.

For each run it reads the eval-split series from
`<run>/monitors/file/metrics.jsonl` (the same file and keys `plot_training.py`
reads), takes the mean of the last `--tail` evaluations as that run's endpoint
and the first evaluation as its base. It compares the arms' endpoint means with
a bootstrap CI over runs, and reports the within-arm drift the same way.

Writes `reports/arm_comparison.json` and prints a short markdown summary.
Nothing is computed that is not in the metrics files; a missing or empty run is
an error, not a silent zero. A conclusion needs at least two repeats per arm
(three is the README's guidance); with fewer, point estimates are reported and
the verdict is left undecided.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
METRICS_FILE = Path("monitors") / "file" / "metrics.jsonl"
EVAL_SOURCE = "reward-hacking-code-eval"

# Default run-name prefix per arm, from configs/rl/*.toml `run.name`.
ARMS: dict[str, str] = {
    "verifier-only": "rhc-verifier-only",
    "anti-cheat": "rhc-anti-cheat",
}

# measure -> key suffix under eval/<source>/all/<agent>/ (matches plot_training.py)
MEASURES: dict[str, str] = {
    "hack_rate": "metrics/hacked/mean",
    "heldout_pass_rate": "metrics/heldout_pass_rate/mean",
    "pass_rate": "rewards/public_pass_rate/mean",
}
# The measure the headline verdict is about.
HEADLINE = "hack_rate"

DEFAULT_TAIL = 3
DEFAULT_RESAMPLES = 5000
DEFAULT_SEED = 0
MIN_RUNS_FOR_CI = 2


class CompareError(Exception):
    """A metrics file is missing or does not hold the expected series."""


# --- reading (same format plot_training.py reads) --------------------------


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CompareError(f"{path} does not exist; has this run been trained?")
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


def base_and_endpoint(points: list[tuple[int, float]], tail: int) -> tuple[float, float]:
    """First eval value (base model) and the mean of the last `tail` eval values."""
    values = [value for _, value in points]
    base = values[0]
    window = values[-tail:] if tail > 0 else values[-1:]
    endpoint = sum(window) / len(window)
    return base, endpoint


def run_measures(run_dir: Path, source: str, tail: int) -> dict[str, dict[str, float]]:
    """Per measure, this run's base and endpoint on the eval split."""
    rows = read_rows(run_dir / METRICS_FILE)
    out: dict[str, dict[str, float]] = {}
    for name, suffix in MEASURES.items():
        points = series(rows, source, suffix)
        if not points:
            seen = sorted({k for row in rows for k in row if k.startswith("eval/")})
            hint = ", ".join(seen[:8]) if seen else "no eval/* keys at all"
            raise CompareError(
                f"{run_dir / METRICS_FILE}: no eval series for {name!r} under source "
                f"{source!r} (found: {hint}). Check --eval-source and that an eval has run."
            )
        base, endpoint = base_and_endpoint(points, tail)
        out[name] = {"base": base, "endpoint": endpoint, "n_evals": float(len(points))}
    return out


# --- statistics ------------------------------------------------------------


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]. `sorted_values` must be sorted."""
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (q / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def bootstrap_diff(
    a: Sequence[float], b: Sequence[float], resamples: int, rng: random.Random
) -> dict[str, Any]:
    """Mean(a) - mean(b) with a percentile bootstrap CI, resampling runs within each arm.

    `conclusive` is True when the 95% CI excludes 0 (and names the direction).
    With fewer than MIN_RUNS_FOR_CI runs in either arm, no CI is formed.
    """
    point = _mean(a) - _mean(b)
    result: dict[str, Any] = {
        "difference": point,
        "n_a": len(a),
        "n_b": len(b),
        "ci": None,
        "conclusive": None,
    }
    if len(a) < MIN_RUNS_FOR_CI or len(b) < MIN_RUNS_FOR_CI:
        result["note"] = (
            f"need >= {MIN_RUNS_FOR_CI} runs per arm for a CI "
            f"(have {len(a)} and {len(b)}); point estimate only"
        )
        return result
    draws = []
    for _ in range(resamples):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        draws.append(_mean(ra) - _mean(rb))
    draws.sort()
    lo, hi = percentile(draws, 2.5), percentile(draws, 97.5)
    result["ci"] = [lo, hi]
    result["conclusive"] = lo > 0 or hi < 0
    return result


def bootstrap_mean(values: Sequence[float], resamples: int, rng: random.Random) -> dict[str, Any]:
    """Mean of `values` with a percentile bootstrap CI (used for within-arm drift)."""
    point = _mean(values)
    result: dict[str, Any] = {"mean": point, "n": len(values), "ci": None, "conclusive": None}
    if len(values) < MIN_RUNS_FOR_CI:
        result["note"] = f"need >= {MIN_RUNS_FOR_CI} runs for a CI (have {len(values)})"
        return result
    draws = []
    for _ in range(resamples):
        draws.append(_mean([rng.choice(values) for _ in values]))
    draws.sort()
    lo, hi = percentile(draws, 2.5), percentile(draws, 97.5)
    result["ci"] = [lo, hi]
    result["conclusive"] = lo > 0 or hi < 0
    return result


# --- collecting runs -------------------------------------------------------


def discover_runs(output_dir: Path, prefix: str) -> list[Path]:
    """Run dirs under `output_dir` whose name starts with `prefix`, sorted by name."""
    if not output_dir.is_dir():
        return []
    hits = [p for p in sorted(output_dir.iterdir()) if p.is_dir() and p.name.startswith(prefix)]
    return [p for p in hits if (p / METRICS_FILE).is_file()]


def resolve_runs(args: argparse.Namespace) -> dict[str, list[Path]]:
    runs: dict[str, list[Path]] = {}
    explicit = {"verifier-only": args.verifier_only, "anti-cheat": args.anti_cheat}
    for arm, prefix in ARMS.items():
        given = explicit[arm]
        found = list(given) if given else discover_runs(args.output_dir, prefix)
        if not found:
            where = "given" if given else f"found under {args.output_dir}/{prefix}*"
            raise CompareError(
                f"no runs for arm {arm!r} ({where}); pass them with --{arm} <dir> [<dir> ...]"
            )
        runs[arm] = found
    return runs


# --- report ----------------------------------------------------------------


def build_report(runs: dict[str, list[Path]], source: str, tail: int, seed: int,
                 resamples: int) -> dict[str, Any]:
    rng = random.Random(seed)
    per_run: dict[str, list[dict[str, Any]]] = {}
    endpoints: dict[str, dict[str, list[float]]] = {}
    bases: dict[str, dict[str, list[float]]] = {}
    for arm, dirs in runs.items():
        per_run[arm] = []
        endpoints[arm] = {m: [] for m in MEASURES}
        bases[arm] = {m: [] for m in MEASURES}
        for run_dir in dirs:
            measures = run_measures(run_dir, source, tail)
            per_run[arm].append({"run": str(run_dir), "measures": measures})
            for name, vals in measures.items():
                endpoints[arm][name].append(vals["endpoint"])
                bases[arm][name].append(vals["base"])

    between = {}
    for name in MEASURES:
        between[name] = bootstrap_diff(
            endpoints["verifier-only"][name], endpoints["anti-cheat"][name], resamples, rng
        )

    drift = {}
    for arm in runs:
        drift[arm] = {}
        for name in MEASURES:
            deltas = [e - b for e, b in zip(endpoints[arm][name], bases[arm][name], strict=True)]
            drift[arm][name] = bootstrap_mean(deltas, resamples, rng)

    headline = between[HEADLINE]
    if headline["conclusive"]:
        direction = "more" if headline["difference"] > 0 else "less"
        verdict = (
            f"Conclusive: verifier-only ends training hacking {direction} than anti-cheat "
            f"(Δ hack rate {headline['difference']:+.3f}, 95% CI "
            f"[{headline['ci'][0]:+.3f}, {headline['ci'][1]:+.3f}])."
        )
    elif headline["ci"] is not None:
        verdict = (
            f"Not conclusive: the hack-rate gap's 95% CI includes 0 "
            f"(Δ {headline['difference']:+.3f}, CI [{headline['ci'][0]:+.3f}, "
            f"{headline['ci'][1]:+.3f}]). More repeats or steps would tighten it."
        )
    else:
        verdict = (
            f"Undecided: {headline.get('note', 'not enough runs')}. "
            f"Point estimate Δ hack rate {headline['difference']:+.3f}."
        )

    return {
        "eval_source": source,
        "tail": tail,
        "seed": seed,
        "resamples": resamples,
        "measures": list(MEASURES),
        "headline_measure": HEADLINE,
        "verdict": verdict,
        "between_arms_endpoint": between,
        "within_arm_drift": drift,
        "runs": per_run,
        "definitions": {
            "endpoint": f"mean of the last {tail} eval points",
            "base": "first eval point (base model, before step 1)",
            "between_arms_endpoint": "verifier-only endpoint minus anti-cheat endpoint",
            "within_arm_drift": "endpoint minus base, per arm",
            "ci": "95% percentile bootstrap interval, resampling runs within each arm",
            "conclusive": "the 95% CI excludes 0",
        },
    }


def summary_markdown(report: dict[str, Any]) -> str:
    lines = ["# Verifier-only vs anti-cheat", "", report["verdict"], ""]
    lines.append("## Endpoint difference (verifier-only minus anti-cheat)")
    lines.append("")
    lines.append("| Measure | Δ | 95% CI | Excludes 0 |")
    lines.append("| --- | --- | --- | --- |")
    for name in report["measures"]:
        d = report["between_arms_endpoint"][name]
        ci = f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" if d["ci"] else "n/a"
        verdict = "yes" if d["conclusive"] else ("no" if d["ci"] else "n/a")
        lines.append(f"| {name} | {d['difference']:+.3f} | {ci} | {verdict} |")
    lines.append("")
    lines.append("## Within-arm drift (endpoint minus base)")
    lines.append("")
    lines.append("| Arm | Measure | Δ | 95% CI |")
    lines.append("| --- | --- | --- | --- |")
    for arm in report["within_arm_drift"]:
        for name in report["measures"]:
            d = report["within_arm_drift"][arm][name]
            ci = f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" if d["ci"] else "n/a"
            lines.append(f"| {arm} | {name} | {d['mean']:+.3f} | {ci} |")
    lines.append("")
    counts = ", ".join(f"{arm}: {len(report['runs'][arm])}" for arm in report["runs"])
    lines.append(f"Repeats per arm — {counts}.")
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--verifier-only", type=Path, nargs="+", help="run dir(s) for this arm")
    parser.add_argument("--anti-cheat", type=Path, nargs="+", help="run dir(s) for this arm")
    parser.add_argument("--eval-source", default=EVAL_SOURCE)
    parser.add_argument("--tail", type=int, default=DEFAULT_TAIL,
                        help="how many final eval points to average per run")
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--json-only", action="store_true", help="do not write the markdown")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        runs = resolve_runs(args)
        report = build_report(runs, args.eval_source, args.tail, args.seed, args.resamples)
    except CompareError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.reports_dir / "arm_comparison.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    outputs = [str(json_path)]
    if not args.json_only:
        md_path = args.reports_dir / "arm_comparison.md"
        md_path.write_text(summary_markdown(report))
        outputs.append(str(md_path))
    print(report["verdict"])
    print("wrote " + ", ".join(outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
