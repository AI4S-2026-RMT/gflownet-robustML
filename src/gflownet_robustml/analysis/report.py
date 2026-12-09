"""Turn a folder of experiment results into tables and figures.

    uv run gflownet-robustml-report multirun/study/<date>/<time> reports/study

For part B results (`sequence.csv` files, found automatically) it writes `sequence_curves.csv`,
`arm_summary.csv`, `reuse_vs_fresh.csv` (median per-seed cost and error ratios of reuse to fresh),
and per (d, step length) `error_along_path_*.png` and `cost_vs_error_*.png`.

For part A results it writes into the output directory: `curves.csv` (the aggregated curves),
`cost_to_target.csv` (cheapest checkpoint reaching a given error, per setting and method), and one
`error_vs_<cost>_d<d>.png` per dimension and cost.

Caveats to keep in mind when reading the output:
- the error is measured against the exact enumeration, which no method has access to;
- bands are seed ranges (different problem instances), not confidence intervals;
- "cost to target" picks the first checkpoint under the target using the true error, i.e. an oracle
  stopping rule that is only a diagnostic;
- gradients here are analytic, so costs do not reflect backpropagation through a real model.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from gflownet_robustml.analysis.aggregate import COSTS, Curve, aggregate, cost_to_reach
from gflownet_robustml.analysis.load import load_metrics
from gflownet_robustml.analysis.plots import (
    plot_cost_vs_error,
    plot_error_along_path,
    plot_error_vs_cost,
)
from gflownet_robustml.analysis.sequence import (
    SequenceCurve,
    aggregate_sequence,
    reuse_savings,
)

DEFAULT_TARGETS = (0.3, 0.1, 0.03)


def write_curves(path: Path, curves: Sequence[Curve]) -> None:
    columns = [
        "d",
        "gamma",
        "tau",
        "method",
        "checkpoint",
        "seeds",
        "loss_evaluations",
        "seconds",
        "error",
        "error_low",
        "error_high",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for c in curves:
            for k in range(len(c.error)):
                writer.writerow(
                    [c.d, c.gamma, c.tau, c.method, k, c.seeds]
                    + [float(getattr(c, name)[k]) for name in columns[6:]]
                )


def write_cost_to_target(path: Path, curves: Sequence[Curve], targets: Sequence[float]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["d", "gamma", "tau", "method", "target_error", *COSTS])
        for c in curves:
            for target in targets:
                writer.writerow(
                    [c.d, c.gamma, c.tau, c.method, target]
                    + [cost_to_reach(c, target, cost) for cost in COSTS]
                )


def build_report(
    root: Path,
    out: Path,
    error: str = "error_averaged",
    targets: Sequence[float] = DEFAULT_TARGETS,
) -> list[Path]:
    """Aggregate everything under ``root`` into ``out``; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    curves = aggregate(load_metrics(root), error=error)
    written = [out / "curves.csv", out / "cost_to_target.csv"]
    write_curves(written[0], curves)
    write_cost_to_target(written[1], curves, targets)
    label = "averaged gradient"
    if error == "error_per_observation":
        label = "per-observation gradients"
    for d in sorted({c.d for c in curves}):
        for cost in COSTS:
            path = out / f"error_vs_{cost}_d{d}.png"
            plot_error_vs_cost(curves, d, cost, path, title=label)
            written.append(path)
    return written


def write_sequence_tables(out: Path, curves: Sequence[SequenceCurve]) -> list[Path]:
    paths = [out / "sequence_curves.csv", out / "arm_summary.csv", out / "reuse_vs_fresh.csv"]
    setting = ["d", "gamma", "tau", "step_length"]
    with paths[0].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*setting, "method", "step", "seeds", "error", "error_low", "error_high"])
        for c in curves:
            for t in range(len(c.error)):
                writer.writerow(
                    [*c.setting, c.method, t, len(c.seeds)]
                    + [float(a[t]) for a in (c.error, c.error_low, c.error_high)]
                )
    with paths[1].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [*setting, "method", "seeds", "total_loss_evaluations", "total_seconds", "mean_error"]
        )
        for c in curves:
            writer.writerow(
                [*c.setting, c.method, len(c.seeds)]
                + [
                    float(np.median(a))
                    for a in (c.total_loss_evaluations, c.total_seconds, c.mean_error)
                ]
            )
    with paths[2].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [*setting, "sampler", "seeds", "loss_evaluation_ratio", "seconds_ratio", "error_ratio"]
        )
        for saving in reuse_savings(list(curves)):
            writer.writerow(
                [
                    *saving.setting,
                    saving.sampler,
                    saving.seeds,
                    saving.loss_evaluation_ratio,
                    saving.seconds_ratio,
                    saving.error_ratio,
                ]
            )
    return paths


def build_sequence_report(root: Path, out: Path, error: str = "error_averaged") -> list[Path]:
    """Aggregate every `sequence.csv` under ``root`` into ``out``; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    curves = aggregate_sequence(load_metrics(root, "sequence.csv"), error=error)
    written = write_sequence_tables(out, curves)
    for d, step_length in sorted({(c.setting[0], c.setting[3]) for c in curves}):
        for name, plot in (
            ("error_along_path", plot_error_along_path),
            ("cost_vs_error", plot_cost_vs_error),
        ):
            path = out / f"{name}_d{d}_step{step_length:g}.png"
            plot(curves, d, step_length, path)
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment results into a report.")
    parser.add_argument(
        "root",
        type=Path,
        help="folder searched recursively for metrics.csv (part A) or sequence.csv (part B)",
    )
    parser.add_argument("out", type=Path, help="output folder (created if missing)")
    parser.add_argument("--error", choices=("error_averaged", "error_per_observation"))
    parser.add_argument("--target", type=float, action="append", help="error target (repeatable)")
    args = parser.parse_args(argv)
    targets = tuple(args.target) if args.target else DEFAULT_TARGETS
    error = args.error or "error_averaged"
    if any(args.root.rglob("sequence.csv")):
        paths = build_sequence_report(args.root, args.out, error)
    else:
        paths = build_report(args.root, args.out, error, targets)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
