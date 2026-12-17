"""Turn a folder of experiment results into tables and figures.

    uv run gflownet-robustml-report multirun/study/<date>/<time> reports/study

For part B results (`sequence.csv` files, found automatically) it writes `sequence_curves.csv`,
`arm_summary.csv`, `reuse_vs_fresh.csv` (median per-seed cost and error ratios of reuse to fresh),
and per (d, step length) `error_along_path_*.png` and `cost_vs_error_*.png`.

For part C results (`training.csv`) it writes `training_gap.csv` (share of the ERM-to-exact test gap
left open at the last step, against total cost) and `training_gap_d<d>.png`.

For part A results it writes into the output directory: `curves.csv` (the aggregated curves) and
one `error_vs_<cost>_d<d>.png` per dimension and cost (model evaluations, seconds).

Cost is model evaluations, loss + w * gradient evaluations (``--gradient-weight w``, default 3).

Caveats to keep in mind when reading the output:
- the error is measured against the exact enumeration, which no method has access to;
- bands are seed ranges (different problem instances), not confidence intervals;
- gradients here are analytic, so costs do not reflect backpropagation through a real model.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from gflownet_robustml.analysis.aggregate import COSTS, Curve, aggregate
from gflownet_robustml.analysis.load import load_metrics
from gflownet_robustml.analysis.plots import (
    plot_cost_vs_error,
    plot_error_along_path,
    plot_error_vs_cost,
    plot_gap_vs_cost,
)
from gflownet_robustml.analysis.sequence import (
    SequenceCurve,
    aggregate_sequence,
    reuse_savings,
)
from gflownet_robustml.analysis.training import aggregate_training


def write_curves(path: Path, curves: Sequence[Curve]) -> None:
    columns = [
        "d",
        "gamma",
        "tau",
        "method",
        "checkpoint",
        "seeds",
        "model_evaluations",
        "loss_evaluations",
        "gradient_evaluations",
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


def build_report(
    root: Path,
    out: Path,
    error: str = "error_averaged",
    gradient_weight: float = 3.0,
) -> list[Path]:
    """Aggregate everything under ``root`` into ``out``; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    curves = aggregate(load_metrics(root), error=error, gradient_weight=gradient_weight)
    written = [out / "curves.csv"]
    write_curves(written[0], curves)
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
            [*setting, "method", "seeds", "total_model_evaluations", "total_seconds", "mean_error"]
        )
        for c in curves:
            writer.writerow(
                [*c.setting, c.method, len(c.seeds)]
                + [
                    float(np.median(a))
                    for a in (c.total_model_evaluations, c.total_seconds, c.mean_error)
                ]
            )
    with paths[2].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [*setting, "sampler", "seeds", "model_evaluation_ratio", "seconds_ratio", "error_ratio"]
        )
        for saving in reuse_savings(list(curves)):
            writer.writerow(
                [
                    *saving.setting,
                    saving.sampler,
                    saving.seeds,
                    saving.model_evaluation_ratio,
                    saving.seconds_ratio,
                    saving.error_ratio,
                ]
            )
    return paths


def build_sequence_report(
    root: Path, out: Path, error: str = "error_averaged", gradient_weight: float = 3.0
) -> list[Path]:
    """Aggregate every `sequence.csv` under ``root`` into ``out``; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    curves = aggregate_sequence(
        load_metrics(root, "sequence.csv"), error=error, gradient_weight=gradient_weight
    )
    written = write_sequence_tables(out, curves)
    for d, step_length in sorted({(c.setting[0], c.setting[3]) for c in curves}):
        here = [c for c in curves if (c.setting[0], c.setting[3]) == (d, step_length)]
        stem = f"d{d}_step{step_length:g}"
        for budget in sorted({c.budget for c in here}):
            path = out / f"error_along_path_{stem}{'_' + budget if budget else ''}.png"
            plot_error_along_path([c for c in here if c.budget == budget], d, step_length, path)
            written.append(path)
        written.append(out / f"cost_vs_error_{stem}.png")
        plot_cost_vs_error(here, d, step_length, written[-1])
    return written


def build_training_report(root: Path, out: Path, gradient_weight: float = 3.0) -> list[Path]:
    """Aggregate every `training.csv` under ``root`` into ``out``; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    points = aggregate_training(load_metrics(root, "training.csv"), gradient_weight)
    written = [out / "training_gap.csv"]
    with written[0].open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(points[0])))
        writer.writeheader()
        writer.writerows(asdict(p) for p in points)
    for d in sorted({p.d for p in points}):
        written.append(out / f"training_gap_d{d}.png")
        plot_gap_vs_cost(points, d, written[-1])
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment results into a report.")
    parser.add_argument(
        "root",
        type=Path,
        help="folder searched for metrics.csv (A), sequence.csv (B) or training.csv (C)",
    )
    parser.add_argument("out", type=Path, help="output folder (created if missing)")
    parser.add_argument("--error", choices=("error_averaged", "error_per_observation"))
    parser.add_argument(
        "--gradient-weight", type=float, default=3.0, help="cost of a gradient evaluation"
    )
    args = parser.parse_args(argv)
    error = args.error or "error_averaged"
    if any(args.root.rglob("sequence.csv")):
        paths = build_sequence_report(args.root, args.out, error, args.gradient_weight)
    elif any(args.root.rglob("training.csv")):
        paths = build_training_report(args.root, args.out, args.gradient_weight)
    else:
        paths = build_report(args.root, args.out, error, args.gradient_weight)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
