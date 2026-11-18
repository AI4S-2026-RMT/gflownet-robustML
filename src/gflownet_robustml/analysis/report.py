"""Turn a folder of experiment results into tables and figures.

    uv run gflownet-robustml-report multirun/study/<date>/<time> reports/study

Writes into the output directory: `curves.csv` (the aggregated curves), `cost_to_target.csv`
(cheapest checkpoint reaching a given error, per setting and method), and one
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

from gflownet_robustml.analysis.aggregate import COSTS, Curve, aggregate, cost_to_reach
from gflownet_robustml.analysis.load import load_metrics
from gflownet_robustml.analysis.plots import plot_error_vs_cost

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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment results into a report.")
    parser.add_argument("root", type=Path, help="folder searched recursively for metrics.csv")
    parser.add_argument("out", type=Path, help="output folder (created if missing)")
    parser.add_argument("--error", choices=("error_averaged", "error_per_observation"))
    parser.add_argument("--target", type=float, action="append", help="error target (repeatable)")
    args = parser.parse_args(argv)
    targets = tuple(args.target) if args.target else DEFAULT_TARGETS
    paths = build_report(args.root, args.out, args.error or "error_averaged", targets)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
