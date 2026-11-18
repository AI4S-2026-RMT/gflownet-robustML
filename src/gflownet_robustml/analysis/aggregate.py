"""Collapse the seeds of each (d, gamma, tau, method) into one error-vs-cost curve.

Each seed is a different problem instance (graph, data, predictor), so the spread across seeds mixes
instance difficulty with sampler randomness. We report the **median** and the **min-max range**
(not a confidence interval: with the three seeds of the study grid nothing finer is meaningful).

Checkpoints are matched by index within a method; a checkpoint missing from some seed (e.g. a run
that crashed) is dropped for all seeds so every plotted point has the same support.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gflownet_robustml.analysis.load import Row

Array = NDArray[np.float64]

COSTS = ("loss_evaluations", "seconds")
ERRORS = ("error_averaged", "error_per_observation")


@dataclass(frozen=True)
class Curve:
    """Median cost and error (with seed range) at each checkpoint of one method and setting."""

    d: int
    gamma: float
    tau: float
    method: str
    seeds: int
    loss_evaluations: Array
    seconds: Array
    error: Array
    error_low: Array
    error_high: Array

    def cost(self, name: str) -> Array:
        if name not in COSTS:
            raise ValueError(f"cost must be one of {COSTS}, got {name!r}")
        return getattr(self, name)


def aggregate(rows: list[Row], error: str = "error_averaged") -> list[Curve]:
    """One `Curve` per (d, gamma, tau, method), sorted by that key."""
    if error not in ERRORS:
        raise ValueError(f"error must be one of {ERRORS}, got {error!r}")
    # key -> checkpoint -> seed -> row
    grouped: dict[tuple, dict[int, dict[float, Row]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (int(row["d"]), float(row["gamma"]), float(row["tau"]), str(row["method"]))
        grouped[key][int(row["checkpoint"])][float(row["seed"])] = row

    curves = []
    for key in sorted(grouped):
        by_checkpoint = grouped[key]
        seeds = set.union(*(set(v) for v in by_checkpoint.values()))
        complete = [c for c in sorted(by_checkpoint) if set(by_checkpoint[c]) == seeds]
        if not complete:
            continue

        def stack(column: str, complete=complete, by_checkpoint=by_checkpoint) -> Array:
            return np.array(
                [[float(r[column]) for r in by_checkpoint[c].values()] for c in complete]
            )  # (checkpoints, seeds)

        errors = stack(error)
        curves.append(
            Curve(
                d=key[0],
                gamma=key[1],
                tau=key[2],
                method=key[3],
                seeds=len(seeds),
                loss_evaluations=np.median(stack("loss_evaluations"), axis=1),
                seconds=np.median(stack("seconds"), axis=1),
                error=np.median(errors, axis=1),
                error_low=errors.min(axis=1),
                error_high=errors.max(axis=1),
            )
        )
    return curves


def cost_to_reach(curve: Curve, target: float, cost: str = "loss_evaluations") -> float:
    """Cost of the first checkpoint whose median error is at most ``target`` (NaN if none).

    Checkpoint granularity only, no interpolation: the answer is an upper bound on the true
    crossing, and it is an oracle choice (we know the exact error), not a stopping rule.
    """
    hit = np.flatnonzero(curve.error <= target)
    return float(curve.cost(cost)[hit[0]]) if hit.size else float("nan")
