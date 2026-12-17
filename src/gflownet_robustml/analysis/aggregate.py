"""Collapse the seeds of each (d, gamma, tau, method) into one error-vs-cost curve.

Each seed is a different problem instance (graph, data, predictor), so the spread across seeds mixes
instance difficulty with sampler randomness. We report the **median** and the **min-max range**
(not a confidence interval: with the three seeds of the study grid nothing finer is meaningful).

Checkpoints are matched by index within a method; a checkpoint missing from some seed (e.g. a run
that crashed) is dropped for all seeds so every plotted point has the same support.

Cost: ``model_evaluations = loss_evaluations + w * gradient_evaluations`` with ``w = 3``, since a
gradient evaluation is a forward plus a backward pass and a backward pass costs about two forward
passes (Griewank & Walther 2008). Wall-clock seconds are kept as a second cost.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gflownet_robustml.analysis.load import Row

Array = NDArray[np.float64]

COSTS = ("model_evaluations", "seconds")
ERRORS = ("error_averaged", "error_per_observation")


@dataclass(frozen=True)
class Curve:
    """Median cost and error (with seed range) at each checkpoint of one method and setting."""

    d: int
    gamma: float
    tau: float
    method: str
    seeds: int
    gradient_weight: float
    model_evaluations: Array
    loss_evaluations: Array
    gradient_evaluations: Array
    seconds: Array
    error: Array
    error_low: Array
    error_high: Array

    def cost(self, name: str) -> Array:
        if name not in COSTS:
            raise ValueError(f"cost must be one of {COSTS}, got {name!r}")
        return getattr(self, name)


def aggregate(
    rows: list[Row], error: str = "error_averaged", gradient_weight: float = 3.0
) -> list[Curve]:
    """One `Curve` per (d, gamma, tau, method), sorted by that key."""
    if error not in ERRORS:
        raise ValueError(f"error must be one of {ERRORS}, got {error!r}")
    if gradient_weight < 0:
        raise ValueError(f"gradient_weight must be >= 0, got {gradient_weight}")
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
        loss, gradients = stack("loss_evaluations"), stack("gradient_evaluations")
        curves.append(
            Curve(
                d=key[0],
                gamma=key[1],
                tau=key[2],
                method=key[3],
                seeds=len(seeds),
                gradient_weight=gradient_weight,
                model_evaluations=np.median(loss + gradient_weight * gradients, axis=1),
                loss_evaluations=np.median(loss, axis=1),
                gradient_evaluations=np.median(gradients, axis=1),
                seconds=np.median(stack("seconds"), axis=1),
                error=np.median(errors, axis=1),
                error_low=errors.min(axis=1),
                error_high=errors.max(axis=1),
            )
        )
    return curves
