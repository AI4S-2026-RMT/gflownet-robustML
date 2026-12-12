"""Aggregation for part C (``training.csv``): how close each method's robust training gets.

Objective differences mean little across instances, so per seed we report the share of the gap
between clean training (``erm``) and exact-gradient training (``exact``) still open in test
``F_eps`` at the last step: 1 is no better than ERM, 0 matches the control. Method labels are
``<sampler>_<low|mid|high>``; the three tiers form one curve against total cost.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from gflownet_robustml.analysis.load import Row

CONTROLS = ("erm", "exact")


@dataclass(frozen=True)
class TrainingPoint:
    """One method budget in one setting: medians over seeds, and the seed range of the gap."""

    d: int
    gamma: float
    tau: float
    method: str
    sampler: str  # label without the budget tier
    seeds: int
    model_evaluations: float
    seconds: float
    gap: float
    gap_low: float
    gap_high: float
    clean_test_loss: float


def aggregate_training(rows: list[Row], gradient_weight: float = 3.0) -> list[TrainingPoint]:
    """One `TrainingPoint` per (d, gamma, tau, method) at the last step, controls excluded."""
    last = max(row["step"] for row in rows)
    final: dict[tuple, dict[float, Row]] = defaultdict(dict)
    for row in rows:
        if row["step"] == last:
            key = (int(row["d"]), float(row["gamma"]), float(row["tau"]), str(row["method"]))
            final[key][float(row["seed"])] = row

    points = []
    for (d, gamma, tau, method), by_seed in sorted(final.items()):
        if method in CONTROLS:
            continue
        gaps = []
        for seed, row in by_seed.items():
            erm, exact = (float(final[d, gamma, tau, c][seed]["test_objective"]) for c in CONTROLS)
            gaps.append((float(row["test_objective"]) - exact) / (erm - exact))

        def median(value, runs=by_seed) -> float:
            return float(np.median([value(row) for row in runs.values()]))

        points.append(
            TrainingPoint(
                d=d,
                gamma=gamma,
                tau=tau,
                method=method,
                sampler=re.sub(r"_(low|mid|high)$", "", method),
                seeds=len(by_seed),
                model_evaluations=median(
                    lambda r: r["loss_evaluations"] + gradient_weight * r["gradient_evaluations"]
                ),
                seconds=median(lambda r: r["seconds"]),
                gap=float(np.median(gaps)),
                gap_low=min(gaps),
                gap_high=max(gaps),
                clean_test_loss=median(lambda r: r["clean_test_loss"]),
            )
        )
    return points
