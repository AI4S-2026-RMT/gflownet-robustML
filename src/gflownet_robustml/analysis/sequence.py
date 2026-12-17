"""Aggregation for part B (`sequence.csv`): fresh start vs. reuse along a predictor sequence.

An arm's label is ``<sampler>_<mode>`` (e.g. ``mcmc_joint_reuse``); arms of the same sampler with
modes ``fresh`` and ``reuse`` are paired. All seeds of one setting share the problem instance and
the predictor path, so the fresh/reuse comparison is done **per seed** and then summarized: the
median of the per-seed ratios. Spread across seeds is reported as min-max, not a confidence
interval.

Per arm and seed we summarise a run of ``T + 1`` predictors by its **mean error over the path**
(each step compared with the exact gradient at that step's predictor) and its **total cost**
(everything charged to the arm over the whole path, including every gradient estimate), in model
evaluations (see ``aggregate``).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gflownet_robustml.analysis.load import Row

Array = NDArray[np.float64]

Setting = tuple[int, float, float, float]  # (d, gamma, tau, step_length)


@dataclass(frozen=True)
class SequenceCurve:
    """One arm in one setting: per-step error (median and seed range) and per-seed summaries."""

    setting: Setting
    method: str  # arm label, e.g. "mcmc_joint_reuse"
    sampler: str  # label without the mode suffix
    mode: str
    seeds: tuple[float, ...]
    gradient_weight: float
    error: Array  # (T + 1,) median over seeds of the averaged-gradient error
    error_low: Array
    error_high: Array
    mean_error: Array  # (seeds,) mean error over the path, per seed
    total_model_evaluations: Array  # (seeds,)
    total_loss_evaluations: Array  # (seeds,)
    total_gradient_evaluations: Array  # (seeds,)
    total_seconds: Array  # (seeds,)

    @property
    def budget(self) -> str:
        """The per-predictor budget tag of the arm (e.g. ``"b65k"``), ``""`` if it has none."""
        match = re.search(r"_b\d+k$", self.sampler)
        return match.group()[1:] if match else ""

    @property
    def base_sampler(self) -> str:
        """The sampler without the budget tag."""
        return self.sampler.removesuffix(f"_{self.budget}") if self.budget else self.sampler


@dataclass(frozen=True)
class ReuseSaving:
    """Reuse relative to fresh for one sampler in one setting (median of per-seed ratios).

    Ratios below one mean reuse is cheaper (cost) or more accurate (error).
    """

    setting: Setting
    sampler: str
    seeds: int
    model_evaluation_ratio: float
    seconds_ratio: float
    error_ratio: float


def aggregate_sequence(
    rows: list[Row], error: str = "error_averaged", gradient_weight: float = 3.0
) -> list[SequenceCurve]:
    """One `SequenceCurve` per (setting, arm), sorted by that key."""
    if error not in ("error_averaged", "error_per_observation"):
        raise ValueError(f"unknown error column {error!r}")
    if gradient_weight < 0:
        raise ValueError(f"gradient_weight must be >= 0, got {gradient_weight}")
    grouped: dict[tuple, dict[float, dict[int, Row]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        setting = (int(row["d"]), float(row["gamma"]), float(row["tau"]), float(row["step_length"]))
        key = (setting, str(row["method"]), str(row["mode"]))
        grouped[key][float(row["seed"])][int(row["step"])] = row

    curves = []
    for key in sorted(grouped):
        setting, method, mode = key
        by_seed = grouped[key]
        steps = set.intersection(*(set(v) for v in by_seed.values()))
        order = sorted(steps)  # drop steps missing for some seed, as in part A
        if not order:
            continue
        seeds = tuple(sorted(by_seed))
        errors = np.array([[float(by_seed[s][t][error]) for t in order] for s in seeds])
        last = order[-1]
        loss = np.array([float(by_seed[s][last]["cumulative_loss_evaluations"]) for s in seeds])
        gradients = np.array(
            [sum(float(by_seed[s][t]["gradient_evaluations"]) for t in order) for s in seeds]
        )
        curves.append(
            SequenceCurve(
                setting=setting,
                method=method,
                sampler=method.removesuffix(f"_{mode}"),
                mode=mode,
                seeds=seeds,
                gradient_weight=gradient_weight,
                error=np.median(errors, axis=0),
                error_low=errors.min(axis=0),
                error_high=errors.max(axis=0),
                mean_error=errors.mean(axis=1),
                total_model_evaluations=loss + gradient_weight * gradients,
                total_loss_evaluations=loss,
                total_gradient_evaluations=gradients,
                total_seconds=np.array(
                    [float(by_seed[s][last]["cumulative_seconds"]) for s in seeds]
                ),
            )
        )
    return curves


def reuse_savings(curves: list[SequenceCurve]) -> list[ReuseSaving]:
    """Pair the fresh and reuse arms of each sampler (same setting, same seeds)."""
    index = {(c.setting, c.sampler, c.mode): c for c in curves}
    savings = []
    for (setting, sampler, mode), fresh in sorted(index.items()):
        reuse = index.get((setting, sampler, "reuse"))
        if mode != "fresh" or reuse is None or reuse.seeds != fresh.seeds:
            continue
        savings.append(
            ReuseSaving(
                setting=setting,
                sampler=sampler,
                seeds=len(fresh.seeds),
                model_evaluation_ratio=float(
                    np.median(reuse.total_model_evaluations / fresh.total_model_evaluations)
                ),
                seconds_ratio=float(np.median(reuse.total_seconds / fresh.total_seconds)),
                error_ratio=float(np.median(reuse.mean_error / fresh.mean_error)),
            )
        )
    return savings
