"""Part B of experiment 6.1: tracking a sequence of predictors, fresh start vs. reuse.

The paper does not specify the sequence, so we fix one: **normalized gradient descent on the exact
``F_eps``**, ``theta_{t+1} = clip(theta_t - step_length * G_t / ||G_t||)`` with ``G_t`` the exact
averaged gradient (``F_eps`` is what robust training minimizes). Two reasons:

* every method must see the *same* sequence (spec), so it cannot depend on any sampler's noisy
  gradient; the exact gradient is evaluation-only and is never charged;
* the Euclidean ``step_length`` *is* the "size of the predictor update" knob of part D, independent
  of the problem's gradient scale (which shrinks with ``d``). The clip to the allowed box can make a
  realised step shorter; ``theta_step`` in the output records the realised length.

Robust training with the samplers' own gradient estimates is part C, not this module.

An **arm** is one way of tracking the sequence with one sampler:

* ``fresh``: at every predictor build a sampler from scratch, call ``update`` ``updates`` times,
  draw ``num_samples``, estimate the gradient. Steps are independent runs.
* ``reuse``: build one sampler, call ``update`` ``initial_updates`` times at the first predictor
  and ``updates`` times at each later one, keeping chain state / network parameters in between.
  Setting ``initial_updates`` equal to the fresh arm's ``updates`` makes step 0 comparable.

Cost is charged **per step and cumulatively**: everything done at a predictor counts for that step,
including the gradient estimate, which a real training loop needs at every step. Exact references
and error computations are never charged.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

from gflownet_robustml.experiments.fixed_classifier import (
    SamplerFactory,
    sampler_diagnostics,
    warm_up_torch,
)
from gflownet_robustml.experiments.records import StepRecord, write_records
from gflownet_robustml.metrics import CostSnapshot, CostTracker, CountingProblem, gradient_errors
from gflownet_robustml.problems.base import Array, EnumerableProblem, Problem
from gflownet_robustml.problems.binary_classification import THETA_BOUND
from gflownet_robustml.reference import ExactReference, enumerate_reference
from gflownet_robustml.samplers import estimate_gradients
from gflownet_robustml.seeding import SAMPLER_STREAM, THETA_STREAM, make_rng, name_key

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictorPath:
    """Predictors ``theta_0 .. theta_T`` with the exact reference at each."""

    thetas: Array  # (T + 1, p)
    references: tuple[ExactReference, ...]

    @property
    def steps(self) -> int:
        return len(self.references) - 1


def gradient_path(
    problem: EnumerableProblem, theta0: Array, steps: int, step_length: float
) -> PredictorPath:
    """Normalized gradient descent on ``F_eps`` from ``theta0``, with the exact reference at
    each of the ``steps + 1`` points. A zero gradient leaves the predictor where it is."""
    if steps < 0 or step_length <= 0:
        raise ValueError("need steps >= 0 and step_length > 0")
    thetas = [np.asarray(theta0, dtype=np.float64)]
    references = [enumerate_reference(problem, thetas[0])]
    for _ in range(steps):
        gradient = references[-1].average_gradient
        norm = float(np.linalg.norm(gradient))
        move = step_length * gradient / norm if norm > 0 else np.zeros_like(gradient)
        thetas.append(np.clip(thetas[-1] - move, -THETA_BOUND, THETA_BOUND))
        references.append(enumerate_reference(problem, thetas[-1]))
    return PredictorPath(np.stack(thetas), tuple(references))


@dataclass(frozen=True)
class Arm:
    mode: Literal["fresh", "reuse"]
    updates: int
    num_samples: int
    initial_updates: int | None = None  # reuse only; defaults to ``updates``
    requires_separable: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("fresh", "reuse"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.updates < 0 or self.num_samples < 1:
            raise ValueError("need updates >= 0 and num_samples >= 1")
        if self.initial_updates is not None:
            if self.mode != "reuse":
                raise ValueError("initial_updates only applies to mode 'reuse'")
            if self.initial_updates < 0:
                raise ValueError("need initial_updates >= 0")

    def updates_at(self, step: int) -> int:
        if self.mode == "reuse" and step == 0 and self.initial_updates is not None:
            return self.initial_updates
        return self.updates

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Arm:
        initial = cfg.get("initial_updates")
        return cls(
            mode=cfg.mode,
            updates=int(cfg.updates),
            num_samples=int(cfg.num_samples),
            initial_updates=None if initial is None else int(initial),
            requires_separable=bool(cfg.get("requires_separable", False)),
        )


def run_arm(
    label: str,
    problem: Problem,
    path: PredictorPath,
    arm: Arm,
    factory: SamplerFactory,
    rng_for_step: Callable[[int], np.random.Generator],
) -> list[StepRecord]:
    """Track ``path`` with one arm; one record per predictor."""
    records: list[StepRecord] = []
    total = CostSnapshot(0, 0, 0.0)
    tracker = CostTracker()  # reuse: one tracker and one sampler for the whole run
    sampler = None
    if arm.mode == "reuse":
        sampler = factory(CountingProblem(problem, tracker), rng_for_step(0))
    for t, theta in enumerate(path.thetas):
        if arm.mode == "fresh":
            tracker = CostTracker()
            sampler = factory(CountingProblem(problem, tracker), rng_for_step(t))
        assert sampler is not None
        counting = CountingProblem(problem, tracker)
        before = tracker.snapshot() if arm.mode == "reuse" else CostSnapshot(0, 0, 0.0)
        updates = arm.updates_at(t)
        for _ in range(updates):
            sampler.update(theta)
        samples = sampler.sample(theta, arm.num_samples)
        estimate = estimate_gradients(counting, theta, samples)
        step_cost = tracker.snapshot() - before
        total = total + step_cost
        with tracker.paused():  # evaluation only: not charged, not timed
            errors = gradient_errors(estimate, path.references[t].gradients)
            records.append(
                StepRecord(
                    method=label,
                    mode=arm.mode,
                    step=t,
                    updates=updates,
                    num_samples=arm.num_samples,
                    loss_evaluations=step_cost.loss_evaluations,
                    gradient_evaluations=step_cost.gradient_evaluations,
                    seconds=step_cost.seconds,
                    cumulative_loss_evaluations=total.loss_evaluations,
                    cumulative_seconds=total.seconds,
                    error_per_observation=errors.per_observation,
                    error_averaged=errors.averaged,
                    objective=path.references[t].objective,
                    theta_step=float(np.linalg.norm(theta - path.thetas[t - 1])) if t else 0.0,
                    **sampler_diagnostics(sampler, samples),
                )
            )
    return records


def run_experiment(cfg: DictConfig, output_dir: Path) -> list[StepRecord]:
    """Build the predictor path for the instance in ``cfg`` and run every arm along it."""
    torch.set_num_threads(int(cfg.torch_threads))
    warm_up_torch()
    seed = int(cfg.seed)
    problem = instantiate(cfg.problem)
    theta0 = instantiate(cfg.predictor, d=problem.num_parameters, rng=make_rng(seed, THETA_STREAM))
    start = time.perf_counter()
    path = gradient_path(problem, theta0, int(cfg.sequence.steps), float(cfg.sequence.step_length))
    log.info("Built the predictor path in %.1f s", time.perf_counter() - start)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "path.npz",
        thetas=path.thetas,
        gradients=np.stack([r.gradients for r in path.references]),
        objective=np.array([r.objective for r in path.references]),
    )

    context: dict[str, Any] = {k: v for k, v in cfg.problem.items() if not str(k).startswith("_")}
    context |= {"steps": int(cfg.sequence.steps), "step_length": float(cfg.sequence.step_length)}
    records: list[StepRecord] = []
    for method, method_cfg in cfg.methods.items():
        arm = Arm.from_config(method_cfg.arm)
        if arm.requires_separable and not problem.separable:
            log.info("Skipping %s: it needs a separable problem", method)
            continue

        def factory(
            p: Problem, rng: np.random.Generator, c: DictConfig = method_cfg.sampler
        ) -> Any:
            return instantiate(c, problem=p, rng=rng)

        def rng_for(t: int, method: str = method) -> np.random.Generator:
            return make_rng(seed, SAMPLER_STREAM, name_key(method), t)

        log.info("Running %s (%s, %d predictors)", method, arm.mode, len(path.thetas))
        records += run_arm(method, problem, path, arm, factory, rng_for)

    write_records(output_dir / "sequence.csv", context, records, StepRecord)
    return records
