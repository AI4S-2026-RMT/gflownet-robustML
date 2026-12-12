"""Part C of experiment 6.1: robust training with each method's estimated gradients.

Every method starts from the same predictor and takes ``steps`` projected gradient steps
``theta <- clip(theta - step_size * G)``, where ``G`` is its averaged gradient estimate. A sampler
persists along its own trajectory (``initial_updates`` at the first predictor, ``updates`` at each
later one). Two controls always run: ``erm`` descends the clean loss and ``exact`` the enumerated
robust gradient. ``F_eps`` is convex, but a finite run is not thereby converged: check the
control's ``projected_gradient_norm``.

``exact`` is a reference, not a competitor, so it is charged nothing; neither are the objectives
and errors logged at checkpoints. Requires a problem small enough to enumerate.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

from gflownet_robustml.experiments.fixed_classifier import warm_up_torch
from gflownet_robustml.experiments.predictor_sequence import Arm
from gflownet_robustml.experiments.records import TrainingRecord, write_records
from gflownet_robustml.metrics import CostTracker, CountingProblem, gradient_errors
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.problems.base import Array
from gflownet_robustml.problems.binary_classification import THETA_BOUND
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.samplers import estimate_gradients
from gflownet_robustml.seeding import SAMPLER_STREAM, THETA_STREAM, make_rng, name_key

log = logging.getLogger(__name__)

# (step, theta) -> per-observation gradient estimates, (N, p)
Estimator = Callable[[int, Array], Array]


def _project(theta: Array) -> Array:
    return np.clip(theta, -THETA_BOUND, THETA_BOUND)


def train(
    label: str,
    problem: BinaryClassificationProblem,
    theta0: Array,
    estimator: Estimator,
    tracker: CostTracker,
    step_size: float,
    steps: int,
    checkpoints: set[int],
) -> tuple[list[TrainingRecord], Array]:
    """Run one method; returns its checkpoint rows and the ``(steps + 1, p)`` trajectory."""
    test = replace(problem, x_hat=problem.x_test, y=problem.y_test)
    test_obs = np.arange(test.num_observations)
    theta = theta0
    trajectory = [theta]
    records: list[TrainingRecord] = []
    for t in range(steps + 1):
        cost = tracker.snapshot()
        estimate = estimator(t, theta)
        if t in checkpoints:
            with tracker.paused():
                train_ref = enumerate_reference(problem, theta)
                test_ref = enumerate_reference(test, theta)
                errors = gradient_errors(estimate, train_ref.gradients)
                moved = theta - _project(theta - step_size * train_ref.average_gradient)
                records.append(
                    TrainingRecord(
                        method=label,
                        step=t,
                        loss_evaluations=cost.loss_evaluations,
                        gradient_evaluations=cost.gradient_evaluations,
                        seconds=cost.seconds,
                        error_per_observation=errors.per_observation,
                        error_averaged=errors.averaged,
                        train_objective=train_ref.objective,
                        test_objective=test_ref.objective,
                        clean_test_loss=float(test.loss(theta, test_obs, test.x_hat).mean()),
                        adversarial_expected_test_loss=float(test_ref.expected_loss.mean()),
                        projected_gradient_norm=float(np.linalg.norm(moved)) / step_size,
                    )
                )
        if t < steps:
            theta = _project(theta - step_size * estimate.mean(axis=0))
            trajectory.append(theta)
    return records, np.stack(trajectory)


def run_experiment(cfg: DictConfig, output_dir: Path) -> list[TrainingRecord]:
    """Train with both controls and every method in ``cfg.methods``; write results."""
    steps, step_size = int(cfg.training.steps), float(cfg.training.step_size)
    checkpoints = {int(t) for t in cfg.training.checkpoints}
    if step_size <= 0 or steps not in checkpoints or not checkpoints <= set(range(steps + 1)):
        raise ValueError("need step_size > 0 and checkpoints within 0..steps, including steps")
    torch.set_num_threads(int(cfg.torch_threads))
    warm_up_torch()
    seed = int(cfg.seed)
    problem = instantiate(cfg.problem)
    theta0 = instantiate(cfg.predictor, d=problem.num_parameters, rng=make_rng(seed, THETA_STREAM))

    def erm(tracker: CostTracker) -> Estimator:
        counting = CountingProblem(problem, tracker)
        obs = np.arange(problem.num_observations)
        return lambda t, theta: counting.loss_gradient(theta, obs, problem.clean_inputs)

    def exact(tracker: CostTracker) -> Estimator:
        def estimator(t: int, theta: Array) -> Array:
            with tracker.paused():
                return enumerate_reference(problem, theta).gradients

        return estimator

    def sampled(method: str, method_cfg: DictConfig) -> Callable[[CostTracker], Estimator]:
        arm = Arm(mode="reuse", **method_cfg.arm)

        def build(tracker: CostTracker) -> Estimator:
            counting = CountingProblem(problem, tracker)
            rng = make_rng(seed, SAMPLER_STREAM, name_key(method))
            sampler = instantiate(method_cfg.sampler, problem=counting, rng=rng)

            def estimator(t: int, theta: Array) -> Array:
                for _ in range(arm.updates_at(t)):
                    sampler.update(theta)
                samples = sampler.sample(theta, arm.num_samples)
                return estimate_gradients(counting, theta, samples)

            return estimator

        return build

    methods = {"erm": erm, "exact": exact}
    methods |= {name: sampled(name, c) for name, c in cfg.methods.items()}

    records: list[TrainingRecord] = []
    trajectories: dict[str, Any] = {}
    for label, build in methods.items():
        log.info("Training with %s", label)
        tracker = CostTracker()  # before `build`: sampler set-up is charged
        rows, trajectories[label] = train(
            label, problem, theta0, build(tracker), tracker, step_size, steps, checkpoints
        )
        records += rows

    context: dict[str, Any] = {k: v for k, v in cfg.problem.items() if not str(k).startswith("_")}
    context |= {"steps": steps, "step_size": step_size}
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "training.npz", **trajectories)
    write_records(output_dir / "training.csv", context, records, TrainingRecord)
    return records
