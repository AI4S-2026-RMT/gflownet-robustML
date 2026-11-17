"""Projected robust training with measured sampler and predictor-gradient costs.

The binary logistic robust objective is convex, but a finite number of iterations is
not a convergence guarantee. Exact-gradient descent is a finite-iteration control,
not a claimed optimum. Test objectives use the same fixed-reference entropy penalty;
they are not hard worst-case losses or adversarial accuracy certificates.
"""

from __future__ import annotations

import csv
import itertools
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from scipy.special import softmax

from gflownet_robustml.metrics import CostTracker, CountingProblem
from gflownet_robustml.problems.base import Array
from gflownet_robustml.problems.binary_classification import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.samplers.base import Sampler
from gflownet_robustml.samplers.estimation import estimate_gradients

log = logging.getLogger(__name__)


def exact_training_gradient(
    problem: BinaryClassificationProblem, counting: CountingProblem, theta: Array
) -> Array:
    """An enumeration baseline charged only for weights and gradients it actually needs."""
    gradient = np.zeros(problem.num_parameters)
    for i in range(problem.num_observations):
        x = problem.perturbations(i)
        obs = np.full(len(x), i)
        probabilities = softmax(counting.log_weight(theta, obs, x))
        gradient += probabilities @ counting.loss_gradient(theta, obs, x)
    return gradient / problem.num_observations


def run_training(cfg: DictConfig, output_dir: Path) -> None:
    """Log training curves, exact test objectives, final predictors and cumulative costs."""
    root = Path(__file__).resolve().parents[3] / "configs"
    steps = int(cfg.experiment.steps)
    eta = float(cfg.experiment.step_size)
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = None
        for seed, d, gamma, tau in itertools.product(
            cfg.experiment.seeds,
            cfg.experiment.dimensions,
            cfg.experiment.gammas,
            cfg.experiment.taus,
        ):
            pcfg = OmegaConf.create(OmegaConf.to_container(cfg.problem, resolve=True))
            assert isinstance(pcfg, DictConfig)
            pcfg.seed, pcfg.d, pcfg.gamma, pcfg.tau = int(seed), int(d), float(gamma), float(tau)
            problem: BinaryClassificationProblem = instantiate(pcfg)
            test = replace(problem, x_hat=problem.x_test, y=problem.y_test)
            initial = instantiate(cfg.classifier, d=int(d), seed=int(seed))
            for label, settings in cfg.experiment.methods.items():
                name = str(settings.sampler_name)
                if name == "exact_independent" and gamma != 0:
                    continue
                theta = initial.copy()
                tracker = CostTracker()
                counting = CountingProblem(problem, tracker)
                sampler: Sampler | None = None
                if name not in ("enumeration", "clean"):
                    sampler_cfg = OmegaConf.load(root / "sampler" / f"{name}.yaml")
                    for k, v in settings.get("sampler", {}).items():
                        sampler_cfg[k] = v
                    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 617]))
                    sampler = instantiate(sampler_cfg, problem=counting, rng=rng)
                trajectory = [theta.copy()]
                for step in range(steps + 1):
                    if step in cfg.experiment.checkpoints:
                        with tracker.paused():
                            cost = tracker.snapshot()
                            train_ref = enumerate_reference(problem, theta)
                            test_ref = enumerate_reference(test, theta)
                            clean = test.loss(theta, np.arange(test.num_observations), test.x_hat)
                            projected = theta - np.clip(
                                theta - eta * train_ref.average_gradient, -2, 2
                            )
                            row: dict[str, Any] = {
                                "seed": seed,
                                "d": d,
                                "gamma": gamma,
                                "tau": tau,
                                "method": label,
                                "step": step,
                                "step_size": eta,
                                "loss_evaluations": cost.loss_evaluations,
                                "gradient_evaluations": cost.gradient_evaluations,
                                "seconds": cost.seconds,
                                "train_objective": train_ref.objective,
                                "test_objective": test_ref.objective,
                                "clean_test_loss": float(clean.mean()),
                                "adversarial_expected_test_loss": float(
                                    test_ref.expected_loss.mean()
                                ),
                                "projected_gradient_norm": float(np.linalg.norm(projected) / eta),
                            }
                            if writer is None:
                                writer = csv.DictWriter(handle, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            handle.flush()
                            log.info(
                                "Training s%s d%s g%s t%s %s step=%d F=%.5f test=%.5f",
                                seed,
                                d,
                                gamma,
                                tau,
                                label,
                                step,
                                row["train_objective"],
                                row["test_objective"],
                            )
                    if step == steps:
                        break
                    if name == "clean":
                        gradient = counting.loss_gradient(
                            theta, np.arange(problem.num_observations), problem.clean_inputs
                        ).mean(axis=0)
                    elif sampler is None:
                        gradient = exact_training_gradient(problem, counting, theta)
                    else:
                        budget = settings.initial_updates if step == 0 else settings.updates
                        for _ in range(int(budget)):
                            sampler.update(theta)
                        samples = sampler.sample(theta, int(settings.samples))
                        gradient = estimate_gradients(counting, theta, samples).mean(axis=0)
                    theta = np.clip(theta - eta * gradient, -2, 2)
                    trajectory.append(theta.copy())
                np.savez_compressed(
                    output_dir / f"predictor_s{seed}_d{d}_g{gamma}_t{tau}_{label}.npz",
                    theta=trajectory,
                )
