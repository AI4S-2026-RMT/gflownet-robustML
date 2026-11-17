"""Common exact-gradient predictor paths for fresh-start versus reuse comparisons.

The paper does not prescribe the path. We use projected exact-gradient descent with
two step sizes, generated once per instance, outside sampler costs. At each target,
fresh and reuse receive the SAME adaptation budget; differences in cumulative cost
and accuracy can then be compared without giving reuse an easier predictor sequence.
"""

from __future__ import annotations

import csv
import itertools
import logging
from pathlib import Path
from typing import Any

import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from gflownet_robustml.metrics import CostTracker, CountingProblem, gradient_errors
from gflownet_robustml.problems.binary_classification import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.samplers.base import Sampler
from gflownet_robustml.samplers.estimation import estimate_gradients

log = logging.getLogger(__name__)


def run_sequence(cfg: DictConfig, output_dir: Path) -> None:
    """Save the full common path, every estimate, and cumulative costs at every target."""
    root = Path(__file__).resolve().parents[3] / "configs"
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
            initial = instantiate(cfg.classifier, d=int(d), seed=int(seed))
            for step_size in cfg.experiment.step_sizes:
                key = f"s{seed}_d{d}_g{gamma}_t{tau}_eta{step_size}"
                path, references = [], []
                theta = initial.copy()
                for _ in range(int(cfg.experiment.targets)):
                    reference = enumerate_reference(problem, theta)
                    path.append(theta.copy())
                    references.append(reference.gradients)
                    theta = np.clip(theta - float(step_size) * reference.average_gradient, -2, 2)
                np.savez_compressed(
                    output_dir / f"path_{key}.npz", theta=path, gradients=references
                )
                for name, settings in cfg.experiment.methods.items():
                    if name == "exact_independent" and gamma != 0:
                        continue
                    sampler_cfg = OmegaConf.load(root / "sampler" / f"{name}.yaml")
                    for k, v in settings.get("sampler", {}).items():
                        sampler_cfg[k] = v
                    for budget, mode in itertools.product(settings.budgets, ["fresh", "reuse"]):
                        tracker = CostTracker()
                        counting = CountingProblem(problem, tracker)
                        sampler: Sampler | None = None
                        estimates = []
                        for t, (theta, exact) in enumerate(zip(path, references, strict=True)):
                            if sampler is None or mode == "fresh":
                                rng = np.random.default_rng(
                                    np.random.SeedSequence([int(seed), 616, t])
                                )
                                sampler = instantiate(sampler_cfg, problem=counting, rng=rng)
                            assert sampler is not None
                            for _ in range(int(budget)):
                                sampler.update(theta)
                            samples = sampler.sample(theta, int(settings.samples))
                            estimate = estimate_gradients(counting, theta, samples)
                            cost = tracker.snapshot()
                            with tracker.paused():
                                error = gradient_errors(estimate, exact)
                                estimates.append(estimate)
                                row: dict[str, Any] = {
                                    "seed": seed,
                                    "d": d,
                                    "gamma": gamma,
                                    "tau": tau,
                                    "step_size": step_size,
                                    "method": name,
                                    "mode": mode,
                                    "budget": budget,
                                    "samples": settings.samples,
                                    "target": t,
                                    "theta_change": float(np.linalg.norm(theta - path[t - 1]))
                                    if t
                                    else 0.0,
                                    "loss_evaluations": cost.loss_evaluations,
                                    "gradient_evaluations": cost.gradient_evaluations,
                                    "seconds": cost.seconds,
                                    "per_observation_error": error.per_observation,
                                    "averaged_error": error.averaged,
                                }
                                if writer is None:
                                    writer = csv.DictWriter(handle, fieldnames=list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                                handle.flush()
                        np.savez_compressed(
                            output_dir / f"estimates_{key}_{name}_{budget}_{mode}.npz",
                            gradients=estimates,
                        )
                        log.info("Sequence %s %s budget=%s %s done", key, name, budget, mode)
