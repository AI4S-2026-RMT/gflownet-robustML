"""Section 6.1 fixed-predictor accuracy versus total computation.

A checkpoint is a training/setup prefix followed by ONE estimate. Diagnostic estimates
operate on copies: they neither advance persistent chains nor perturb training randomness.
Their costs are reported at that checkpoint but not carried into later training prefixes.
Different sample sizes at a prefix are alternative estimates, not cumulative work.
"""

from __future__ import annotations

import copy
import csv
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from gflownet_robustml.metrics import (
    CostTracker,
    CountingProblem,
    effective_sample_size,
    gradient_errors,
)
from gflownet_robustml.problems.binary_classification import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.samplers.base import Sampler
from gflownet_robustml.samplers.estimation import estimate_gradients

log = logging.getLogger(__name__)


def run_fixed(cfg: DictConfig, output_dir: Path) -> None:
    """Write each checkpoint immediately, retaining partial results if a run fails."""
    updates = [int(x) for x in cfg.experiment.updates]
    sizes = [int(x) for x in cfg.experiment.samples]
    if not updates or updates != sorted(set(updates)) or min(updates) < 0:
        raise ValueError("updates must be distinct, sorted, nonnegative checkpoints")
    if not sizes or min(sizes) < 1:
        raise ValueError("samples must be positive")
    problem: BinaryClassificationProblem = instantiate(cfg.problem)
    theta = instantiate(cfg.classifier, d=problem.d, seed=int(cfg.seed))
    # Keep the reference outside all method cost trackers.
    started = time.perf_counter()
    cache = cfg.experiment.get("reference_cache")
    cache_path = Path(str(cache)) if cache else None
    reference_path = output_dir / "reference.npz"
    if cache_path is not None and cache_path.exists():
        shutil.copyfile(cache_path, reference_path)
        with np.load(reference_path) as saved:
            for name, value in [("theta", theta), ("x_hat", problem.x_hat), ("y", problem.y)]:
                if not np.array_equal(saved[name], value):
                    raise ValueError(f"reference cache disagrees with current {name}")
            exact_gradients = saved["gradients"]
    else:
        reference = (
            instantiate(cfg.reference, _partial_=True)(problem, theta)
            if "reference" in cfg
            else enumerate_reference(problem, theta)
        )
        exact_gradients = reference.gradients
        np.savez_compressed(
            reference_path,
            theta=theta,
            gradients=exact_gradients,
            objective=reference.objective,
            log_z=reference.log_z,
            adjacency=problem.adjacency,
            x_hat=problem.x_hat,
            y=problem.y,
            x_test=problem.x_test,
            y_test=problem.y_test,
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(reference_path, cache_path)
    reference_seconds = time.perf_counter() - started
    log.info("Exact reference took %.3fs (excluded from method costs)", reference_seconds)
    rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 615]))
    tracker = CostTracker()
    counting = CountingProblem(problem, tracker)
    sampler: Sampler = instantiate(cfg.sampler, problem=counting, rng=rng)
    completed = 0
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = None
        for checkpoint in updates:
            while completed < checkpoint:
                sampler.update(theta)
                completed += 1
            # Synchronization in sample() is charged to the estimate if no updates were run.
            with tracker.paused():
                prefix = tracker.snapshot()
                for size in sizes:
                    diagnostic = copy.deepcopy(sampler, {id(counting): counting})
                    estimate_tracker = CostTracker()
                    diagnostic.problem = CountingProblem(problem, estimate_tracker)
                    samples = diagnostic.sample(theta, size)
                    estimate = estimate_gradients(diagnostic.problem, theta, samples)
                    estimate_cost = estimate_tracker.snapshot()
                    errors = gradient_errors(estimate, exact_gradients)
                    row: dict[str, Any] = {
                        "seed": int(cfg.seed),
                        "d": problem.d,
                        "gamma": problem.gamma,
                        "tau": problem.tau,
                        "sampler": str(cfg.sampler._target_).rsplit(".", 1)[-1],
                        "updates": checkpoint,
                        "samples": size,
                        "loss_evaluations": prefix.loss_evaluations
                        + estimate_cost.loss_evaluations,
                        "gradient_evaluations": prefix.gradient_evaluations
                        + estimate_cost.gradient_evaluations,
                        "seconds": prefix.seconds + estimate_cost.seconds,
                        "prefix_seconds": prefix.seconds,
                        "estimate_seconds": estimate_cost.seconds,
                        "per_observation_error": errors.per_observation,
                        "averaged_error": errors.averaged,
                        "ess_fraction": float(
                            effective_sample_size(samples.log_weights).mean() / size
                        )
                        if samples.log_weights is not None
                        else float("nan"),
                        "acceptance_rate": getattr(diagnostic, "acceptance_rate", float("nan")),
                        "tb_loss": getattr(sampler, "last_loss", float("nan")),
                    }
                    np.savez_compressed(
                        output_dir / f"estimate_u{checkpoint}_s{size}.npz", gradients=estimate
                    )
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    log.info(
                        "updates=%d S=%d losses=%d seconds=%.3f errors=(%.4f, %.4f)",
                        checkpoint,
                        size,
                        row["loss_evaluations"],
                        row["seconds"],
                        errors.per_observation,
                        errors.averaged,
                    )
    (output_dir / "resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
