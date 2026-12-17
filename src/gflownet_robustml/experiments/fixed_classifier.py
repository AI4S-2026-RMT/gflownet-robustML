"""Part A of experiment 6.1: gradient-estimation accuracy vs. cost at one fixed predictor.

One job fixes a problem instance and a predictor snapshot, computes the exact reference once, then
runs every configured method on that *same* instance. A method is described by a schedule of
checkpoints ``(updates, num_samples)`` and a protocol:

* ``fresh``: every checkpoint is an independent run from scratch: build the sampler, call
  ``update`` ``updates`` times, draw ``num_samples`` per observation, estimate the gradient.
* ``continuing``: one sampler is trained further between checkpoints (``updates`` is the cumulative
  count), and its estimate is taken from the current state. Use it for methods whose training is
  the dominant cost (the GFlowNet, plain or reweighted).

A checkpoint's cost is **setup/training prefix plus one gradient estimate**. Under ``continuing``
the estimate runs inside :meth:`CostTracker.side_cost`: everything it evaluates (including the
reweighted GFlowNet's ``N * S`` log-weights inside ``sample``) is charged to that checkpoint's row
only and never carried into later checkpoints. The exact reference and error computation are
never charged. Wall-clock times are for one process; see the README about thread settings.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from gflownet_robustml.experiments.records import NAN, CheckpointRecord, write_records
from gflownet_robustml.metrics import (
    CostSnapshot,
    CostTracker,
    CountingProblem,
    effective_sample_size,
    gradient_errors,
)
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.problems.base import Array, Problem
from gflownet_robustml.reference import ExactReference, enumerate_reference
from gflownet_robustml.reference.independent import independent_reference
from gflownet_robustml.samplers import Sampler, Samples, estimate_gradients
from gflownet_robustml.seeding import SAMPLER_STREAM, THETA_STREAM, make_rng, name_key

log = logging.getLogger(__name__)

# Largest d of the paper grid; above it only separable problems have a feasible exact reference.
MAX_ENUMERATED_D = 16

SamplerFactory = Callable[[Problem, np.random.Generator], Sampler]


@dataclass(frozen=True)
class Checkpoint:
    updates: int
    num_samples: int


@dataclass(frozen=True)
class Schedule:
    protocol: Literal["fresh", "continuing"]
    checkpoints: tuple[Checkpoint, ...]
    requires_separable: bool = False

    def __post_init__(self) -> None:
        if self.protocol not in ("fresh", "continuing"):
            raise ValueError(f"unknown protocol {self.protocol!r}")
        if not self.checkpoints:
            raise ValueError("a schedule needs at least one checkpoint")
        if any(c.updates < 0 or c.num_samples < 1 for c in self.checkpoints):
            raise ValueError("need updates >= 0 and num_samples >= 1")
        updates = [c.updates for c in self.checkpoints]
        if self.protocol == "continuing" and updates != sorted(updates):
            raise ValueError("continuing checkpoints need non-decreasing cumulative updates")

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Schedule:
        return cls(
            protocol=cfg.protocol,
            checkpoints=tuple(
                Checkpoint(int(c.updates), int(c.num_samples)) for c in cfg.checkpoints
            ),
            requires_separable=bool(cfg.get("requires_separable", False)),
        )


def sampler_diagnostics(sampler: Sampler, samples: Samples) -> dict[str, float]:
    """Method-specific diagnostics for a row (NaN where they do not apply)."""
    ess = NAN
    if samples.log_weights is not None:
        ess = float(effective_sample_size(samples.log_weights).mean()) / samples.x.shape[1]
    return {
        "ess_fraction": ess,
        "acceptance_rate": float(getattr(sampler, "acceptance_rate", NAN)),
        "training_loss": float(getattr(sampler, "last_loss", NAN)),
    }


def run_method(
    label: str,
    problem: Problem,
    theta: Array,
    exact: Array,
    factory: SamplerFactory,
    schedule: Schedule,
    rng_for_checkpoint: Callable[[int], np.random.Generator],
) -> list[CheckpointRecord]:
    """Run one method's schedule; ``exact`` is the exact ``(N, p)`` gradient matrix."""
    records: list[CheckpointRecord] = []

    def record(i: int, cp: Checkpoint, cost: CostSnapshot, estimate: Array, extra: dict) -> None:
        errors = gradient_errors(estimate, exact)
        records.append(
            CheckpointRecord(
                method=label,
                checkpoint=i,
                updates=cp.updates,
                num_samples=cp.num_samples,
                loss_evaluations=cost.loss_evaluations,
                gradient_evaluations=cost.gradient_evaluations,
                seconds=cost.seconds,
                error_per_observation=errors.per_observation,
                error_averaged=errors.averaged,
                **extra,
            )
        )

    if schedule.protocol == "fresh":
        for i, cp in enumerate(schedule.checkpoints):
            tracker = CostTracker()
            counting = CountingProblem(problem, tracker)
            sampler = factory(counting, rng_for_checkpoint(i))
            for _ in range(cp.updates):
                sampler.update(theta)
            samples = sampler.sample(theta, cp.num_samples)
            estimate = estimate_gradients(counting, theta, samples)
            record(i, cp, tracker.snapshot(), estimate, sampler_diagnostics(sampler, samples))
        return records

    tracker = CostTracker()
    counting = CountingProblem(problem, tracker)
    sampler = factory(counting, rng_for_checkpoint(0))
    done = 0
    for i, cp in enumerate(schedule.checkpoints):
        for _ in range(cp.updates - done):
            sampler.update(theta)
        done = cp.updates
        prefix = tracker.snapshot()
        # Charged to this checkpoint only. Not `paused()`: `sample` may evaluate losses itself
        # (the reweighted GFlowNet does), and those must be counted.
        with tracker.side_cost() as side:
            samples = sampler.sample(theta, cp.num_samples)
            estimate = estimate_gradients(counting, theta, samples)
        record(i, cp, prefix + side.cost, estimate, sampler_diagnostics(sampler, samples))
    return records


def warm_up_torch() -> None:
    """Run a tiny training step so one-time torch start-up costs are not charged to whichever
    method happens to run first. The first Adam step alone takes over a second (lazy imports)."""
    layer = torch.nn.Linear(4, 4)
    optimizer = torch.optim.Adam(layer.parameters())
    layer(torch.zeros(2, 4)).sum().backward()
    torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
    optimizer.step()


def run_experiment(cfg: DictConfig, output_dir: Path) -> list[CheckpointRecord]:
    """Run every method in ``cfg.methods`` on the instance described by ``cfg``; write results."""
    torch.set_num_threads(int(cfg.torch_threads))
    warm_up_torch()
    seed = int(cfg.seed)
    problem = instantiate(cfg.problem)
    theta = instantiate(cfg.predictor, d=problem.num_parameters, rng=make_rng(seed, THETA_STREAM))
    exact = _timed_reference(problem, theta, output_dir)

    context: dict[str, Any] = {k: v for k, v in cfg.problem.items() if not str(k).startswith("_")}
    records: list[CheckpointRecord] = []
    for method, method_cfg in cfg.methods.items():
        schedule = Schedule.from_config(method_cfg.schedule)
        if schedule.requires_separable and not problem.separable:
            log.info("Skipping %s: it needs a separable problem", method)
            continue

        def factory(
            p: Problem, rng: np.random.Generator, c: DictConfig = method_cfg.sampler
        ) -> Sampler:
            return instantiate(c, problem=p, rng=rng)

        def rng_for(i: int, method: str = method) -> np.random.Generator:
            return make_rng(seed, SAMPLER_STREAM, name_key(method), i)

        log.info(
            "Running %s (%s, %d checkpoints)", method, schedule.protocol, len(schedule.checkpoints)
        )
        records += run_method(method, problem, theta, exact.gradients, factory, schedule, rng_for)

    write_records(output_dir / "metrics.csv", context, records)
    return records


def _timed_reference(
    problem: BinaryClassificationProblem, theta: Array, output_dir: Path
) -> ExactReference:
    """Compute and save the exact reference. Never charged to any method."""
    if problem.d > MAX_ENUMERATED_D and not problem.separable:
        raise ValueError(f"no exact reference for a non-separable problem with d={problem.d}")
    reference = independent_reference if problem.d > MAX_ENUMERATED_D else enumerate_reference
    start = time.perf_counter()
    exact = reference(problem, theta)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "reference.npz", theta=theta, gradients=exact.gradients)
    summary: Mapping[str, float] = {
        "objective": exact.objective,
        "mean_expected_loss": float(exact.expected_loss.mean()),
        "mean_expected_cost": float(exact.expected_cost.mean()),
        "average_gradient_norm": float(np.linalg.norm(exact.average_gradient)),
        "reference_seconds": time.perf_counter() - start,
    }
    (output_dir / "reference.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(dict(summary))))
    return exact
