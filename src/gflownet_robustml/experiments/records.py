"""Result rows and their CSV serialization."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

NAN = float("nan")


@dataclass(frozen=True)
class CheckpointRecord:
    """One point of an error-vs-cost curve: a method at one checkpoint.

    Costs are cumulative for that method: setup/training prefix plus one gradient estimate.
    Diagnostics that do not apply to a method are NaN.
    """

    method: str
    checkpoint: int
    updates: int
    num_samples: int
    loss_evaluations: int
    gradient_evaluations: int
    seconds: float
    error_per_observation: float
    error_averaged: float
    ess_fraction: float = NAN  # importance sampling
    acceptance_rate: float = NAN  # MCMC
    training_loss: float = NAN  # GFlowNet (last trajectory-balance loss)


@dataclass(frozen=True)
class StepRecord:
    """One predictor of a sequence for one method arm (part B).

    ``loss_evaluations``, ``gradient_evaluations`` and ``seconds`` are what this step cost
    (training/burn-in done at this predictor, sampling and the gradient estimate); the
    ``cumulative_*`` columns sum them from step 0. ``objective`` and ``theta_step`` describe the
    sequence itself and are identical for every arm.
    """

    method: str
    mode: str  # "fresh" or "reuse"
    step: int
    updates: int
    num_samples: int
    loss_evaluations: int
    gradient_evaluations: int
    seconds: float
    cumulative_loss_evaluations: int
    cumulative_seconds: float
    error_per_observation: float
    error_averaged: float
    objective: float
    theta_step: float
    ess_fraction: float = NAN
    acceptance_rate: float = NAN
    training_loss: float = NAN


@dataclass(frozen=True)
class TrainingRecord:
    """One checkpoint of robust training (part C): the predictor after ``step`` updates.

    Costs are what it took to reach that predictor; the errors are of the gradient estimate
    computed *at* it. Objectives and losses are exact, on the train or test observations.
    """

    method: str
    step: int
    loss_evaluations: int
    gradient_evaluations: int
    seconds: float
    error_per_observation: float
    error_averaged: float
    train_objective: float
    test_objective: float
    clean_test_loss: float
    adversarial_expected_test_loss: float
    projected_gradient_norm: float


def write_records(
    path: Path,
    context: Mapping[str, Any],
    records: Sequence[Any],
    record_type: type = CheckpointRecord,
) -> None:
    """Write dataclass rows to ``path``, each prefixed by ``context`` (problem parameters, ...)."""
    columns = [*context, *(f.name for f in fields(record_type))]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({**context, **asdict(record)})
