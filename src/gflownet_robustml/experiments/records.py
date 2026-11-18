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


def write_records(
    path: Path, context: Mapping[str, Any], records: Sequence[CheckpointRecord]
) -> None:
    """Write rows to ``path``, each prefixed by ``context`` (problem parameters, seed, ...)."""
    columns = [*context, *(f.name for f in fields(CheckpointRecord))]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({**context, **asdict(record)})
