"""Gradient-estimation error against the exact reference (spec section 5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gflownet_robustml.problems.base import Array


@dataclass(frozen=True)
class GradientErrors:
    """Errors of per-observation gradient estimates ``G_hat`` of shape ``(N, p)``.

    Both are relative errors. They differ because errors on individual observations can cancel
    in the average that robust training actually uses, so report both.
    """

    per_observation: float  # ||G_hat - G||_F / ||G||_F
    averaged: float  # ||mean_i G_hat_i - mean_i G_i||_2 / ||mean_i G_i||_2


def gradient_errors(estimate: Array, exact: Array) -> GradientErrors:
    """Relative Frobenius error of the stacked gradients, and of their average."""
    if estimate.shape != exact.shape or exact.ndim != 2:
        raise ValueError(f"expected matching (N, p) arrays, got {estimate.shape} and {exact.shape}")
    scale = np.linalg.norm(exact)
    mean_scale = np.linalg.norm(exact.mean(axis=0))
    if scale == 0 or mean_scale == 0:
        raise ValueError("relative error is undefined when the exact gradient is zero")
    return GradientErrors(
        per_observation=float(np.linalg.norm(estimate - exact) / scale),
        averaged=float(np.linalg.norm(estimate.mean(axis=0) - exact.mean(axis=0)) / mean_scale),
    )
