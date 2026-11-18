"""Predictor snapshots: the fixed ``theta`` at which gradients are estimated (spec part A).

A snapshot is not a trained classifier; it is a point in the allowed parameter box.
"""

from __future__ import annotations

import numpy as np

from gflownet_robustml.problems.base import Array
from gflownet_robustml.problems.binary_classification import THETA_BOUND


def uniform_snapshot(
    d: int, rng: np.random.Generator, low: float = -1.5, high: float = 1.5
) -> Array:
    """``theta`` drawn uniformly from ``[low, high]^d``, inside the allowed ``[-2, 2]^d`` box."""
    if not -THETA_BOUND <= low < high <= THETA_BOUND:
        raise ValueError(f"need -{THETA_BOUND} <= low < high <= {THETA_BOUND}")
    return rng.uniform(low, high, size=d)
