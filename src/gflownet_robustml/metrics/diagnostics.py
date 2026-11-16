"""Sampler diagnostics that need no ground truth."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from gflownet_robustml.problems.base import Array


def effective_sample_size(log_weights: Array) -> Array:
    """Kish effective sample size ``(sum w)^2 / sum w^2`` along the last axis.

    Computed from log-weights, so it is stable for extreme values and invariant to adding a
    constant. It equals the number of samples for equal weights and approaches 1 when one
    sample dominates. Divide by the sample count for the ESS *fraction*.
    """
    log_weights = np.asarray(log_weights, dtype=np.float64)
    log_sum = np.asarray(logsumexp(log_weights, axis=-1))
    log_sum_squares = np.asarray(logsumexp(2 * log_weights, axis=-1))
    return np.exp(2 * log_sum - log_sum_squares)
