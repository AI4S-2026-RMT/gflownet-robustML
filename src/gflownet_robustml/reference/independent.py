"""Enumeration-free EXACT reference for gamma=0 binary classification only.

Each coordinate has two possible values. Summing its two Gibbs terms gives both
its exact marginal and its contribution to log Z, so the work is O(Nd), not O(N2^d).
This remains an evaluation reference; samplers receive only CountingProblem.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp, softmax

from gflownet_robustml.problems.base import Array
from gflownet_robustml.problems.binary_classification import BinaryClassificationProblem
from gflownet_robustml.reference.enumeration import ExactReference


def independent_reference(problem: BinaryClassificationProblem, theta: Array) -> ExactReference:
    """Two-point sums derived directly from the paper's coordinatewise logistic loss."""
    if not problem.separable:
        raise ValueError("independent reference is exact only at gamma=0")
    signs = np.array([-1.0, 1.0])
    y = problem.y[:, :, None]
    margin = y * theta[None, :, None] * signs
    losses = np.logaddexp(0.0, -margin)
    flips = signs != problem.x_hat[:, :, None]
    log_w = (losses - problem.lam * flips) / problem.tau
    probabilities = softmax(log_w, axis=2)
    return ExactReference(
        theta=theta.copy(),
        lam_epsilon=problem.lam * problem.epsilon,
        log_z=problem.log_reference + logsumexp(log_w, axis=2).sum(axis=1),
        gradients=(probabilities * (-y * signs * expit(-margin))).sum(axis=2) / problem.d,
        expected_loss=(probabilities * losses).sum(axis=(1, 2)) / problem.d,
        expected_cost=(probabilities * flips).sum(axis=(1, 2)) / problem.d,
    )
