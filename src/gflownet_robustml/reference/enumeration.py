"""Exact adversarial distributions, robust objective and gradients by full enumeration.

For every observation ``i`` this lists all ``S = |Xi(z_i)|`` allowed perturbations and computes

* ``P*(x | i) = R(x | i) / Z(i)`` with ``log Z(i) = log nu + logsumexp_x log_weight``,
* ``G_i = E_{P*}[grad_theta f]``, ``E_{P*}[f]`` and ``E_{P*}[cost]``,
* ``F_eps(theta) = lam * eps / N * sum_i log Z(i)``.

Cost is ``O(N * S)``, so this only works for small problems (``2**d`` perturbations here).
Evaluation code only: samplers must work from ``Problem`` and never see these results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from gflownet_robustml.problems.base import Array, EnumerableProblem, IntArray

MAX_ENUMERATED_PERTURBATIONS = 2**20


@dataclass(frozen=True)
class ConditionalDistribution:
    """The exact distribution ``P*(. | obs, theta)`` over all allowed perturbations."""

    perturbations: IntArray  # (S, num_choices)
    probabilities: Array  # (S,), sums to one
    log_z: float  # log of the normalizing constant, including the reference nu


@dataclass(frozen=True)
class ExactReference:
    """Exact statistics of the robust problem at one predictor ``theta``."""

    theta: Array  # (p,)
    lam_epsilon: float  # lambda * epsilon
    log_z: Array  # (N,) log Z_theta(z_i)
    gradients: Array  # (N, p) G_i = E_{P*(.|z_i)}[grad_theta f]
    expected_loss: Array  # (N,) E_{P*(.|z_i)}[f]
    expected_cost: Array  # (N,) E_{P*(.|z_i)}[change cost]

    @property
    def objective(self) -> float:
        """``F_eps(theta)``."""
        return float(self.lam_epsilon * self.log_z.mean())

    @property
    def average_gradient(self) -> Array:
        """``grad_theta F_eps(theta) = mean_i G_i``, shape ``(p,)``."""
        return self.gradients.mean(axis=0)


def conditional_distribution(
    problem: EnumerableProblem, theta: Array, obs: int
) -> ConditionalDistribution:
    """Exact ``P*(. | obs, theta)`` for one observation."""
    x = problem.perturbations(obs)
    if len(x) > MAX_ENUMERATED_PERTURBATIONS:
        raise ValueError(f"refusing to enumerate {len(x)} perturbations (limit above)")
    log_w = problem.log_weight(theta, np.full(len(x), obs), x)
    lse = float(np.asarray(logsumexp(log_w)))
    return ConditionalDistribution(x, np.exp(log_w - lse), problem.log_reference + lse)


def enumerate_reference(problem: EnumerableProblem, theta: Array) -> ExactReference:
    """Exact statistics for all observations at ``theta``."""
    n = problem.num_observations
    log_z = np.empty(n)
    gradients = np.empty((n, problem.num_parameters))
    expected_loss = np.empty(n)
    expected_cost = np.empty(n)
    for i in range(n):
        dist = conditional_distribution(problem, theta, i)
        x, probs = dist.perturbations, dist.probabilities
        obs = np.full(len(x), i)
        log_z[i] = dist.log_z
        gradients[i] = probs @ problem.loss_gradient(theta, obs, x)
        expected_loss[i] = probs @ problem.loss(theta, obs, x)
        expected_cost[i] = probs @ problem.change_cost(obs, x)
    return ExactReference(
        theta=np.asarray(theta, dtype=np.float64),
        lam_epsilon=problem.lam * problem.epsilon,
        log_z=log_z,
        gradients=gradients,
        expected_loss=expected_loss,
        expected_cost=expected_cost,
    )
