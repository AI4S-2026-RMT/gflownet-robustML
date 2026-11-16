"""Common interface of all adversarial samplers (exact, importance, MCMC, GFlowNet).

Every sampler targets, for each clean observation ``i``, the Gibbs distribution
``P*(x | i, theta) proportional to exp(problem.log_weight(theta, i, x))`` over perturbations.
A sampler receives a ``CountingProblem`` (see ``metrics.cost``): it can evaluate weights and
gradients, which are then charged automatically, but it cannot enumerate perturbations.

Workflow used by the benchmark runner::

    sampler = Sampler(problem, rng, ...)     # construction cost is charged too
    sampler.update(theta)                    # one adaptation step towards the target at theta
    samples = sampler.sample(theta, 64)      # S draws per observation
    G_hat = estimate_gradients(problem, theta, samples)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from gflownet_robustml.problems.base import Array, IntArray, Problem


@dataclass(frozen=True)
class Samples:
    """``S`` perturbations for each of the ``N`` observations, with optional weights.

    ``log_weights`` are *unnormalized* log importance weights ``(N, S)``; ``None`` means the
    samples are (approximately) draws from the target and are weighted equally.
    """

    x: IntArray  # (N, S, num_choices)
    log_weights: Array | None = None  # (N, S)

    @property
    def weights(self) -> Array:
        """Self-normalized weights ``(N, S)``; each row sums to one."""
        n, s = self.x.shape[:2]
        if self.log_weights is None:
            return np.full((n, s), 1.0 / s)
        return softmax(self.log_weights, axis=1)


class Sampler(ABC):
    """Base class: holds the (cost-counting) problem and the random generator."""

    def __init__(self, problem: Problem, rng: np.random.Generator) -> None:
        self.problem = problem
        self.rng = rng

    def update(self, theta: Array) -> None:  # noqa: B027 - intentionally optional
        """One adaptation step towards the target at ``theta`` (train, advance chains, ...).

        Stateless samplers need not override this.
        """

    @abstractmethod
    def sample(self, theta: Array, num_samples: int) -> Samples:
        """Draw ``num_samples`` perturbations per observation for predictor ``theta``."""
