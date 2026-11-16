"""Exact coordinatewise sampling for separable problems (spec: ``gamma = 0`` baseline).

When ``log_weight`` is a sum of per-bit terms, the target is a product of independent bits, and
each bit's flip probability follows from a single-bit flip of the clean input:

    log_weight(flip bit j) - log_weight(clean) = log [P(flipped) / P(unflipped)],
    so  P(flip j) = sigmoid(gain_j).

This needs ``d + 1`` loss evaluations per observation (charged automatically), then draws exact
independent samples for free. Only valid for binary +-1 choices and ``problem.separable``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from gflownet_robustml.problems.base import Array, Problem
from gflownet_robustml.samplers.base import Sampler, Samples


class ExactIndependentSampler(Sampler):
    def __init__(self, problem: Problem, rng: np.random.Generator) -> None:
        if not problem.separable:
            raise ValueError("exact independent sampling needs a separable problem (gamma = 0)")
        super().__init__(problem, rng)
        self._theta: Array | None = None
        self._flip_probability: Array | None = None  # (N, num_choices)

    def update(self, theta: Array) -> None:
        """Compute the exact per-bit flip probabilities at ``theta`` (once per distinct theta)."""
        if self._theta is not None and np.array_equal(self._theta, theta):
            return
        clean = self.problem.clean_inputs
        n, d = clean.shape
        # row r*(d+1) is the clean input of observation r; row r*(d+1)+1+j has bit j flipped
        candidates = np.repeat(clean[:, None, :], d + 1, axis=1)
        candidates[:, 1 + np.arange(d), np.arange(d)] *= -1
        obs = np.repeat(np.arange(n), d + 1)
        log_w = self.problem.log_weight(theta, obs, candidates.reshape(-1, d)).reshape(n, d + 1)
        self._flip_probability = expit(log_w[:, 1:] - log_w[:, :1])
        self._theta = np.array(theta, copy=True)

    def sample(self, theta: Array, num_samples: int) -> Samples:
        self.update(theta)
        assert self._flip_probability is not None
        flip = self.rng.random(
            (*self._flip_probability.shape[:1], num_samples, self.problem.num_choices)
        )
        flipped = flip < self._flip_probability[:, None, :]
        x = np.where(flipped, -1, 1).astype(np.int8) * self.problem.clean_inputs[:, None, :]
        return Samples(x=x)
