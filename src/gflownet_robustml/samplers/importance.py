"""Self-normalized importance sampling with an independent bit-flip proposal.

The proposal flips each bit of the clean input independently with probability
``flip_probability``: ``q(x | x_hat) = prod_j p^[x_j != x_hat_j] (1 - p)^[x_j == x_hat_j]``.
The default ``p = 1/2`` is the uniform distribution on ``{-1, 1}^d``. Any ``0 < p < 1`` has full
support, so the weights ``R / q`` are always finite.

Samples are returned with log-weights ``log_weight - log q``; the gradient estimator
self-normalizes them. That estimator is consistent but biased at finite sample sizes, and its
effective sample size shrinks when the target is concentrated (small ``tau``). Each call to
``sample`` evaluates the loss on every draw, so costs are ``N * S`` loss evaluations.
Only valid for binary +-1 choices.
"""

from __future__ import annotations

import numpy as np

from gflownet_robustml.problems.base import Array, Problem
from gflownet_robustml.samplers.base import Sampler, Samples


class ImportanceSampler(Sampler):
    def __init__(
        self, problem: Problem, rng: np.random.Generator, flip_probability: float = 0.5
    ) -> None:
        if not 0.0 < flip_probability < 1.0:
            raise ValueError("flip_probability must lie strictly between 0 and 1 (full support)")
        super().__init__(problem, rng)
        self.flip_probability = flip_probability

    def sample(self, theta: Array, num_samples: int) -> Samples:
        clean = self.problem.clean_inputs
        n, d = clean.shape
        flipped = self.rng.random((n, num_samples, d)) < self.flip_probability
        x = np.where(flipped, -1, 1).astype(np.int8) * clean[:, None, :]
        num_flips = flipped.sum(axis=-1)
        log_q = num_flips * np.log(self.flip_probability) + (d - num_flips) * np.log1p(
            -self.flip_probability
        )
        obs = np.repeat(np.arange(n), num_samples)
        log_r = self.problem.log_weight(theta, obs, x.reshape(-1, d)).reshape(n, num_samples)
        return Samples(x=x, log_weights=log_r - log_q)
