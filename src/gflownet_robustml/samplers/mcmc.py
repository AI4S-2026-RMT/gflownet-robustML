"""Metropolis MCMC over perturbations, with individual and joint bit-flip moves.

``chains`` independent chains run for every clean observation. A transition proposes flipping
either one uniformly chosen bit ("individual") or, with probability ``joint_probability``, a
uniformly chosen set of ``joint_size`` bits at once ("joint"). Both are symmetric proposals, so
a move is accepted with probability ``min(1, exp(log_weight(new) - log_weight(old)))``; the
unknown normalizing constant cancels. The mixture of symmetric kernels leaves the target
distribution invariant.

* Chain starts (``init``, no cost): ``"random"`` draws every chain uniformly at random;
  ``"clean"`` starts every chain at its observation's clean input; ``"mixed"`` starts half the
  chains of each observation at the clean input and half at random. The start does not change
  the stationary distribution, only burn-in. Defaults to ``"mixed"``, which is a good compromise
  between ``"random"`` and ``"clean"``.
* Chains keep their state for the sampler's lifetime.
  Calling ``update`` with a new predictor re-evaluates the weights of the current states
  (``N * chains`` loss evaluations) and continues from where the chains are: this is the reuse
  across predictor updates. A fresh start is simply a new sampler.
* ``update`` runs ``steps_per_update`` transitions (the burn-in when called first).
* ``sample`` continues the chains and returns **every** visited state, rejections included, so
  the samples are correlated, not independent. ``num_samples`` must be a multiple of
  ``chains``; each chain contributes ``num_samples / chains`` consecutive states.
* Every proposal costs one loss evaluation (``N * chains`` per transition), charged
  automatically. Finite burn-in is not a convergence guarantee.

Only valid for binary +-1 choices.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from gflownet_robustml.problems.base import Array, IntArray, Problem
from gflownet_robustml.samplers.base import Sampler, Samples


class MetropolisSampler(Sampler):
    def __init__(
        self,
        problem: Problem,
        rng: np.random.Generator,
        chains: int = 8,
        steps_per_update: int = 16,
        joint_probability: float = 0.0,
        joint_size: int = 3,
        init: Literal["random", "clean", "mixed"] = "mixed",
    ) -> None:
        d = problem.num_choices
        if chains < 1 or steps_per_update < 0:
            raise ValueError("need chains >= 1 and steps_per_update >= 0")
        if init not in ("random", "clean", "mixed"):
            raise ValueError(f"init must be 'random', 'clean' or 'mixed', got {init!r}")
        if init == "mixed" and chains < 2:
            raise ValueError("init='mixed' needs at least 2 chains")
        if not 0.0 <= joint_probability <= 1.0:
            raise ValueError("joint_probability must lie in [0, 1]")
        if not 1 <= joint_size <= d:
            raise ValueError(f"joint_size must lie in [1, {d}]")
        super().__init__(problem, rng)
        self.chains = chains
        self.steps_per_update = steps_per_update
        self.joint_probability = joint_probability
        self.joint_size = joint_size
        self.init = init
        n = problem.num_observations
        self._x: IntArray = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n * chains, d))
        self._obs = np.repeat(np.arange(n), chains)
        if init != "random":
            n_clean = chains if init == "clean" else chains // 2
            from_clean = np.tile(np.arange(chains) < n_clean, n)
            clean = np.asarray(problem.clean_inputs, dtype=np.int8)
            self._x[from_clean] = clean[self._obs[from_clean]]
        self._theta: Array | None = None
        self._log_weight: Array | None = None  # at the current states and theta
        self._proposed = 0
        self._accepted = 0

    # ------------------------------------------------------------------ diagnostics

    @property
    def states(self) -> IntArray:
        """Current chain states, shape ``(N, chains, num_choices)`` (a copy)."""
        n = self.problem.num_observations
        return self._x.reshape(n, self.chains, -1).copy()

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposals accepted since construction."""
        return self._accepted / self._proposed if self._proposed else float("nan")

    # ------------------------------------------------------------------ sampler interface

    def update(self, theta: Array) -> None:
        self._sync(theta)
        for _ in range(self.steps_per_update):
            self._step(theta)

    def sample(self, theta: Array, num_samples: int) -> Samples:
        if num_samples % self.chains:
            raise ValueError(f"num_samples must be a multiple of chains={self.chains}")
        self._sync(theta)
        n, c = self.problem.num_observations, self.chains
        steps = num_samples // c
        visited = np.empty((steps, n * c, self._x.shape[1]), dtype=np.int8)
        for t in range(steps):
            self._step(theta)
            visited[t] = self._x
        # (steps, N, chains, d) -> (N, steps * chains, d)
        x = visited.reshape(steps, n, c, -1).transpose(1, 0, 2, 3).reshape(n, steps * c, -1)
        return Samples(x=x)

    # ------------------------------------------------------------------ internals

    def _sync(self, theta: Array) -> None:
        """Re-evaluate the current states' weights if the predictor changed."""
        if self._theta is None or not np.array_equal(self._theta, theta):
            self._log_weight = self.problem.log_weight(theta, self._obs, self._x)
            self._theta = np.array(theta, copy=True)

    def _proposal_masks(self, size: int) -> np.ndarray:
        """Boolean ``(size, d)`` mask of the bits to flip: 1 bit, or ``joint_size`` bits."""
        d = self._x.shape[1]
        sizes = np.where(self.rng.random(size) < self.joint_probability, self.joint_size, 1)
        ranks = self.rng.random((size, d)).argsort(axis=1).argsort(axis=1)
        return ranks < sizes[:, None]

    def _step(self, theta: Array) -> None:
        assert self._log_weight is not None
        proposal = np.where(self._proposal_masks(len(self._x)), -self._x, self._x)
        log_weight = self.problem.log_weight(theta, self._obs, proposal)
        accept = np.log(self.rng.random(len(self._x))) < log_weight - self._log_weight
        self._x = np.where(accept[:, None], proposal, self._x)
        self._log_weight = np.where(accept, log_weight, self._log_weight)
        self._proposed += len(accept)
        self._accepted += int(accept.sum())
