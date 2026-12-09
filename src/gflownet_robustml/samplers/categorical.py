"""Importance sampling and Metropolis MCMC for categorical problems with a change budget.

Perturbations are option vectors (see :class:`~gflownet_robustml.problems.base.CategoricalProblem`):
site ``j`` of observation ``i`` takes a value in ``{0, ..., arity[i, j] - 1}``, ``0`` is clean, and
at most ``max_changes[i]`` sites may be nonzero. These samplers are the categorical counterparts
of ``importance.py`` and ``mcmc.py``; the binary samplers stay specialised to +-1 bit flips.

* :class:`UniformLegalProposal` draws exactly uniformly from each observation's legal set. A
  suffix count ``C[j, b]`` (completions of sites ``j..d-1`` using at most ``b`` changes) gives
  each site's conditional change probability, so no rejection is needed even when the budget is
  tiny compared with the number of sites.
* :class:`CategoricalImportanceSampler` self-normalizes ``R / q`` with that uniform ``q``.
* :class:`CategoricalMetropolisSampler` runs persistent chains with a symmetric single-site
  proposal: a uniform site among those with more than one option, set to a uniform *different*
  option. Proposals that exceed the budget have target weight zero and are rejected without a
  loss evaluation.
"""

from __future__ import annotations

import numpy as np

from gflownet_robustml.problems.base import Array, CategoricalProblem, IntArray
from gflownet_robustml.samplers.base import Sampler, Samples


class UniformLegalProposal:
    """Exact uniform distribution over every observation's legal option vectors."""

    def __init__(self, arity: IntArray, max_changes: IntArray) -> None:
        self.arity = np.asarray(arity, dtype=np.int64)
        self.max_changes = np.asarray(max_changes, dtype=np.int64)
        n, d = self.arity.shape
        budget = int(self.max_changes.max(initial=0))
        # log_count[i, j, b] = log #legal completions of sites j..d-1 with at most b changes left
        log_count = np.zeros((n, d + 1, budget + 1))
        log_alternatives = np.log(np.maximum(self.arity - 1, 0).astype(np.float64))
        with np.errstate(divide="ignore"):
            for j in range(d - 1, -1, -1):
                change = log_alternatives[:, j, None] + log_count[:, j + 1, :-1]
                log_count[:, j, 1:] = np.logaddexp(log_count[:, j + 1, 1:], change)
                log_count[:, j, 0] = log_count[:, j + 1, 0]
        self._log_count = log_count
        self._log_alternatives = log_alternatives

    @property
    def log_support_size(self) -> Array:
        """``log |legal set|`` per observation, ``(N,)``; ``log q = -log_support_size``."""
        return self._log_count[np.arange(len(self.arity)), 0, self.max_changes]

    def draw(self, obs: IntArray, rng: np.random.Generator) -> IntArray:
        """One uniform legal vector per entry of ``obs``, shape ``(B, d)``."""
        obs = np.asarray(obs)
        b, d = len(obs), self.arity.shape[1]
        x = np.zeros((b, d), dtype=np.int64)
        left = self.max_changes[obs].copy()
        rows = np.arange(b)
        for j in range(d):
            with np.errstate(divide="ignore", invalid="ignore"):
                log_change = (
                    self._log_alternatives[obs, j]
                    + self._log_count[obs, j + 1, np.maximum(left - 1, 0)]
                    - self._log_count[obs, j, left]
                )
            change = (left > 0) & (rng.random(b) < np.exp(np.where(left > 0, log_change, -np.inf)))
            # among the arity - 1 alternatives, uniformly
            alternatives = np.maximum(self.arity[obs, j] - 1, 1)
            x[rows, j] = np.where(change, 1 + rng.integers(0, alternatives), 0)
            left -= change
        return x


class CategoricalImportanceSampler(Sampler):
    """Self-normalized importance sampling with the uniform legal proposal.

    Each call evaluates the loss on every draw (``N * S`` evaluations). The proposal ignores the
    target, so the effective sample size collapses when the target is concentrated.
    """

    def __init__(self, problem: CategoricalProblem, rng: np.random.Generator) -> None:
        super().__init__(problem, rng)
        self.proposal = UniformLegalProposal(problem.arity, problem.max_changes)

    def sample(self, theta: Array, num_samples: int) -> Samples:
        n, d = self.problem.num_observations, self.problem.num_choices
        obs = np.repeat(np.arange(n), num_samples)
        x = self.proposal.draw(obs, self.rng)
        log_q = -self.proposal.log_support_size[obs]
        log_w = self.problem.log_weight(theta, obs, x) - log_q
        return Samples(x=x.reshape(n, num_samples, d), log_weights=log_w.reshape(n, num_samples))


class CategoricalMetropolisSampler(Sampler):
    """Persistent single-site Metropolis chains, ``chains`` per observation.

    Chains start at the clean input, which is always legal, and keep their state for the
    sampler's lifetime (reuse across predictors; a fresh start is a new sampler). ``update``
    re-evaluates the current states when ``theta`` changes (``N * chains`` evaluations), then
    runs ``steps_per_update`` transitions. ``sample`` continues the chains and returns every
    visited state, rejections included; ``num_samples`` must be a multiple of ``chains``. Each
    proposal within the budget costs one loss evaluation. Finite burn-in guarantees nothing.
    """

    def __init__(
        self,
        problem: CategoricalProblem,
        rng: np.random.Generator,
        chains: int = 8,
        steps_per_update: int = 16,
    ) -> None:
        if chains < 1 or steps_per_update < 0:
            raise ValueError("need chains >= 1 and steps_per_update >= 0")
        super().__init__(problem, rng)
        self.chains = chains
        self.steps_per_update = steps_per_update
        n, d = problem.num_observations, problem.num_choices
        self._obs = np.repeat(np.arange(n), chains)
        self._x: IntArray = np.zeros((n * chains, d), dtype=np.int64)
        self._arity = np.asarray(problem.arity)[self._obs]
        self._budget = np.asarray(problem.max_changes)[self._obs]
        self._theta: Array | None = None
        self._log_weight: Array | None = None
        self._proposed = 0
        self._accepted = 0

    @property
    def states(self) -> IntArray:
        """Current chain states, ``(N, chains, d)`` (a copy)."""
        return self._x.reshape(self.problem.num_observations, self.chains, -1).copy()

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposals accepted since construction (budget violations count)."""
        return self._accepted / self._proposed if self._proposed else float("nan")

    def update(self, theta: Array) -> None:
        self._sync(theta)
        for _ in range(self.steps_per_update):
            self._step(theta)

    def sample(self, theta: Array, num_samples: int) -> Samples:
        if num_samples % self.chains:
            raise ValueError(f"num_samples must be a multiple of chains={self.chains}")
        self._sync(theta)
        n, c, d = self.problem.num_observations, self.chains, self.problem.num_choices
        steps = num_samples // c
        visited = np.empty((steps, n * c, d), dtype=np.int64)
        for t in range(steps):
            self._step(theta)
            visited[t] = self._x
        x = visited.reshape(steps, n, c, d).transpose(1, 0, 2, 3).reshape(n, steps * c, d)
        return Samples(x=x)

    def _sync(self, theta: Array) -> None:
        if self._theta is None or not np.array_equal(self._theta, theta):
            self._log_weight = self.problem.log_weight(theta, self._obs, self._x)
            self._theta = np.array(theta, copy=True)

    def _step(self, theta: Array) -> None:
        assert self._log_weight is not None
        rows = np.arange(len(self._x))
        movable = self._arity > 1
        # uniform site among the movable ones (rows without any never move)
        site = np.where(movable, self.rng.random(movable.shape), -1.0).argmax(axis=1)
        can_move = movable.any(axis=1)
        arity = self._arity[rows, site]
        shift = self.rng.integers(1, np.maximum(arity, 2))
        proposal = self._x.copy()
        proposal[rows, site] = np.where(can_move, (self._x[rows, site] + shift) % arity, 0)
        proposal = np.where(can_move[:, None], proposal, self._x)
        legal = can_move & (np.count_nonzero(proposal, axis=1) <= self._budget)
        new = self._log_weight.copy()
        if legal.any():
            new[legal] = self.problem.log_weight(theta, self._obs[legal], proposal[legal])
        accept = legal & (np.log(self.rng.random(len(rows))) < new - self._log_weight)
        self._x = np.where(accept[:, None], proposal, self._x)
        self._log_weight = np.where(accept, new, self._log_weight)
        self._proposed += len(rows)
        self._accepted += int(accept.sum())
