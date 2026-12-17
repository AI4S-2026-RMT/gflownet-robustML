"""One independent sampler per observation: the "no sharing" ablation of the shared GFlowNet.

The GFlowNet is one network shared by all observations, so what it learns on one review
can transfer to the others. To measure what that sharing is worth, :class:`PerObservationSampler`
builds a separate inner sampler for every observation, each on an :class:`ObservationView` of
the problem (``N = 1``). Costs flow through the same counting problem, so they are charged
exactly as for a shared sampler. For a matched budget, give each inner GFlowNet ``1 / N`` of the
shared network's training trajectories per predictor (fewer updates or a smaller batch).

The inner sampler is a hydra partial (``_partial_: true``) called with ``problem`` and ``rng``;
each observation gets its own generator spawned from the outer one, in observation order.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gflownet_robustml.problems.base import Array, CategoricalProblem, IntArray
from gflownet_robustml.samplers.base import Sampler, Samples


class ObservationView:
    """Observation ``index`` of a categorical problem, seen as a problem with one observation."""

    def __init__(self, problem: CategoricalProblem, index: int) -> None:
        if not 0 <= index < problem.num_observations:
            raise ValueError(f"observation {index} out of range")
        self._problem = problem
        self._index = index

    def _obs(self, obs: IntArray) -> IntArray:
        obs = np.asarray(obs)
        if np.any(obs != 0):
            raise ValueError("an observation view only has observation 0")
        return np.full(len(obs), self._index, dtype=np.int64)

    @property
    def num_observations(self) -> int:
        return 1

    @property
    def num_choices(self) -> int:
        return self._problem.num_choices

    @property
    def num_parameters(self) -> int:
        return self._problem.num_parameters

    @property
    def clean_inputs(self) -> IntArray:
        return self._problem.clean_inputs[[self._index]]

    @property
    def observation_features(self) -> Array:
        return self._problem.observation_features[[self._index]]

    @property
    def separable(self) -> bool:
        return self._problem.separable

    @property
    def lam(self) -> float:
        return self._problem.lam

    @property
    def epsilon(self) -> float:
        return self._problem.epsilon

    @property
    def log_reference(self) -> float:
        return self._problem.log_reference

    @property
    def arity(self) -> IntArray:
        return self._problem.arity[[self._index]]

    @property
    def max_changes(self) -> IntArray:
        return self._problem.max_changes[[self._index]]

    def loss(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        return self._problem.loss(theta, self._obs(obs), x)

    def change_cost(self, obs: IntArray, x: IntArray) -> Array:
        return self._problem.change_cost(self._obs(obs), x)

    def log_weight(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        return self._problem.log_weight(theta, self._obs(obs), x)

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        return self._problem.loss_gradient(theta, self._obs(obs), x)


class PerObservationSampler(Sampler):
    """A separate ``inner`` sampler for every observation; draws are concatenated in order."""

    def __init__(
        self,
        problem: CategoricalProblem,
        rng: np.random.Generator,
        inner: Callable[..., Sampler],
    ) -> None:
        super().__init__(problem, rng)
        streams = rng.spawn(problem.num_observations)
        self.samplers = [
            inner(problem=ObservationView(problem, i), rng=stream)
            for i, stream in enumerate(streams)
        ]

    def update(self, theta: Array) -> None:
        for sampler in self.samplers:
            sampler.update(theta)

    def sample(self, theta: Array, num_samples: int) -> Samples:
        parts = [sampler.sample(theta, num_samples) for sampler in self.samplers]
        x = np.concatenate([p.x for p in parts])
        weighted = [p.log_weights is not None for p in parts]
        if not any(weighted):
            return Samples(x=x)
        if not all(weighted):
            raise ValueError("inner samplers disagree on whether draws are weighted")
        return Samples(x=x, log_weights=np.concatenate([p.log_weights for p in parts]))  # type: ignore[misc]

    def log_probability(self, obs: IntArray, x: IntArray) -> Array:
        """Exact policy probabilities, if the inner samplers provide them."""
        obs, x = np.asarray(obs), np.asarray(x)
        out = np.empty(len(obs))
        for i in np.unique(obs):
            rows = obs == i
            out[rows] = self.samplers[int(i)].log_probability(np.zeros(rows.sum(), int), x[rows])  # type: ignore[attr-defined]
        return out
