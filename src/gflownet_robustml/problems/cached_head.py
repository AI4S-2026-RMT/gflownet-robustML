"""Logistic classification head on precomputed features of every legal categorical variant.

Observation ``i`` has ``d`` sites; site ``j`` offers ``arity[i, j]`` options, option ``0`` being
the clean value, and at most ``max_changes[i]`` sites may differ from it (a
:class:`~gflownet_robustml.problems.base.CategoricalProblem`). A frozen encoder has already
mapped every legal variant to a feature vector ``phi`` (including any intercept column), so the
predictor is a linear head ``theta`` and the loss is the binary logistic loss

    f(theta, z) = -log P(y | z) = log(1 + exp(-s * phi(z) @ theta)),   s = +1 if y = 1 else -1.

The change cost is the number of changed sites. For the IMDB encoding of the paper (Section
3.1: concatenated one-hot words divided by sqrt(2)) this equals ``||z_hat - z||^2``, the number
of replaced words. The weight is therefore ``(f - lam * changes) / (lam * eps)``.

This makes the exact reference cheap: each legal variant costs one dot product. It is the
right setting for measuring gradient accuracy against enumeration on real text. It says nothing
about the cost of the encoder, which is paid once when the features are computed.

Preconditions: ``features[i]`` has one row per legal variant of observation ``i``, in the order
of :func:`legal_states` (lexicographic, last site fastest), and its first row is the clean
variant. The full uniform reference over all example vectors is astronomically large and only
shifts ``F_eps`` by a constant, so ``log_reference`` defaults to zero; pass it if absolute
objective values matter.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit

from gflownet_robustml.problems.base import Array, IntArray


def legal_states(arity: ArrayLike, max_changes: int) -> NDArray[np.int64]:
    """Every option vector with at most ``max_changes`` nonzero entries, in lexicographic order."""
    ranges = [range(int(a)) for a in np.asarray(arity)]
    states = [x for x in itertools.product(*ranges) if np.count_nonzero(x) <= max_changes]
    return np.array(states, dtype=np.int64).reshape(len(states), len(ranges))


class CachedHeadProblem:
    """Exact categorical robust-classification problem with a linear head on cached features."""

    def __init__(
        self,
        features: Sequence[ArrayLike],
        labels: ArrayLike,
        arity: ArrayLike,
        max_changes: ArrayLike,
        lam: float,
        epsilon: float,
        log_reference: float = 0.0,
        observation_features: ArrayLike | None = None,
    ) -> None:
        self._arity = np.asarray(arity, dtype=np.int64)
        self._max_changes = np.asarray(max_changes, dtype=np.int64)
        self._labels = np.asarray(labels, dtype=np.int64)
        n, d = self._arity.shape
        if lam <= 0 or epsilon <= 0:
            raise ValueError("need lam > 0 and epsilon > 0")
        if self._arity.min(initial=1) < 1 or self._max_changes.shape != (n,):
            raise ValueError("need arity >= 1 everywhere and one change budget per observation")
        if self._max_changes.min(initial=0) < 0 or set(np.unique(self._labels)) - {0, 1}:
            raise ValueError("need nonnegative budgets and labels in {0, 1}")
        if self._labels.shape != (n,) or len(features) != n:
            raise ValueError("need one label and one feature matrix per observation")
        self.lam, self.epsilon, self.log_reference = float(lam), float(epsilon), log_reference
        self._states = [
            legal_states(a, int(c)) for a, c in zip(self._arity, self._max_changes, strict=True)
        ]
        blocks = [np.asarray(f, dtype=np.float64) for f in features]
        for states, block in zip(self._states, blocks, strict=True):
            if block.ndim != 2 or len(block) != len(states):
                raise ValueError("features[i] needs one row per legal variant of observation i")
        self._features = np.concatenate(blocks)
        # Mixed-radix codes increase along the lexicographic enumeration, so a legal variant's row
        # is found by binary search; illegal or out-of-range vectors have no matching code.
        radix = np.ones((n, d), dtype=np.int64)
        for j in range(d - 2, -1, -1):
            radix[:, j] = radix[:, j + 1] * self._arity[:, j + 1]
        self._radix = radix
        self._codes = [s @ r for s, r in zip(self._states, radix, strict=True)]
        self._offsets = np.cumsum([0] + [len(s) for s in self._states])
        clean = self._features[self._offsets[:-1]]
        self._observation_features = (
            np.column_stack([clean, self._arity / self._arity.max()])
            if observation_features is None
            else np.asarray(observation_features, dtype=np.float64)
        )

    # ------------------------------------------------------------------ Problem protocol

    @property
    def num_observations(self) -> int:
        return self._arity.shape[0]

    @property
    def num_choices(self) -> int:
        return self._arity.shape[1]

    @property
    def num_parameters(self) -> int:
        return self._features.shape[1]

    @property
    def clean_inputs(self) -> IntArray:
        return np.zeros(self._arity.shape, dtype=np.int64)

    @property
    def observation_features(self) -> Array:
        """By default the clean variant's features and the scaled site arities."""
        return self._observation_features

    @property
    def separable(self) -> bool:
        return False  # the change budget couples the sites

    @property
    def arity(self) -> IntArray:
        return self._arity

    @property
    def max_changes(self) -> IntArray:
        return self._max_changes

    @property
    def labels(self) -> IntArray:
        return self._labels

    def perturbations(self, obs: int) -> IntArray:
        """All legal variants of ``obs`` in feature-row order, ``(S_obs, num_choices)``."""
        return self._states[obs].copy()

    def variant_index(self, obs: IntArray, x: IntArray) -> NDArray[np.int64]:
        """Position of each ``x`` in ``perturbations(obs)``, ``(B,)``; raises if illegal."""
        return self._rows(obs, x) - self._offsets[np.asarray(obs)]

    def features(self, obs: IntArray, x: IntArray) -> Array:
        """Cached feature rows ``phi(z)``, ``(B, num_parameters)``."""
        return self._features[self._rows(obs, x)]

    def loss(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        logits = self.features(obs, x) @ theta
        return np.logaddexp(0.0, (1 - 2 * self._labels[np.asarray(obs)]) * logits)

    def change_cost(self, obs: IntArray, x: IntArray) -> Array:
        return np.count_nonzero(np.asarray(x), axis=1).astype(np.float64)

    def log_weight(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        cost = self.change_cost(obs, x)
        return (self.loss(theta, obs, x) - self.lam * cost) / (self.lam * self.epsilon)

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        phi = self.features(obs, x)
        return (expit(phi @ theta) - self._labels[np.asarray(obs)])[:, None] * phi

    # ------------------------------------------------------------------ internals

    def _rows(self, obs: IntArray, x: IntArray) -> NDArray[np.int64]:
        obs, x = np.asarray(obs), np.asarray(x)
        if x.shape != (len(obs), self.num_choices):
            raise ValueError(f"expected x of shape ({len(obs)}, {self.num_choices})")
        if np.any(x < 0) or np.any(x >= self._arity[obs]):
            raise ValueError("option index out of range")
        codes = np.einsum("bj,bj->b", x, self._radix[obs])
        rows = np.empty(len(obs), dtype=np.int64)
        for i in np.unique(obs):
            mask = obs == i
            local = np.searchsorted(self._codes[i], codes[mask])
            local = np.minimum(local, len(self._codes[i]) - 1)
            if np.any(self._codes[i][local] != codes[mask]):
                raise ValueError("perturbation exceeds the change budget")
            rows[mask] = self._offsets[i] + local
        return rows
