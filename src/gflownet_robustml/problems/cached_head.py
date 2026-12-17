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


class CachedMLPHeadProblem(CachedHeadProblem):
    """Non-convex head on the same cached features: a linear term plus one tanh hidden layer.

    The logit is ``phi @ a + v @ tanh(W @ phi)`` with ``theta = [a, W (row-major), v]`` of size
    ``(hidden + 1) * p + hidden``. The product ``v * tanh(W phi)`` makes the loss non-convex in
    ``theta``, which the linear head (:class:`CachedHeadProblem`) is not. Started from
    :meth:`initial_parameters` it is exactly the linear head ``a``, so both heads begin at the
    same predictor and differ only in what training can reach. The hidden layer
    sees the intercept column of ``phi`` like every other feature. Everything else (legal
    variants, change cost, target) is inherited unchanged.
    """

    def __init__(self, *args, hidden: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if hidden < 1:
            raise ValueError("need hidden >= 1")
        self.hidden = int(hidden)

    @property
    def num_features(self) -> int:
        return self._features.shape[1]

    @property
    def num_parameters(self) -> int:
        return (self.hidden + 1) * self.num_features + self.hidden

    def initial_parameters(
        self, linear: ArrayLike, rng: np.random.Generator, scale: float, output_scale: float
    ) -> Array:
        """Parameters whose predictor is exactly the linear head ``linear``.

        The hidden units come in mirrored pairs: equal rows of ``W ~ N(0, scale^2 / p)`` and
        output weights ``+output_scale`` and ``-output_scale``. Their outputs cancel at the start,
        while ``W`` gets gradients from the first step; with ``v = 0`` instead it would get none
        until ``v`` grows, and the hidden layer would stay almost unused in a short run.
        """
        p, h = self.num_features, self.hidden
        linear = np.asarray(linear, dtype=np.float64)
        if linear.shape != (p,):
            raise ValueError(f"need a linear head of size {p}")
        if h % 2 or output_scale <= 0:
            raise ValueError("a mirrored start needs an even hidden size and output_scale > 0")
        half = rng.normal(scale=scale / np.sqrt(p), size=(h // 2, p))
        v = np.concatenate([np.full(h // 2, output_scale), np.full(h // 2, -output_scale)])
        return np.concatenate([linear, np.vstack([half, half]).ravel(), v])

    def _unpack(self, theta: Array) -> tuple[Array, Array, Array]:
        p, h = self.num_features, self.hidden
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.num_parameters,):
            raise ValueError(f"expected theta of size {self.num_parameters}")
        return theta[:p], theta[p : p + h * p].reshape(h, p), theta[p + h * p :]

    def _logits(self, theta: Array, obs: IntArray, x: IntArray) -> tuple[Array, Array, Array]:
        a, w, v = self._unpack(theta)
        phi = self.features(obs, x)
        hidden = np.tanh(phi @ w.T)
        return phi @ a + hidden @ v, phi, hidden

    def loss(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        logits, _, _ = self._logits(theta, obs, x)
        return np.logaddexp(0.0, (1 - 2 * self._labels[np.asarray(obs)]) * logits)

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        _, _, v = self._unpack(theta)
        logits, phi, hidden = self._logits(theta, obs, x)
        residual = expit(logits) - self._labels[np.asarray(obs)]  # d loss / d logit
        back = residual[:, None] * (1 - hidden**2) * v  # d loss / d (W phi), (B, h)
        grad_w = back[:, :, None] * phi[:, None, :]
        return np.concatenate(
            [residual[:, None] * phi, grad_w.reshape(len(phi), -1), residual[:, None] * hidden],
            axis=1,
        )
