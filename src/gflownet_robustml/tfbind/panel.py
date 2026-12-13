"""Same-class conditional Gibbs laws for a fixed set of observed anchors."""

from __future__ import annotations

from itertools import combinations, product
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.special import expit

from gflownet_robustml.problems.base import Array, IntArray

from .data import one_hot


def edits(radius: int, length: int) -> IntArray:
    if radius not in (1, 2, 3):
        raise ValueError("Choose one, two or three substitutions")
    return np.array(
        sorted(
            [0]
            + [
                sum(v * b for v, b in zip(values, sites, strict=True))
                for k in range(1, radius + 1)
                for sites in combinations(4 ** np.arange(length - 1, -1, -1), k)
                for values in product((1, 2, 3), repeat=k)
            ]
        ),
        dtype=np.int64,
    )


class Panel:
    """Only measured labels enter this object. An index of -1 means missing."""

    def __init__(
        self,
        ids: IntArray,
        y: IntArray,
        x: Array,
        anchors: IntArray,
        radius: int,
        lam: float,
        epsilon: float,
        length: int,
    ):
        start = perf_counter()
        if min(lam, epsilon) <= 0 or not np.isin(y, [-1, 1]).all() or not len(anchors):
            raise ValueError("Invalid transport parameters, labels or anchors")
        self.num_choices, self.num_observations = length, len(anchors)
        self.powers = 4 ** np.arange(length - 1, -1, -1)
        self.num_parameters = x.shape[1]
        self.lam, self.epsilon = lam, epsilon
        self.separable = False
        self.log_reference = -np.log(2 * 4**length)
        self.x, self.y = x, y
        self.ids, self.anchors, self.radius = ids, anchors, radius
        self.lookup = np.full(4**length, -1, dtype=np.int32)
        self.lookup[ids] = np.arange(len(ids))
        self.start = self.lookup[anchors]
        if (self.start < 0).any():
            raise ValueError("Unmeasured anchor")
        self.clean_inputs = np.zeros((len(anchors), length), dtype=np.int64)
        self.arity = np.full_like(self.clean_inputs, 4)
        self.max_changes = np.full(len(anchors), radius)
        self.observation_features = np.column_stack(
            [one_hot(anchors, length), y[self.start].astype(float)]
        )
        self.edits = edits(radius, length)
        candidates = self.lookup[anchors[:, None] ^ self.edits]
        self.valid = (candidates >= 0) & (y[candidates.clip(min=0)] == y[self.start, None])
        self.rows, self.cols = np.nonzero(self.valid)
        self.targets = candidates[self.rows, self.cols]
        self.counts = np.bincount(self.rows)
        self.bounds = np.r_[0, self.counts.cumsum()]
        distance = np.count_nonzero((self.edits[:, None] // self.powers) & 3, axis=1)
        self.prior = -distance[self.cols] / (length * epsilon)
        self.setup = perf_counter() - start

    def endpoints(self, obs: IntArray, actions: IntArray) -> IntArray:
        index = self.lookup[self.anchors[obs] ^ (actions @ self.powers)]
        if (
            (index < 0).any()
            or (self.y[index] != self.y[self.start[obs]]).any()
            or (np.count_nonzero(actions, axis=1) > self.max_changes[obs]).any()
        ):
            raise ValueError("Invalid terminal state")
        return index

    def losses(self, theta: Array, ids: IntArray) -> Array:
        return np.logaddexp(0.0, -self.y[ids] * (self.x[ids] @ theta))

    def gradients(self, theta: Array, ids: IntArray) -> Array:
        x, y = self.x[ids], self.y[ids]
        return (-y * expit(-y * (x @ theta)))[..., None] * x

    def loss(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        return self.losses(theta, self.endpoints(obs, x))

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        return self.gradients(theta, self.endpoints(obs, x))

    def change_cost(self, obs: IntArray, x: IntArray) -> Array:
        return np.count_nonzero(x, axis=1) / self.num_choices

    def log_weight(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        return (self.loss(theta, obs, x) / self.lam - self.change_cost(obs, x)) / self.epsilon


class Exact:
    """Sparse row reductions; shared endpoints need just one loss and derivative."""

    def __init__(self, p: Panel):
        self.p = p
        self.unique, self.inverse = np.unique(p.targets, return_inverse=True)

    def probabilities(self, theta: Array) -> Array:
        """Normalized exact probabilities in flat endpoint order."""
        p = self.p
        z = p.losses(theta, self.unique)[self.inverse] / (p.lam * p.epsilon) + p.prior
        z = np.exp(z - np.maximum.reduceat(z, p.bounds[:-1])[p.rows])
        z /= np.add.reduceat(z, p.bounds[:-1])[p.rows]
        return z

    def gradient(self, theta: Array) -> Array:
        p = self.p
        z = self.probabilities(theta)
        probs = csr_matrix((z, self.inverse, p.bounds), shape=(len(p.anchors), len(self.unique)))
        return probs @ p.gradients(theta, self.unique)


class Prefix:
    """Compile legal children for every possible edit prefix, independently of theta."""

    def __init__(self, p: Panel):
        self.levels = []
        self.powers = p.powers
        for stride in self.powers:
            # A child is allowed if any measured legal endpoint has that child prefix.
            q = p.edits // stride
            unique, idx = np.unique(q, return_index=True)
            allowed = np.logical_or.reduceat(p.valid, idx, axis=1)
            parents, inverse = np.unique(unique // 4, return_inverse=True)
            table = np.zeros((len(p.anchors), len(parents), 4), dtype=bool)
            table[:, inverse, unique % 4] = allowed
            self.levels.append((parents, table))

    def options(self, obs: IntArray, prefix: IntArray, site: int) -> NDArray[np.bool_]:
        parents, table = self.levels[site]
        key = prefix @ self.powers[len(self.powers) - site :]
        # Scoring an arbitrary path can visit an impossible prefix.
        pos = np.minimum(np.searchsorted(parents, key), len(parents) - 1)
        return table[obs, pos] & (parents[pos] == key)[:, None]
