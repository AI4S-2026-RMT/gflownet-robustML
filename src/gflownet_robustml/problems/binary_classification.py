"""Controlled classification with binary measurements (spec: ``docs/spec_6_1.md``).

Measurements ``x`` and outcomes ``y`` are +-1 vectors of length ``d``. An adversary may flip
measurements of a clean input but never the labels. The predictor ``theta`` in ``[-2, 2]^d`` has
one weight per outcome, and measurements interact through a signed graph ``A`` with strength
``gamma``.

Code conventions
----------------
* ``tau = d * lam * eps``. The unnormalized log-weight of a perturbation ``x`` of ``x_hat`` is
  ``(sum_j loss_j(x) - lam * flips(x, x_hat)) / tau``.
* The uniform reference ``nu = 4**-d`` (over all ``(x, y)``) is the same for every perturbation
  of a given observation, so it cancels in all conditional probabilities and is *not* part of
  ``log_weight``. It is exposed as ``log_reference`` for when the objective value is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from gflownet_robustml.problems.base import Array, IntArray

THETA_BOUND = 2.0
GRAPH_DEGREE = 4
_MAX_GRAPH_ATTEMPTS = 100_000


def _log_sigmoid(a: Array) -> Array:
    """Numerically stable ``log(1 / (1 + exp(-a)))``."""
    return -np.logaddexp(0.0, -a)


def sample_regular_graph_edges(d: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Edges ``(2d, 2)`` of a uniformly random simple 4-regular graph on ``d`` labeled vertices.

    Pairing (configuration) model with rejection: give each vertex four half-edges, match all
    ``4d`` half-edges uniformly at random, and retry if the result has a loop or a repeated edge.
    Every simple 4-regular graph arises from exactly ``(4!)**d`` pairings, so conditioning on
    simplicity makes the accepted graph exactly uniform. The acceptance probability tends to
    ``exp(-15/4)`` (about 2%) as ``d`` grows, i.e. ~40 cheap attempts on average, independent of
    ``d``.
    """
    stubs = np.repeat(np.arange(d), GRAPH_DEGREE)
    for _ in range(_MAX_GRAPH_ATTEMPTS):
        pairs = rng.permutation(stubs).reshape(-1, 2)
        pairs.sort(axis=1)
        if (pairs[:, 0] == pairs[:, 1]).any():
            continue  # loop
        if len(np.unique(pairs[:, 0] * d + pairs[:, 1])) < len(pairs):
            continue  # repeated edge
        return pairs
    raise RuntimeError(  # pragma: no cover - essentially impossible
        f"no simple {GRAPH_DEGREE}-regular graph found in {_MAX_GRAPH_ATTEMPTS} attempts (d={d})"
    )


def make_interaction_graph(d: int, rng: np.random.Generator) -> NDArray[np.int8]:
    """Symmetric ``{-1, 0, 1}`` matrix with zero diagonal and exactly four nonzeros per row.

    The support is a *uniformly random* simple 4-regular graph (see
    :func:`sample_regular_graph_edges`); every edge gets an independent uniform random sign.
    """
    if d < GRAPH_DEGREE + 1:
        raise ValueError(f"a simple {GRAPH_DEGREE}-regular graph needs d >= {GRAPH_DEGREE + 1}")
    edges = sample_regular_graph_edges(d, rng)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=len(edges))
    graph = np.zeros((d, d), dtype=np.int8)
    graph[edges[:, 0], edges[:, 1]] = signs
    graph[edges[:, 1], edges[:, 0]] = signs
    return graph


@lru_cache(maxsize=8)
def all_binary_inputs(d: int) -> NDArray[np.int8]:
    """All ``2**d`` vectors in ``{-1, 1}^d``; row ``r`` has bit ``j`` equal to ``+1`` iff bit
    ``j`` of the integer ``r`` is set. The result is read-only and cached."""
    bits = (np.arange(2**d)[:, None] >> np.arange(d)) & 1
    x = (2 * bits - 1).astype(np.int8)
    x.setflags(write=False)
    return x


def encode_inputs(x: IntArray) -> NDArray[np.int64]:
    """Inverse of :func:`all_binary_inputs`: row index of each ``{-1, 1}`` vector in ``x``."""
    return (((x + 1) // 2).astype(np.int64)) @ (1 << np.arange(x.shape[-1], dtype=np.int64))


def interaction_features(x: IntArray, adjacency: NDArray[np.int8], gamma: float) -> Array:
    """``u_j(x) = x_j + gamma/2 * sum_k A_jk x_k``, shape ``(..., d)``."""
    xf = x.astype(np.float64)
    return xf + 0.5 * gamma * (xf @ adjacency.astype(np.float64))


def draw_dataset(
    adjacency: NDArray[np.int8], gamma: float, n: int, rng: np.random.Generator
) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
    """``n`` inputs uniform on ``{-1,1}^d`` with ``P(y_j = 1) = sigmoid(u_j(x))``."""
    x = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n, adjacency.shape[0]))
    uniforms = rng.random(x.shape)
    prob_positive = np.exp(_log_sigmoid(interaction_features(x, adjacency, gamma)))
    y = np.where(uniforms < prob_positive, 1, -1).astype(np.int8)
    return x, y


@dataclass(frozen=True, eq=False)
class BinaryClassificationProblem:
    """Clean data, interaction graph and the loss/weight functions for experiment 6.1."""

    d: int
    gamma: float
    lam: float
    tau: float
    adjacency: NDArray[np.int8]  # (d, d)
    x_hat: NDArray[np.int8]  # (N, d) clean measurements
    y: NDArray[np.int8]  # (N, d) labels, fixed under perturbation
    x_test: NDArray[np.int8]  # (n_test, d)
    y_test: NDArray[np.int8]  # (n_test, d)

    # ------------------------------------------------------------------ construction

    @classmethod
    def generate(
        cls,
        d: int = 8,
        gamma: float = 1.0,
        lam: float = 1.0,
        tau: float = 0.5,
        n: int = 64,
        n_test: int = 512,
        seed: int = 0,
    ) -> BinaryClassificationProblem:
        """Draw a problem instance.

        Graph, train inputs and test inputs use independent random streams derived from
        ``seed``, so for a fixed ``(seed, d, n)`` they are identical across ``gamma``/``tau``.
        Labels use the same uniforms for every ``gamma`` (only their thresholds change).
        """
        if min(gamma, lam, tau) < 0 or lam == 0 or tau == 0:
            raise ValueError("need gamma >= 0, lam > 0, tau > 0")
        graph_ss, train_ss, test_ss = np.random.SeedSequence(seed).spawn(3)
        adjacency = make_interaction_graph(d, np.random.default_rng(graph_ss))
        x_hat, y = draw_dataset(adjacency, gamma, n, np.random.default_rng(train_ss))
        x_test, y_test = draw_dataset(adjacency, gamma, n_test, np.random.default_rng(test_ss))
        return cls(d, gamma, lam, tau, adjacency, x_hat, y, x_test, y_test)

    # ------------------------------------------------------------------ Problem protocol

    @property
    def num_observations(self) -> int:
        return self.x_hat.shape[0]

    @property
    def num_choices(self) -> int:
        return self.d

    @property
    def num_parameters(self) -> int:
        return self.d

    @property
    def clean_inputs(self) -> NDArray[np.int8]:
        return self.x_hat

    @property
    def observation_features(self) -> Array:
        """Clean measurements and labels, concatenated: shape ``(N, 2d)`` with entries +-1."""
        return np.concatenate([self.x_hat, self.y], axis=1).astype(np.float64)

    @property
    def separable(self) -> bool:
        return self.gamma == 0

    def log_weight(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        # (f - lam * cost) / (lam * eps) = (sum_j loss_j - lam * flips) / tau
        loss_sum = self.loss(theta, obs, x) * self.d
        return (loss_sum - self.lam * self.flips(obs, x)) / self.tau

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        u = self.features(x)
        y = self.y[obs]
        margin = y * theta * u
        # d/dtheta_j of log(1 + exp(-y_j theta_j u_j)) = -y_j u_j sigmoid(-margin_j)
        return -(y * u * np.exp(_log_sigmoid(-margin))) / self.d

    # ------------------------------------------------------------------ model pieces

    @property
    def log_reference(self) -> float:
        """``log nu`` for the uniform reference over all ``4**d`` examples."""
        return -self.d * float(np.log(4.0))

    def perturbations(self, obs: int) -> NDArray[np.int8]:
        """All ``2**d`` allowed perturbations (every measurement vector); the same for all obs."""
        return all_binary_inputs(self.d)

    @property
    def epsilon(self) -> float:
        """Entropic regularization ``eps`` from ``tau = d * lam * eps``."""
        return self.tau / (self.d * self.lam)

    def features(self, x: IntArray) -> Array:
        """``u_j(x) = x_j + gamma/2 * sum_k A_jk x_k``, shape ``(..., d)``."""
        return interaction_features(x, self.adjacency, self.gamma)

    def loss(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        """``f(theta, (x, y_obs))``: mean logistic loss over the ``d`` outcomes, shape ``(B,)``."""
        margin = self.y[obs] * theta * self.features(x)
        return np.logaddexp(0.0, -margin).mean(axis=-1)

    def flips(self, obs: IntArray, x: IntArray) -> Array:
        """Number of measurements changed relative to the clean input of each ``obs``."""
        return (x != self.x_hat[obs]).sum(axis=-1).astype(np.float64)

    def change_cost(self, obs: IntArray, x: IntArray) -> Array:
        """``||z_hat - z||^2``: the fraction of changed measurements."""
        return self.flips(obs, x) / self.d
