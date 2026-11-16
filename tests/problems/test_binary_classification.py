from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from gflownet_robustml.problems import BinaryClassificationProblem, Problem
from gflownet_robustml.problems.binary_classification import make_interaction_graph

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def make(**kwargs: Any) -> BinaryClassificationProblem:
    return BinaryClassificationProblem.generate(**{"d": 6, "n": 5, "seed": 1, **kwargs})


def random_theta(problem: BinaryClassificationProblem, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.5, 1.5, size=problem.d)


def random_perturbations(problem: BinaryClassificationProblem, b: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    obs = rng.integers(0, problem.num_observations, size=b)
    x = rng.choice(np.array([-1, 1], dtype=np.int8), size=(b, problem.d))
    return obs, x


# ---------------------------------------------------------------------- graph


@pytest.mark.parametrize("d", [5, 8, 12, 16])
def test_graph_is_symmetric_signed_4_regular(d: int) -> None:
    a = make_interaction_graph(d, np.random.default_rng(d))
    assert (a == a.T).all()
    assert (np.diag(a) == 0).all()
    assert set(np.unique(a)) <= {-1, 0, 1}
    assert ((a != 0).sum(axis=1) == 4).all()


def test_graph_support_is_uniform_over_4_regular_graphs() -> None:
    # On 6 labeled vertices the simple 4-regular graphs are the complements of the 15 perfect
    # matchings of K6, so uniformity can be checked exactly.
    rng = np.random.default_rng(0)
    draws = 6000
    counts: dict[bytes, int] = {}
    for _ in range(draws):
        support = (make_interaction_graph(6, rng) != 0).astype(np.int8)
        counts[support.tobytes()] = counts.get(support.tobytes(), 0) + 1
    assert len(counts) == 15
    expected = draws / 15  # 400, standard deviation ~19.6
    assert max(abs(c - expected) for c in counts.values()) < 5 * np.sqrt(expected)


def test_graph_signs_are_balanced_and_independent_of_support() -> None:
    rng = np.random.default_rng(1)
    signs = np.concatenate(
        [make_interaction_graph(12, rng)[np.triu_indices(12, k=1)] for _ in range(300)]
    )
    signs = signs[signs != 0]
    assert abs(signs.mean()) < 0.05


def test_graph_sampling_is_fast_for_large_d() -> None:
    a = make_interaction_graph(2000, np.random.default_rng(0))
    assert ((a != 0).sum(axis=1) == 4).all()


def test_graph_needs_enough_vertices() -> None:
    with pytest.raises(ValueError):
        make_interaction_graph(4, np.random.default_rng(0))


# ---------------------------------------------------------------------- data


def test_generation_is_deterministic_and_seed_dependent() -> None:
    a, b, c = make(seed=3), make(seed=3), make(seed=4)
    assert (a.x_hat == b.x_hat).all() and (a.y == b.y).all() and (a.adjacency == b.adjacency).all()
    assert not (a.x_hat == c.x_hat).all()


def test_graph_and_inputs_do_not_depend_on_gamma_or_tau() -> None:
    a, b = make(gamma=0.0, tau=0.1), make(gamma=2.0, tau=1.0)
    assert (a.adjacency == b.adjacency).all()
    assert (a.x_hat == b.x_hat).all()


def test_dataset_shapes_and_values() -> None:
    p = BinaryClassificationProblem.generate(d=8, n=64, n_test=100, seed=0)
    assert p.x_hat.shape == p.y.shape == (64, 8)
    assert p.x_test.shape == p.y_test.shape == (100, 8)
    for arr in (p.x_hat, p.y, p.x_test, p.y_test):
        assert set(np.unique(arr)) <= {-1, 1}


def test_labels_follow_the_sigmoid_rule() -> None:
    # gamma = 0: P(y_j = 1 | x_j) = sigmoid(x_j)
    p = BinaryClassificationProblem.generate(d=5, gamma=0.0, n=200_000, seed=0)
    sigmoid = lambda a: 1 / (1 + np.exp(-a))  # noqa: E731
    for x_value in (-1, 1):
        mask = p.x_hat == x_value
        assert (p.y[mask] == 1).mean() == pytest.approx(sigmoid(x_value), abs=0.01)


def test_invalid_parameters_rejected() -> None:
    with pytest.raises(ValueError):
        make(tau=0.0)
    with pytest.raises(ValueError):
        make(gamma=-1.0)


# ---------------------------------------------------------------------- loss, cost, weight


def test_loss_matches_direct_formula() -> None:
    p = make(gamma=1.0)
    theta = random_theta(p)
    obs, x = random_perturbations(p)
    expected = np.empty(len(obs))
    for r, (i, xr) in enumerate(zip(obs, x, strict=True)):
        u = xr + 0.5 * p.gamma * (p.adjacency @ xr)
        expected[r] = np.mean(np.log1p(np.exp(-p.y[i] * theta * u)))
    np.testing.assert_allclose(p.loss(theta, obs, x), expected)


def test_change_cost_equals_squared_euclidean_distance_of_example_vectors() -> None:
    p = make()
    obs, x = random_perturbations(p)
    scale = 2 * np.sqrt(p.d)
    z = np.concatenate([x, p.y[obs]], axis=1) / scale
    z_hat = np.concatenate([p.x_hat[obs], p.y[obs]], axis=1) / scale
    np.testing.assert_allclose(p.change_cost(obs, x), ((z - z_hat) ** 2).sum(axis=1))


def test_log_weight_matches_paper_formula() -> None:
    # log R = (f - lam * ||z_hat - z||^2) / (lam * eps), up to the constant log nu
    p = make(lam=1.5, tau=0.7, gamma=1.0)
    theta = random_theta(p)
    obs, x = random_perturbations(p)
    expected = (p.loss(theta, obs, x) - p.lam * p.change_cost(obs, x)) / (p.lam * p.epsilon)
    np.testing.assert_allclose(p.log_weight(theta, obs, x), expected)


def test_epsilon_inverts_tau_definition() -> None:
    p = make(lam=2.0, tau=0.5)
    assert p.tau == pytest.approx(p.d * p.lam * p.epsilon)


def test_log_weight_of_clean_input_has_no_cost_term() -> None:
    p = make(lam=3.0)
    theta = random_theta(p)
    obs = np.arange(p.num_observations)
    expected = p.loss(theta, obs, p.x_hat) * p.d / p.tau
    np.testing.assert_allclose(p.log_weight(theta, obs, p.x_hat), expected)


def test_loss_gradient_matches_finite_differences() -> None:
    p = make(gamma=1.5)
    theta = random_theta(p)
    obs, x = random_perturbations(p)
    grad = p.loss_gradient(theta, obs, x)
    assert grad.shape == (len(obs), p.d)
    eps = 1e-6
    for j in range(p.d):
        step = np.zeros(p.d)
        step[j] = eps
        numeric = (p.loss(theta + step, obs, x) - p.loss(theta - step, obs, x)) / (2 * eps)
        np.testing.assert_allclose(grad[:, j], numeric, atol=1e-7)


def flip_gain(p: BinaryClassificationProblem, theta: np.ndarray, x: np.ndarray, j: int) -> float:
    """Change in log-weight (observation 0) from flipping bit ``j`` of ``x``."""
    y = x.copy()
    y[j] = -y[j]
    lw = p.log_weight(theta, np.zeros(2, dtype=int), np.stack([x, y]))
    return float(lw[1] - lw[0])


def test_log_weight_separates_across_bits_when_gamma_is_zero() -> None:
    p = make(gamma=0.0)
    theta = random_theta(p)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.choice(np.array([-1, 1], dtype=np.int8), size=p.d)
        other = rng.choice(np.array([-1, 1], dtype=np.int8), size=p.d)
        for j in range(p.d):
            other[j] = x[j]  # same value at j, arbitrary elsewhere
            assert flip_gain(p, theta, x, j) == pytest.approx(flip_gain(p, theta, other, j))


def test_log_weight_couples_bits_when_gamma_is_positive() -> None:
    p = make(gamma=2.0)
    theta = np.full(p.d, 1.5)
    j = int(np.flatnonzero(p.adjacency[0])[0])  # a neighbor of vertex 0
    x = np.ones(p.d, dtype=np.int8)
    x_neighbor_flipped = x.copy()
    x_neighbor_flipped[j] = -1
    assert flip_gain(p, theta, x, 0) != pytest.approx(flip_gain(p, theta, x_neighbor_flipped, 0))


# ---------------------------------------------------------------------- interfaces


def test_satisfies_problem_protocol() -> None:
    p: Problem = make()
    assert p.num_observations == 5
    assert p.num_choices == p.num_parameters == 6


def test_hydra_config_instantiates_problem() -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=["seed=5", "problem.d=6", "problem.gamma=2", "problem.n=10"],
        )
    problem = instantiate(cfg.problem)
    assert isinstance(problem, BinaryClassificationProblem)
    assert (problem.d, problem.gamma, problem.num_observations) == (6, 2.0, 10)
    assert (problem.x_hat == BinaryClassificationProblem.generate(d=6, n=10, seed=5).x_hat).all()
