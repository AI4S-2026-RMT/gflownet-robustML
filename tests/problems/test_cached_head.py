import itertools
import math

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from gflownet_robustml.metrics import CostTracker, CountingCategoricalProblem
from gflownet_robustml.problems import (
    CachedHeadProblem,
    CachedMLPHeadProblem,
    CategoricalProblem,
    EnumerableProblem,
    legal_states,
)
from gflownet_robustml.reference import enumerate_reference

ARITY = [[3, 2, 4, 1], [2, 2, 3, 3]]
CAPS = [2, 1]


def make(lam: float = 0.4, epsilon: float = 1.3, seed: int = 0) -> CachedHeadProblem:
    rng = np.random.default_rng(seed)
    features = [
        rng.normal(size=(len(legal_states(a, c)), 5)) for a, c in zip(ARITY, CAPS, strict=True)
    ]
    return CachedHeadProblem(features, [1, 0], ARITY, CAPS, lam, epsilon)


def paper_support_size(arity: list[int], cap: int) -> int:
    """Paper eq. (8): sum over sets J of at most `cap` sites of prod_{j in J} (#alternatives)."""
    sites = range(len(arity))
    return sum(
        math.prod(arity[j] - 1 for j in subset)
        for size in range(cap + 1)
        for subset in itertools.combinations(sites, size)
    )


def test_satisfies_the_protocols() -> None:
    problem = make()
    categorical: CategoricalProblem = problem
    enumerable: EnumerableProblem = problem
    assert categorical.num_choices == enumerable.num_choices == 4
    assert (problem.clean_inputs == 0).all()


@pytest.mark.parametrize(("arity", "cap"), [([3, 2, 4, 1], 2), ([2, 2, 3, 3], 1), ([4, 3], 5)])
def test_legal_states_match_the_paper_count_and_order(arity: list[int], cap: int) -> None:
    states = legal_states(arity, cap)
    assert len(states) == paper_support_size(arity, cap)
    assert len({tuple(s) for s in states}) == len(states)
    assert (states[0] == 0).all()  # the clean variant comes first
    assert [tuple(s) for s in states] == sorted(tuple(s) for s in states)
    assert (np.count_nonzero(states, axis=1) <= cap).all()
    assert (states < np.asarray(arity)).all()


def test_loss_weight_and_gradient_use_the_row_of_each_variant() -> None:
    rng = np.random.default_rng(1)
    features = [
        rng.normal(size=(len(legal_states(a, c)), 5)) for a, c in zip(ARITY, CAPS, strict=True)
    ]
    problem = CachedHeadProblem(features, [1, 0], ARITY, CAPS, lam=0.4, epsilon=1.3)
    theta = rng.normal(size=5)
    for i, label in enumerate([1, 0]):
        states = legal_states(ARITY[i], CAPS[i])
        obs = np.full(len(states), i)
        # Independent: row k of features[i] belongs to the k-th legal state; P(y=1) = sigmoid.
        p_one = expit(features[i] @ theta)
        expected_loss = -np.log(p_one if label == 1 else 1 - p_one)
        np.testing.assert_allclose(problem.loss(theta, obs, states), expected_loss)
        changes = (states != 0).sum(1)
        np.testing.assert_allclose(
            problem.log_weight(theta, obs, states), (expected_loss - 0.4 * changes) / (0.4 * 1.3)
        )
        grad = problem.loss_gradient(theta, obs, states)
        for k, h in enumerate(np.eye(5) * 1e-6):
            fd = (
                problem.loss(theta + h, obs, states) - problem.loss(theta - h, obs, states)
            ) / 2e-6
            np.testing.assert_allclose(grad[:, k], fd, atol=1e-7)
    # Rows are looked up per pair, also in shuffled mixed batches.
    obs = np.array([1, 0, 0, 1])
    x = np.array([[0, 0, 2, 0], [2, 0, 3, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    rows = [
        legal_states(ARITY[i], CAPS[i]).tolist().index(s.tolist())
        for i, s in zip(obs, x, strict=True)
    ]
    np.testing.assert_array_equal(
        problem.features(obs, x), [features[i][r] for i, r in zip(obs, rows, strict=True)]
    )
    np.testing.assert_array_equal(problem.variant_index(obs, x), rows)


def test_exact_reference_gradient_is_the_derivative_of_the_robust_objective() -> None:
    # Danskin/envelope: grad F_eps = E_P*[grad f]; check against finite differences of
    # F_eps = lam * eps * mean_i log Z_i, computed here by direct summation.
    problem = make()
    theta = np.random.default_rng(2).normal(size=5)

    def objective(t: np.ndarray) -> float:
        total = 0.0
        for i in range(2):
            states = legal_states(ARITY[i], CAPS[i])
            total += float(logsumexp(problem.log_weight(t, np.full(len(states), i), states)))
        return 0.4 * 1.3 * total / 2

    reference = enumerate_reference(problem, theta)
    assert reference.objective == pytest.approx(objective(theta))
    for k, h in enumerate(np.eye(5) * 1e-6):
        fd = (objective(theta + h) - objective(theta - h)) / 2e-6
        assert reference.average_gradient[k] == pytest.approx(fd, abs=1e-7)


@pytest.mark.parametrize(
    ("obs", "x", "match"),
    [
        ([1], [[1, 1, 0, 0]], "budget"),  # two changes, budget one
        ([0], [[0, 0, 0, 1]], "range"),  # site 3 of observation 0 has one option
        ([0], [[0, -1, 0, 0]], "range"),
        ([0, 1], [[0, 0, 0, 0]], "shape"),
    ],
)
def test_illegal_perturbations_are_rejected(obs: list[int], x: list[list[int]], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make().loss(np.zeros(5), np.array(obs), np.array(x))


def test_rejects_misaligned_or_invalid_inputs() -> None:
    good = [np.zeros((len(legal_states(a, c)), 2)) for a, c in zip(ARITY, CAPS, strict=True)]
    with pytest.raises(ValueError, match="one row per legal variant"):
        CachedHeadProblem([good[0], good[1][:-1]], [1, 0], ARITY, CAPS, 1.0, 1.0)
    with pytest.raises(ValueError):
        CachedHeadProblem(good, [1, 2], ARITY, CAPS, 1.0, 1.0)
    with pytest.raises(ValueError):
        CachedHeadProblem(good, [1, 0], ARITY, CAPS, 0.0, 1.0)


def test_counting_wrapper_charges_and_forwards_constraints() -> None:
    problem = make()
    counting = CountingCategoricalProblem(problem, CostTracker())
    categorical: CategoricalProblem = counting
    np.testing.assert_array_equal(categorical.arity, ARITY)
    np.testing.assert_array_equal(categorical.max_changes, CAPS)
    x = problem.clean_inputs
    counting.log_weight(np.zeros(5), np.arange(2), x)
    counting.loss_gradient(np.zeros(5), np.arange(2), x)
    snapshot = counting.tracker.snapshot()
    assert (snapshot.loss_evaluations, snapshot.gradient_evaluations) == (2, 2)


def make_mlp(hidden: int = 3, seed: int = 0) -> CachedMLPHeadProblem:
    rng = np.random.default_rng(seed)
    features = [
        rng.normal(size=(len(legal_states(a, c)), 5)) for a, c in zip(ARITY, CAPS, strict=True)
    ]
    return CachedMLPHeadProblem(features, [1, 0], ARITY, CAPS, 0.4, 1.3, hidden=hidden)


def test_mlp_head_loss_is_the_two_layer_logistic_loss() -> None:
    problem = make_mlp()
    rng = np.random.default_rng(4)
    a, w, v = rng.normal(size=5), rng.normal(size=(3, 5)), rng.normal(size=3)
    theta = np.concatenate([a, w.ravel(), v])
    assert problem.num_parameters == theta.size == 4 * 5 + 3
    for i, label in enumerate((1, 0)):
        states = legal_states(ARITY[i], CAPS[i])
        phi = problem.features(np.full(len(states), i), states)
        logit = phi @ a + np.tanh(phi @ w.T) @ v
        probability = expit(logit) if label == 1 else 1 - expit(logit)
        np.testing.assert_allclose(
            problem.loss(theta, np.full(len(states), i), states), -np.log(probability)
        )


def test_mlp_head_gradient_matches_finite_differences() -> None:
    problem = make_mlp()
    theta = np.random.default_rng(5).normal(size=problem.num_parameters)
    obs = np.array([0, 0, 1, 1])
    x = np.array([[0, 0, 0, 0], [2, 1, 0, 0], [0, 0, 0, 0], [0, 0, 2, 0]])
    grad = problem.loss_gradient(theta, obs, x)
    for k in range(problem.num_parameters):
        h = np.zeros_like(theta)
        h[k] = 1e-6
        fd = (problem.loss(theta + h, obs, x) - problem.loss(theta - h, obs, x)) / 2e-6
        np.testing.assert_allclose(grad[:, k], fd, atol=1e-7)


def test_mlp_head_is_non_convex() -> None:
    problem = make_mlp()
    obs = np.array([0, 1])
    x = np.zeros((2, 4), dtype=np.int64)
    # convexity fails along v * tanh(W phi): f(midpoint) > mean of f at the ends for some pair
    rng = np.random.default_rng(8)
    violated = False
    for _ in range(200):
        t0, t1 = rng.normal(scale=2, size=(2, problem.num_parameters))
        mid = problem.loss((t0 + t1) / 2, obs, x)
        ends = (problem.loss(t0, obs, x) + problem.loss(t1, obs, x)) / 2
        violated = violated or bool(np.any(mid > ends + 1e-9))
    assert violated
    with pytest.raises(ValueError, match="hidden"):
        make_mlp(hidden=0)


def test_mirrored_start_is_the_linear_head_but_trains_the_hidden_layer() -> None:
    problem, linear = make_mlp(hidden=4), make()
    a = np.random.default_rng(9).normal(size=5)
    theta = problem.initial_parameters(a, np.random.default_rng(10), 1.0, 1.5)
    obs = np.array([0, 0, 1])
    x = np.array([[0, 0, 0, 0], [2, 1, 0, 0], [0, 0, 2, 0]])
    np.testing.assert_allclose(problem.loss(theta, obs, x), linear.loss(a, obs, x), atol=1e-12)
    p, h = 5, 4
    grad_w = problem.loss_gradient(theta, obs, x)[:, p : p + h * p]
    assert np.abs(grad_w).max() > 0.1  # W moves from the first step
    with pytest.raises(ValueError, match="even"):
        make_mlp(hidden=3).initial_parameters(a, np.random.default_rng(0), 1.0, 1.0)
