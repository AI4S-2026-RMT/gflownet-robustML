import numpy as np
import pytest

from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.problems.binary_classification import all_binary_inputs, encode_inputs
from gflownet_robustml.reference import conditional_distribution, enumerate_reference, enumeration


def make(**kwargs: float) -> BinaryClassificationProblem:
    return BinaryClassificationProblem.generate(**{"d": 6, "n": 4, "seed": 2, **kwargs})  # type: ignore[arg-type]


def theta_for(problem: BinaryClassificationProblem, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.5, 1.5, size=problem.d)


def test_all_binary_inputs_and_encoding_roundtrip() -> None:
    x = all_binary_inputs(5)
    assert x.shape == (32, 5)
    assert len({tuple(r) for r in x.tolist()}) == 32
    np.testing.assert_array_equal(encode_inputs(x), np.arange(32))


def test_probabilities_normalize_and_match_direct_paper_formula() -> None:
    p = make(gamma=1.0, lam=1.3, tau=0.6)
    theta = theta_for(p)
    dist = conditional_distribution(p, theta, 1)
    assert dist.probabilities.sum() == pytest.approx(1.0)
    # independent path: R = nu * exp((f - lam * cost) / (lam * eps)), summed directly
    x = dist.perturbations
    obs = np.full(len(x), 1)
    nu = 4.0 ** (-p.d)
    r = nu * np.exp((p.loss(theta, obs, x) - p.lam * p.change_cost(obs, x)) / (p.lam * p.epsilon))
    np.testing.assert_allclose(dist.probabilities, r / r.sum())
    assert dist.log_z == pytest.approx(np.log(r.sum()))


def test_objective_matches_gibbs_variational_identity() -> None:
    # lam*eps*log Z = max_q { E_q[f - lam*cost] - lam*eps * sum_x q log(q / nu) }, attained at P*
    p = make(gamma=2.0, tau=0.3)
    theta = theta_for(p)
    lam_eps = p.lam * p.epsilon
    rng = np.random.default_rng(0)
    for i in range(p.num_observations):
        dist = conditional_distribution(p, theta, i)
        x = dist.perturbations
        obs = np.full(len(x), i)
        value = p.loss(theta, obs, x) - p.lam * p.change_cost(obs, x)

        def functional(q: np.ndarray, value: np.ndarray = value) -> float:
            return float(q @ value - lam_eps * np.sum(q * (np.log(q) - p.log_reference)))

        assert functional(dist.probabilities) == pytest.approx(lam_eps * dist.log_z)
        for _ in range(5):  # any other distribution does strictly worse
            q = rng.dirichlet(np.ones(len(x)))
            assert functional(q) < lam_eps * dist.log_z


def test_gradient_is_the_gradient_of_the_objective() -> None:
    # envelope identity: grad F_eps = mean_i E_{P*}[grad f], checked by finite differences
    p = make(gamma=1.0, tau=0.5)
    theta = theta_for(p)
    ref = enumerate_reference(p, theta)
    h = 1e-5
    numeric = np.empty(p.d)
    for j in range(p.d):
        step = np.zeros(p.d)
        step[j] = h
        numeric[j] = (
            enumerate_reference(p, theta + step).objective
            - enumerate_reference(p, theta - step).objective
        ) / (2 * h)
    np.testing.assert_allclose(ref.average_gradient, numeric, atol=1e-7)
    assert ref.gradients.shape == (p.num_observations, p.d)


def test_gamma_zero_distribution_is_a_product_of_independent_bits() -> None:
    # spec section 3: P(x_j) is proportional to exp((loss_j(x_j) - lam * [x_j != xhat_j]) / tau)
    p = make(gamma=0.0, lam=1.2, tau=0.7)
    theta = theta_for(p)
    i = 2
    dist = conditional_distribution(p, theta, i)
    x = dist.perturbations.astype(np.float64)
    y, x_hat = p.y[i], p.x_hat[i]
    log_unnorm = (np.log1p(np.exp(-y * theta * x)) - p.lam * (x != x_hat)) / p.tau  # (S, d)
    # each column normalized over its two values gives the marginal
    per_bit = np.empty_like(log_unnorm)
    for j in range(p.d):
        w = np.exp(log_unnorm[:, j])
        w_plus, w_minus = (
            np.exp(log_unnorm[x[:, j] == 1, j][0]),
            np.exp(log_unnorm[x[:, j] == -1, j][0]),
        )
        per_bit[:, j] = w / (w_plus + w_minus)
    np.testing.assert_allclose(dist.probabilities, per_bit.prod(axis=1))


def test_large_lambda_concentrates_on_the_clean_input() -> None:
    p = make(lam=1e3, tau=20.0)  # flipping a bit costs lam/tau = 50 nats
    theta = theta_for(p)
    ref = enumerate_reference(p, theta)
    assert ref.expected_cost.max() < 1e-6
    clean_loss = p.loss(theta, np.arange(p.num_observations), p.x_hat)
    np.testing.assert_allclose(ref.expected_loss, clean_loss, atol=1e-5)


def test_zero_gamma_zero_theta_gives_independent_symmetric_flips() -> None:
    # theta = 0: loss is log 2 for every x, so only the cost matters and P* is a product of
    # independent bits that flip with probability e^{-lam/tau} / (1 + e^{-lam/tau})
    p = make(gamma=0.0, lam=1.0, tau=0.8)
    ref = enumerate_reference(p, np.zeros(p.d))
    flip = np.exp(-p.lam / p.tau) / (1 + np.exp(-p.lam / p.tau))
    np.testing.assert_allclose(ref.expected_cost, flip)
    np.testing.assert_allclose(ref.expected_loss, np.log(2.0))


def test_refuses_to_enumerate_huge_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    p = BinaryClassificationProblem.generate(d=5, n=1)
    monkeypatch.setattr(enumeration, "MAX_ENUMERATED_PERTURBATIONS", 8)
    with pytest.raises(ValueError):
        conditional_distribution(p, np.zeros(5), 0)
