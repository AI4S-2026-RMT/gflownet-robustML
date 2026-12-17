import numpy as np

from gflownet_robustml.metrics import CostTracker, CountingProblem
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.reference import conditional_distribution, enumerate_reference
from gflownet_robustml.samplers import Samples, estimate_gradients


def test_weights_are_normalized_and_default_to_uniform() -> None:
    x = np.ones((2, 4, 3), dtype=np.int8)
    np.testing.assert_allclose(Samples(x).weights, 0.25)
    weights = Samples(x, log_weights=np.random.default_rng(0).normal(size=(2, 4))).weights
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)


def test_weighted_estimate_over_all_perturbations_recovers_exact_gradients() -> None:
    # Using every perturbation as a "sample" with weight R makes the estimator exact, which ties
    # the estimator to the enumerated reference independently of any sampler.
    problem = BinaryClassificationProblem.generate(d=5, n=3, gamma=1.0, tau=0.5, seed=1)
    theta = np.random.default_rng(0).uniform(-1.5, 1.5, size=5)
    exact = enumerate_reference(problem, theta)
    dists = [conditional_distribution(problem, theta, i) for i in range(3)]
    x = np.stack([d.perturbations for d in dists])
    log_w = np.stack([np.log(d.probabilities) for d in dists])
    estimate = estimate_gradients(problem, theta, Samples(x, log_weights=log_w))
    np.testing.assert_allclose(estimate, exact.gradients, atol=1e-12)


def test_estimator_charges_one_gradient_evaluation_per_sample() -> None:
    problem = BinaryClassificationProblem.generate(d=5, n=3, seed=1)
    counting = CountingProblem(problem, CostTracker())
    x = np.ones((3, 7, 5), dtype=np.int8)
    estimate_gradients(counting, np.zeros(5), Samples(x))
    snap = counting.tracker.snapshot()
    assert snap.gradient_evaluations == 21
    assert snap.loss_evaluations == 0


def test_blocking_over_observations_changes_neither_estimate_nor_cost(monkeypatch) -> None:
    from gflownet_robustml.samplers import estimation

    problem = BinaryClassificationProblem.generate(d=5, n=6, gamma=1.0, tau=0.5, seed=2)
    rng = np.random.default_rng(3)
    x = rng.choice(np.array([-1, 1], dtype=np.int8), size=(6, 9, 5))
    samples = Samples(x, log_weights=rng.normal(size=(6, 9)))
    theta = rng.normal(size=5)
    whole = estimate_gradients(problem, theta, samples)
    monkeypatch.setattr(estimation, "MAX_GRADIENT_ENTRIES", 2 * 9 * 5)  # two observations
    counting = CountingProblem(problem, CostTracker())
    blocked = estimate_gradients(counting, theta, samples)
    np.testing.assert_allclose(blocked, whole, rtol=1e-12)
    assert counting.tracker.snapshot().gradient_evaluations == 6 * 9
