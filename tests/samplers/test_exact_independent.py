from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from gflownet_robustml.metrics import CostTracker, CountingProblem, gradient_errors
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.problems.binary_classification import encode_inputs
from gflownet_robustml.reference import conditional_distribution, enumerate_reference
from gflownet_robustml.samplers import ExactIndependentSampler, estimate_gradients

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def setup(gamma: float = 0.0, d: int = 6, n: int = 3, seed: int = 0):
    problem = BinaryClassificationProblem.generate(d=d, n=n, gamma=gamma, tau=0.6, seed=seed)
    counting = CountingProblem(problem, CostTracker())
    theta = np.random.default_rng(seed).uniform(-1.5, 1.5, size=d)
    return problem, counting, theta


def test_rejects_non_separable_problem() -> None:
    _, counting, _ = setup(gamma=1.0)
    with pytest.raises(ValueError):
        ExactIndependentSampler(counting, np.random.default_rng(0))


def test_samples_follow_the_exact_distribution() -> None:
    problem, counting, theta = setup(n=2)
    sampler = ExactIndependentSampler(counting, np.random.default_rng(0))
    samples = sampler.sample(theta, 200_000)
    assert samples.x.shape == (2, 200_000, problem.d)
    assert set(np.unique(samples.x)) <= {-1, 1}
    for i in range(2):
        exact = conditional_distribution(problem, theta, i)
        empirical = np.bincount(encode_inputs(samples.x[i]), minlength=2**problem.d) / 200_000
        order = encode_inputs(exact.perturbations)  # exact.probabilities is in this row order
        total_variation = 0.5 * np.abs(empirical[order] - exact.probabilities).sum()
        assert total_variation < 0.02


def test_is_reproducible_for_a_fixed_seed() -> None:
    _, counting, theta = setup()
    a = ExactIndependentSampler(counting, np.random.default_rng(5)).sample(theta, 50)
    b = ExactIndependentSampler(counting, np.random.default_rng(5)).sample(theta, 50)
    np.testing.assert_array_equal(a.x, b.x)


def test_cost_is_d_plus_one_evaluations_per_observation_per_predictor() -> None:
    _, counting, theta = setup(d=6, n=3)
    sampler = ExactIndependentSampler(counting, np.random.default_rng(0))
    sampler.sample(theta, 10)
    assert counting.tracker.snapshot().loss_evaluations == 3 * 7
    sampler.sample(theta, 10)  # same predictor: probabilities are reused, no new evaluations
    sampler.update(theta)
    assert counting.tracker.snapshot().loss_evaluations == 3 * 7
    sampler.sample(theta + 0.1, 10)  # new predictor: recomputed
    assert counting.tracker.snapshot().loss_evaluations == 2 * 3 * 7


def test_gradient_estimate_converges_to_the_exact_gradient() -> None:
    problem, counting, theta = setup(d=8, n=6)
    exact = enumerate_reference(problem, theta).gradients
    sampler = ExactIndependentSampler(counting, np.random.default_rng(0))
    errors = [
        gradient_errors(estimate_gradients(counting, theta, sampler.sample(theta, s)), exact)
        for s in (20, 20_000)
    ]
    assert errors[1].per_observation < 0.05
    assert errors[1].per_observation < errors[0].per_observation / 5


def test_hydra_config_instantiates_sampler() -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+sampler=exact_independent"])
    _, counting, _ = setup()
    sampler = instantiate(cfg.sampler, problem=counting, rng=np.random.default_rng(0))
    assert isinstance(sampler, ExactIndependentSampler)
