from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from gflownet_robustml.metrics import (
    CostTracker,
    CountingProblem,
    effective_sample_size,
    gradient_errors,
)
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.problems.binary_classification import encode_inputs
from gflownet_robustml.reference import conditional_distribution, enumerate_reference
from gflownet_robustml.samplers import ImportanceSampler, estimate_gradients

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def setup(d: int = 6, n: int = 3, gamma: float = 1.0, tau: float = 1.0, seed: int = 0):
    problem = BinaryClassificationProblem.generate(d=d, n=n, gamma=gamma, tau=tau, seed=seed)
    counting = CountingProblem(problem, CostTracker())
    theta = np.random.default_rng(seed).uniform(-1.5, 1.5, size=d)
    return problem, counting, theta


@pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.5])
def test_rejects_proposals_without_full_support(p: float) -> None:
    _, counting, _ = setup()
    with pytest.raises(ValueError):
        ImportanceSampler(counting, np.random.default_rng(0), flip_probability=p)


def test_log_weights_are_target_over_proposal() -> None:
    problem, counting, theta = setup()
    p = 0.2
    samples = ImportanceSampler(counting, np.random.default_rng(0), p).sample(theta, 30)
    assert samples.log_weights is not None
    for i in range(problem.num_observations):
        x = samples.x[i]
        flips = (x != problem.x_hat[i]).sum(axis=1)
        log_q = flips * np.log(p) + (problem.d - flips) * np.log(1 - p)
        expected = problem.log_weight(theta, np.full(len(x), i), x) - log_q
        np.testing.assert_allclose(samples.log_weights[i], expected)


def test_uniform_proposal_is_uniform_over_all_inputs() -> None:
    _, counting, theta = setup(d=5, n=1)
    samples = ImportanceSampler(counting, np.random.default_rng(0)).sample(theta, 160_000)
    frequencies = np.bincount(encode_inputs(samples.x[0]), minlength=32) / 160_000
    np.testing.assert_allclose(frequencies, 1 / 32, atol=0.004)


def test_weighted_samples_approximate_the_exact_distribution() -> None:
    problem, counting, theta = setup(d=5, n=2, tau=1.0)
    samples = ImportanceSampler(counting, np.random.default_rng(0)).sample(theta, 200_000)
    for i in range(2):
        exact = conditional_distribution(problem, theta, i)
        weighted = np.zeros(2**problem.d)
        np.add.at(weighted, encode_inputs(samples.x[i]), samples.weights[i])
        order = encode_inputs(exact.perturbations)
        assert 0.5 * np.abs(weighted[order] - exact.probabilities).sum() < 0.03


def test_cost_is_one_loss_evaluation_per_draw() -> None:
    _, counting, theta = setup(n=3)
    sampler = ImportanceSampler(counting, np.random.default_rng(0))
    sampler.sample(theta, 10)
    assert counting.tracker.snapshot().loss_evaluations == 30
    sampler.sample(theta, 10)  # stateless: nothing is reused
    assert counting.tracker.snapshot().loss_evaluations == 60


def test_estimate_is_consistent_but_biased_at_small_sample_sizes() -> None:
    problem, counting, theta = setup(d=8, n=16, tau=0.1)
    exact = enumerate_reference(problem, theta).gradients
    # S = 1: the estimate is the loss gradient at one proposal draw, so even the average over
    # many repetitions stays far from the truth (bias), not just noisy.
    repeated = [
        estimate_gradients(
            counting, theta, ImportanceSampler(counting, np.random.default_rng(r)).sample(theta, 1)
        )
        for r in range(300)
    ]
    assert gradient_errors(np.mean(repeated, axis=0), exact).per_observation > 0.5
    # With many draws the same estimator converges.
    big = ImportanceSampler(counting, np.random.default_rng(0)).sample(theta, 20_000)
    assert gradient_errors(estimate_gradients(counting, theta, big), exact).per_observation < 0.05


def test_effective_sample_size_shrinks_for_concentrated_targets() -> None:
    fractions = []
    for tau in (0.1, 1.0):
        _, counting, theta = setup(d=8, n=8, tau=tau)
        samples = ImportanceSampler(counting, np.random.default_rng(0)).sample(theta, 2000)
        assert samples.log_weights is not None
        fractions.append(float(effective_sample_size(samples.log_weights).mean()) / 2000)
    assert fractions[0] < fractions[1] < 1.0


def test_hydra_config_instantiates_sampler() -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=["+sampler=importance", "sampler.flip_probability=0.3"],
        )
    _, counting, _ = setup()
    sampler = instantiate(cfg.sampler, problem=counting, rng=np.random.default_rng(0))
    assert isinstance(sampler, ImportanceSampler)
    assert sampler.flip_probability == 0.3
