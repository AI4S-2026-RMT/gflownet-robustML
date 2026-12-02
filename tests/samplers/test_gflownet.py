from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from gflownet_robustml.metrics import CostTracker, CountingProblem, gradient_errors
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.problems.binary_classification import encode_inputs
from gflownet_robustml.reference import conditional_distribution, enumerate_reference
from gflownet_robustml.samplers import GFlowNetSampler, estimate_gradients

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def setup(d: int = 5, n: int = 3, gamma: float = 1.0, tau: float = 0.6, seed: int = 0):
    problem = BinaryClassificationProblem.generate(d=d, n=n, gamma=gamma, tau=tau, seed=seed)
    counting = CountingProblem(problem, CostTracker())
    theta = np.random.default_rng(seed).uniform(-1.5, 1.5, size=d)
    return problem, counting, theta


def total_variation(sampler: GFlowNetSampler, problem, theta: np.ndarray, i: int) -> float:
    exact = conditional_distribution(problem, theta, i)
    obs = np.full(len(exact.perturbations), i)
    policy = np.exp(sampler.log_probability(obs, exact.perturbations))
    return 0.5 * float(np.abs(policy - exact.probabilities).sum())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden": []},
        {"hidden": [0]},
        {"learning_rate": 0.0},
        {"batch_size": 0},
        {"grad_clip": 0.0},
        {"exploration": 1.0},
        {"exploration": -0.1},
    ],
)
def test_rejects_invalid_parameters(kwargs: dict) -> None:
    _, counting, _ = setup()
    with pytest.raises(ValueError):
        GFlowNetSampler(counting, np.random.default_rng(0), **kwargs)


@pytest.mark.parametrize("per_step_logits", [True, False])
def test_policy_is_a_normalized_distribution_over_all_perturbations(per_step_logits: bool) -> None:
    # Autoregressive construction: the probabilities of all 2^d completed perturbations sum to
    # one for any weights, including an untrained network. With per-step outputs this also
    # checks that step j never reads decisions j..d-1.
    problem, counting, _ = setup()
    sampler = GFlowNetSampler(counting, np.random.default_rng(0), per_step_logits=per_step_logits)
    x = problem.perturbations(0)
    for i in range(problem.num_observations):
        total = np.exp(sampler.log_probability(np.full(len(x), i), x)).sum()
        assert total == pytest.approx(1.0, abs=1e-5)


def test_samples_come_from_the_untempered_policy() -> None:
    # Even with heavy exploration configured for training, sampling follows the policy itself.
    problem, counting, theta = setup(n=1)
    sampler = GFlowNetSampler(counting, np.random.default_rng(0), exploration=0.5)
    samples = sampler.sample(theta, 100_000)
    assert samples.x.shape == (1, 100_000, problem.d)
    assert set(np.unique(samples.x)) <= {-1, 1}
    x = problem.perturbations(0)
    policy = np.exp(sampler.log_probability(np.zeros(len(x), dtype=int), x))
    empirical = np.bincount(encode_inputs(samples.x[0]), minlength=2**problem.d) / 100_000
    assert 0.5 * np.abs(empirical - policy[np.argsort(encode_inputs(x))]).sum() < 0.02


def test_training_matches_the_exact_distribution_and_gradients() -> None:
    problem, counting, theta = setup(n=3)
    sampler = GFlowNetSampler(counting, np.random.default_rng(0))
    initial = np.mean([total_variation(sampler, problem, theta, i) for i in range(3)])
    assert initial > 0.5
    for _ in range(1500):
        sampler.update(theta)
    trained = [total_variation(sampler, problem, theta, i) for i in range(3)]
    assert max(trained) < 0.05
    exact = enumerate_reference(problem, theta).gradients
    estimate = estimate_gradients(counting, theta, sampler.sample(theta, 20_000))
    assert gradient_errors(estimate, exact).per_observation < 0.1


def test_per_step_logits_learn_a_separable_target_that_a_shared_logit_does_not() -> None:
    # gamma = 0: the exact policy for bit j depends only on (x_hat_j, y_j). After 400 updates the
    # per-step outputs reach max TV <= 0.03 on seeds 0-2, while one shared logit stays at mean
    # TV >= 0.53 (measured); this guards the output-layer design choice. The thresholds were
    # measured at learning_rate=1e-3, so it is pinned here: at the 1e-2 default the shared logit
    # learns faster (mean TV ~0.40) and the margin disappears.
    problem, counting, theta = setup(d=12, n=8, gamma=0.0, tau=0.5)
    per_step = GFlowNetSampler(counting, np.random.default_rng(0), learning_rate=1e-3)
    shared = GFlowNetSampler(
        counting, np.random.default_rng(0), learning_rate=1e-3, per_step_logits=False
    )
    for _ in range(400):
        per_step.update(theta)
        shared.update(theta)
    assert max(total_variation(per_step, problem, theta, i) for i in range(8)) < 0.1
    assert np.mean([total_variation(shared, problem, theta, i) for i in range(8)]) > 0.4


def test_reweighting_uses_exact_path_probabilities() -> None:
    # Independent check: the log-weights built from the log-probabilities accumulated while
    # sampling must match log_weight minus the teacher-forced log_probability.
    problem, counting, theta = setup()
    sampler = GFlowNetSampler(counting, np.random.default_rng(0), reweight=True)
    for _ in range(20):
        sampler.update(theta)
    samples = sampler.sample(theta, 64)
    assert samples.log_weights is not None
    n, s, d = samples.x.shape
    obs = np.repeat(np.arange(n), s)
    x = samples.x.reshape(n * s, d)
    expected = problem.log_weight(theta, obs, x) - sampler.log_probability(obs, x)
    np.testing.assert_allclose(samples.log_weights.ravel(), expected, atol=1e-4)


def test_reweighting_removes_the_bias_of_an_untrained_policy() -> None:
    # Seeds 0-3 measured: plain stacked error 0.79-0.87, reweighted 0.003-0.010 at S = 20,000.
    problem, counting, theta = setup(n=3)
    exact = enumerate_reference(problem, theta).gradients
    errors = {}
    for reweight in (False, True):
        sampler = GFlowNetSampler(counting, np.random.default_rng(0), reweight=reweight)
        estimate = estimate_gradients(counting, theta, sampler.sample(theta, 20_000))
        errors[reweight] = gradient_errors(estimate, exact).per_observation
    assert errors[False] > 0.5
    assert errors[True] < 0.05


def test_training_stays_finite_for_extremely_sharp_targets() -> None:
    _, counting, theta = setup(tau=0.001)  # log-weights in the thousands
    sampler = GFlowNetSampler(counting, np.random.default_rng(0))
    for _ in range(50):
        sampler.update(theta)
    assert np.isfinite(sampler.last_loss)
    assert np.isfinite(sampler.log_probability(np.zeros(1, dtype=int), counting.clean_inputs[:1]))


def test_cost_accounting() -> None:
    _, counting, theta = setup(n=3)
    sampler = GFlowNetSampler(counting, np.random.default_rng(0), batch_size=16, steps_per_update=3)
    snapshot = counting.tracker.snapshot
    assert snapshot().loss_evaluations == 0  # construction is free
    sampler.update(theta)  # clean-input offsets (N) + 3 training batches
    assert snapshot().loss_evaluations == 3 + 3 * 16
    sampler.update(theta)  # same predictor: offsets are reused
    assert snapshot().loss_evaluations == 3 + 6 * 16
    sampler.update(theta + 0.1)  # new predictor: offsets recomputed, training continues
    assert snapshot().loss_evaluations == 2 * 3 + 9 * 16
    sampler.sample(theta, 1000)  # sampling evaluates no losses
    assert snapshot().loss_evaluations == 2 * 3 + 9 * 16
    assert snapshot().gradient_evaluations == 0
    sampler.reweight = True  # reweighting evaluates every draw once
    sampler.sample(theta, 1000)
    assert snapshot().loss_evaluations == 2 * 3 + 9 * 16 + 3 * 1000
    assert snapshot().gradient_evaluations == 0


def test_reproducible_for_a_fixed_seed_and_leaves_global_torch_state_alone() -> None:
    _, counting, theta = setup()
    state = torch.get_rng_state()
    runs = []
    for seed in (4, 4, 5):
        sampler = GFlowNetSampler(counting, np.random.default_rng(seed), batch_size=16)
        for _ in range(10):
            sampler.update(theta)
        runs.append(sampler.sample(theta, 50).x)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])


@pytest.mark.parametrize(("name", "reweight"), [("gflownet", False), ("gflownet_reweighted", True)])
def test_hydra_config_instantiates_sampler_with_overridden_hidden_layers(
    name: str, reweight: bool
) -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"+sampler={name}", "sampler.hidden=[32]"])
    _, counting, theta = setup()
    sampler = instantiate(cfg.sampler, problem=counting, rng=np.random.default_rng(0))
    assert isinstance(sampler, GFlowNetSampler)
    assert sampler.reweight is reweight
    sampler.update(theta)
    linear = [m for m in sampler._policy.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linear) == 2  # one hidden layer plus the output layer
    assert linear[-1].out_features == counting.num_choices  # one logit per step
