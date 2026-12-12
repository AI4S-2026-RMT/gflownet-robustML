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
from gflownet_robustml.samplers import MetropolisSampler, estimate_gradients

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def setup(d: int = 5, n: int = 2, gamma: float = 1.0, tau: float = 0.6, seed: int = 0):
    problem = BinaryClassificationProblem.generate(d=d, n=n, gamma=gamma, tau=tau, seed=seed)
    counting = CountingProblem(problem, CostTracker())
    theta = np.random.default_rng(seed).uniform(-1.5, 1.5, size=d)
    return problem, counting, theta


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chains": 0},
        {"steps_per_update": -1},
        {"joint_probability": 1.5},
        {"joint_size": 0},
        {"joint_size": 99},
        {"init": "data"},
        {"init": "mixed", "chains": 1},
    ],
)
def test_rejects_invalid_parameters(kwargs: dict) -> None:
    _, counting, _ = setup()
    with pytest.raises(ValueError):
        MetropolisSampler(counting, np.random.default_rng(0), **kwargs)


@pytest.mark.parametrize("init", ["random", "clean", "mixed"])
def test_chain_starts_follow_init_and_cost_nothing(init: str) -> None:
    problem, counting, _ = setup(d=8, n=3)
    chains = 6
    states = MetropolisSampler(
        counting,
        np.random.default_rng(5),
        chains=chains,
        init=init,  # type: ignore[arg-type]
    ).states
    random_states = MetropolisSampler(
        counting, np.random.default_rng(5), chains=chains, init="random"
    ).states
    n_clean = {"random": 0, "clean": chains, "mixed": chains // 2}[init]
    clean = np.broadcast_to(problem.clean_inputs[:, None, :], states.shape)
    np.testing.assert_array_equal(states[:, :n_clean], clean[:, :n_clean])
    # the other chains are exactly the uniform starts of init="random" with the same seed
    np.testing.assert_array_equal(states[:, n_clean:], random_states[:, n_clean:])
    assert counting.tracker.snapshot().loss_evaluations == 0  # starts need no weights


def test_num_samples_must_be_a_multiple_of_chains() -> None:
    _, counting, theta = setup()
    sampler = MetropolisSampler(counting, np.random.default_rng(0), chains=8)
    with pytest.raises(ValueError):
        sampler.sample(theta, 12)


def test_proposal_masks_flip_one_or_joint_size_bits() -> None:
    _, counting, _ = setup(d=8)
    sampler = MetropolisSampler(
        counting, np.random.default_rng(0), joint_probability=0.25, joint_size=3
    )
    sizes = sampler._proposal_masks(20_000).sum(axis=1)
    assert set(np.unique(sizes)) == {1, 3}
    assert (sizes == 3).mean() == pytest.approx(0.25, abs=0.02)
    # every bit is equally likely to be flipped (symmetric proposal)
    freq = sampler._proposal_masks(40_000).mean(axis=0)
    np.testing.assert_allclose(freq, freq.mean(), atol=0.01)


@pytest.mark.parametrize(
    "joint_probability, init", [(0.0, "random"), (0.2, "random"), (0.0, "clean"), (0.2, "mixed")]
)
def test_long_run_matches_the_exact_distribution(joint_probability: float, init: str) -> None:
    # the chain start changes burn-in only, never the stationary distribution
    problem, counting, theta = setup()
    sampler = MetropolisSampler(
        counting,
        np.random.default_rng(0),
        steps_per_update=200,
        joint_probability=joint_probability,
        init=init,  # type: ignore[arg-type]
    )
    sampler.update(theta)
    samples = sampler.sample(theta, 8 * 20_000)
    for i in range(problem.num_observations):
        exact = conditional_distribution(problem, theta, i)
        empirical = np.bincount(encode_inputs(samples.x[i]), minlength=2**problem.d)
        empirical = empirical / len(samples.x[i])
        order = encode_inputs(exact.perturbations)
        assert 0.5 * np.abs(empirical[order] - exact.probabilities).sum() < 0.03


def test_flat_target_accepts_almost_every_move() -> None:
    _, counting, theta = setup(tau=1e6)
    sampler = MetropolisSampler(counting, np.random.default_rng(0))
    sampler.update(theta)
    assert sampler.acceptance_rate > 0.99


def test_cost_counts_initial_weights_refreshes_and_every_proposal() -> None:
    _, counting, theta = setup(n=3)
    sampler = MetropolisSampler(counting, np.random.default_rng(0), chains=8, steps_per_update=16)
    per_step = 3 * 8
    evals = lambda: counting.tracker.snapshot().loss_evaluations  # noqa: E731
    assert evals() == 0  # construction is free: uniform states need no weights
    sampler.update(theta)
    assert evals() == per_step + 16 * per_step  # initial weights + burn-in proposals
    sampler.update(theta)  # same predictor: no refresh, just more transitions
    assert evals() == per_step + 2 * 16 * per_step
    sampler.update(theta + 0.1)  # new predictor: refresh current states, then continue
    assert evals() == 2 * per_step + 3 * 16 * per_step
    sampler.sample(theta + 0.1, 16)  # 2 transitions per chain
    assert evals() == 2 * per_step + 3 * 16 * per_step + 2 * per_step


def test_chains_continue_across_predictor_updates_and_sampling() -> None:
    _, counting, theta = setup()
    sampler = MetropolisSampler(counting, np.random.default_rng(0), chains=4)
    sampler.update(theta)
    before = sampler.states
    samples = sampler.sample(theta + 0.2, 4)  # one transition per chain, new predictor
    first = samples.x[:, :4]
    # individual flips only: each chain moved at most one bit from where it was
    assert ((first != before).sum(axis=-1) <= 1).all()
    np.testing.assert_array_equal(sampler.states, first)  # the sampler keeps the last state


def test_retains_every_visited_state_including_rejections() -> None:
    _, counting, theta = setup(tau=0.05)  # sharp target: most moves are rejected
    sampler = MetropolisSampler(counting, np.random.default_rng(0), chains=2)
    sampler.update(theta)
    samples = sampler.sample(theta, 200)
    assert samples.x.shape == (2, 200, 5)
    chain0 = samples.x[0, 0::2]  # consecutive states of one chain
    repeats = (chain0[1:] == chain0[:-1]).all(axis=1).mean()
    assert repeats > 0.5


def test_gradient_estimate_converges_with_long_runs() -> None:
    problem, counting, theta = setup(d=8, n=6)
    exact = enumerate_reference(problem, theta).gradients
    sampler = MetropolisSampler(
        counting, np.random.default_rng(0), steps_per_update=300, joint_probability=0.2
    )
    sampler.update(theta)
    estimate = estimate_gradients(counting, theta, sampler.sample(theta, 8 * 5000))
    assert gradient_errors(estimate, exact).per_observation < 0.1


def test_is_reproducible_for_a_fixed_seed() -> None:
    _, counting, theta = setup()
    runs = []
    for _ in range(2):
        sampler = MetropolisSampler(counting, np.random.default_rng(3), joint_probability=0.2)
        sampler.update(theta)
        runs.append(sampler.sample(theta, 64).x)
    np.testing.assert_array_equal(runs[0], runs[1])


@pytest.mark.parametrize("name", ["mcmc_individual", "mcmc_joint"])
def test_hydra_configs_instantiate_samplers(name: str) -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"+sampler={name}", "sampler.chains=4"])
    _, counting, _ = setup()
    sampler = instantiate(cfg.sampler, problem=counting, rng=np.random.default_rng(0))
    assert isinstance(sampler, MetropolisSampler)
    assert sampler.chains == 4
    assert (sampler.joint_probability > 0) == (name == "mcmc_joint")
    assert sampler.init == "mixed"
