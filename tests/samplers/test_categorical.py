"""Categorical samplers against exact enumeration of a small cached-head problem.

Thresholds come from measurements on seeds 0-2 of this fixture (eps = 2): total variation of
the uniform proposal <= 0.013 (60k draws), IS <= 0.024 (S = 20k), Metropolis <= 0.033 (seed 1,
S = 40k after 200 burn-in steps), per-site GFlowNet policy <= 0.023 after 1,000 updates, and
reweighted untrained GFlowNet <= 0.037 (S = 20k; unweighted >= 0.39).
Weighted proposals (rates -2 and 0.7) <= 0.014 (60k draws) and prior IS <= 0.032 (S = 20k).
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from gflownet_robustml.metrics import CostTracker, CountingCategoricalProblem
from gflownet_robustml.problems import CachedHeadProblem, legal_states
from gflownet_robustml.reference import conditional_distribution
from gflownet_robustml.samplers import (
    CategoricalGFlowNetSampler,
    CategoricalImportanceSampler,
    CategoricalMetropolisSampler,
    LegalProposal,
    Samples,
    UniformLegalProposal,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
ARITY = [[3, 2, 4, 2, 3], [2, 3, 3, 2, 2], [4, 2, 2, 3, 2]]
CAPS = [2, 1, 3]


def setup(seed: int = 1, caps: list[int] | None = None, epsilon: float = 2.0):
    caps = CAPS if caps is None else caps
    rng = np.random.default_rng(seed)
    features = [
        rng.normal(size=(len(legal_states(a, c)), 5)) for a, c in zip(ARITY, caps, strict=True)
    ]
    problem = CachedHeadProblem(features, [1, 0, 1], ARITY, caps, 0.4, epsilon)
    return problem, CountingCategoricalProblem(problem, CostTracker()), rng.normal(size=5)


def weighted_tv(problem: CachedHeadProblem, theta: np.ndarray, samples: Samples) -> list[float]:
    result = []
    for i in range(problem.num_observations):
        exact = conditional_distribution(problem, theta, i)
        index = {tuple(s): k for k, s in enumerate(exact.perturbations)}
        empirical = np.zeros(len(index))
        for x, w in zip(samples.x[i], samples.weights[i], strict=True):
            empirical[index[tuple(x)]] += w
        result.append(0.5 * float(np.abs(empirical - exact.probabilities).sum()))
    return result


def policy_tv(sampler: CategoricalGFlowNetSampler, problem, theta, i: int) -> float:
    exact = conditional_distribution(problem, theta, i)
    obs = np.full(len(exact.perturbations), i)
    policy = np.exp(sampler.log_probability(obs, exact.perturbations))
    return 0.5 * float(np.abs(policy - exact.probabilities).sum())


def assert_legal(problem: CachedHeadProblem, samples: Samples) -> None:
    n, s, d = samples.x.shape
    problem.features(np.repeat(np.arange(n), s), samples.x.reshape(-1, d))  # raises if illegal


# ---------------------------------------------------------------------- uniform proposal


def test_uniform_proposal_is_uniform_over_each_legal_set() -> None:
    problem, _, _ = setup()
    proposal = UniformLegalProposal(problem.arity, problem.max_changes)
    sizes = [len(problem.perturbations(i)) for i in range(3)]
    np.testing.assert_allclose(np.exp(proposal.log_support_size), sizes)
    for i, size in enumerate(sizes):
        draws = proposal.draw(np.full(60_000, i), np.random.default_rng(i))
        index = {tuple(s): k for k, s in enumerate(problem.perturbations(i))}
        counts = np.bincount([index[tuple(x)] for x in draws], minlength=size) / len(draws)
        assert 0.5 * np.abs(counts - 1 / size).sum() < 0.03


def test_uniform_proposal_respects_a_zero_budget() -> None:
    proposal = UniformLegalProposal(np.array([[3, 4]]), np.array([0]))
    assert (proposal.draw(np.zeros(100, dtype=int), np.random.default_rng(0)) == 0).all()


# ---------------------------------------------------------------------- importance sampling


def test_importance_sampling_matches_exact_and_costs_one_loss_per_draw() -> None:
    problem, counting, theta = setup()
    samples = CategoricalImportanceSampler(counting, np.random.default_rng(0)).sample(theta, 20_000)
    assert_legal(problem, samples)
    assert max(weighted_tv(problem, theta, samples)) < 0.05
    snapshot = counting.tracker.snapshot()
    assert (snapshot.loss_evaluations, snapshot.gradient_evaluations) == (3 * 20_000, 0)


@pytest.mark.parametrize("rate", [-2.0, 0.7])
def test_weighted_proposal_matches_brute_force(rate: float) -> None:
    problem, _, _ = setup()
    proposal = LegalProposal(problem.arity, problem.max_changes, rate)
    for i in range(3):
        states = problem.perturbations(i)
        weights = np.exp(rate * np.count_nonzero(states, axis=1))
        expected = weights / weights.sum()
        log_q = proposal.log_probability(np.full(len(states), i), states)
        np.testing.assert_allclose(np.exp(log_q), expected, rtol=1e-12)
        draws = proposal.draw(np.full(60_000, i), np.random.default_rng(i))
        index = {tuple(s): k for k, s in enumerate(states)}
        counts = np.bincount([index[tuple(x)] for x in draws], minlength=len(states))
        assert 0.5 * np.abs(counts / len(draws) - expected).sum() < 0.03


def test_prior_importance_sampling_weights_are_the_loss_term_and_match_exact() -> None:
    problem, counting, theta = setup()
    sampler = CategoricalImportanceSampler(counting, np.random.default_rng(0), proposal="prior")
    samples = sampler.sample(theta, 20_000)
    assert_legal(problem, samples)
    assert max(weighted_tv(problem, theta, samples)) < 0.05
    assert samples.log_weights is not None
    n, s, d = samples.x.shape
    obs = np.repeat(np.arange(n), s)
    loss = problem.loss(theta, obs, samples.x.reshape(-1, d)).reshape(n, s)
    # target / prior = exp(loss / (lam * eps)) up to a constant per observation
    offset = samples.log_weights - loss / (problem.lam * problem.epsilon)
    np.testing.assert_allclose(offset - offset[:, :1], 0.0, atol=1e-9)
    snapshot = counting.tracker.snapshot()
    assert (snapshot.loss_evaluations, snapshot.gradient_evaluations) == (3 * 20_000, 0)


def test_importance_sampling_rejects_unknown_proposals_and_other_costs() -> None:
    _, counting, _ = setup()
    with pytest.raises(ValueError, match="proposal must be"):
        CategoricalImportanceSampler(counting, np.random.default_rng(0), proposal="beta")

    class Doubled(CachedHeadProblem):
        def change_cost(self, obs, x):
            return 2 * super().change_cost(obs, x)

    rng = np.random.default_rng(1)
    features = [
        rng.normal(size=(len(legal_states(a, c)), 5)) for a, c in zip(ARITY, CAPS, strict=True)
    ]
    doubled = Doubled(features, [1, 0, 1], ARITY, CAPS, 0.4, 2.0)
    with pytest.raises(ValueError, match="count changed sites"):
        CategoricalImportanceSampler(doubled, np.random.default_rng(0), proposal="prior")


# ---------------------------------------------------------------------- Metropolis


@pytest.mark.parametrize("kwargs", [{"chains": 0}, {"steps_per_update": -1}])
def test_metropolis_rejects_invalid_parameters(kwargs: dict) -> None:
    _, counting, _ = setup()
    with pytest.raises(ValueError):
        CategoricalMetropolisSampler(counting, np.random.default_rng(0), **kwargs)


def test_metropolis_matches_exact_and_stays_legal() -> None:
    problem, counting, theta = setup()
    sampler = CategoricalMetropolisSampler(counting, np.random.default_rng(0), steps_per_update=200)
    sampler.update(theta)
    samples = sampler.sample(theta, 40_000)
    assert_legal(problem, samples)
    assert max(weighted_tv(problem, theta, samples)) < 0.08
    assert 0 < sampler.acceptance_rate < 1


def test_metropolis_cost_accounting() -> None:
    # With budget >= d, every proposal is legal and evaluated: N * chains per transition.
    _, counting, theta = setup(caps=[5, 5, 5])
    sampler = CategoricalMetropolisSampler(counting, np.random.default_rng(0), chains=4)
    sampler.update(theta)  # sync (12) + 16 transitions
    assert counting.tracker.snapshot().loss_evaluations == 12 * (1 + 16)
    sampler.sample(theta, 8)  # same theta: no sync, 2 transitions
    assert counting.tracker.snapshot().loss_evaluations == 12 * (1 + 16 + 2)
    # With a zero budget every proposal is illegal: free, and chains stay clean.
    _, zero, theta = setup(caps=[0, 0, 0])
    stuck = CategoricalMetropolisSampler(zero, np.random.default_rng(0), chains=4)
    stuck.update(theta)
    assert zero.tracker.snapshot().loss_evaluations == 12
    assert (stuck.states == 0).all()


def test_metropolis_requires_multiples_of_chains() -> None:
    _, counting, theta = setup()
    with pytest.raises(ValueError, match="multiple"):
        CategoricalMetropolisSampler(counting, np.random.default_rng(0)).sample(theta, 10)


# ---------------------------------------------------------------------- GFlowNet


@pytest.mark.parametrize(
    "kwargs",
    [{"hidden": []}, {"learning_rate": 0.0}, {"batch_size": 0}, {"exploration": 1.0}],
)
def test_gflownet_rejects_invalid_parameters(kwargs: dict) -> None:
    _, counting, _ = setup()
    with pytest.raises(ValueError):
        CategoricalGFlowNetSampler(counting, np.random.default_rng(0), **kwargs)


@pytest.mark.parametrize("per_site_logits", [True, False])
def test_gflownet_policy_normalizes_over_the_legal_set(per_site_logits: bool) -> None:
    problem, counting, theta = setup()
    sampler = CategoricalGFlowNetSampler(
        counting, np.random.default_rng(0), per_site_logits=per_site_logits
    )
    for _ in range(5):
        sampler.update(theta)
    for i in range(3):
        states = problem.perturbations(i)
        total = np.exp(sampler.log_probability(np.full(len(states), i), states)).sum()
        assert total == pytest.approx(1.0, abs=1e-5)
    assert_legal(problem, sampler.sample(theta, 200))


def test_gflownet_training_matches_the_exact_distribution() -> None:
    problem, counting, theta = setup()
    sampler = CategoricalGFlowNetSampler(counting, np.random.default_rng(1))
    assert max(policy_tv(sampler, problem, theta, i) for i in range(3)) > 0.2
    for _ in range(1000):
        sampler.update(theta)
    assert max(policy_tv(sampler, problem, theta, i) for i in range(3)) < 0.06


def test_gflownet_reweighting_uses_exact_path_probabilities_and_removes_bias() -> None:
    problem, counting, theta = setup()
    sampler = CategoricalGFlowNetSampler(counting, np.random.default_rng(1), reweight=True)
    samples = sampler.sample(theta, 20_000)
    assert samples.log_weights is not None
    n, s, d = samples.x.shape
    obs = np.repeat(np.arange(n), s)
    x = samples.x.reshape(-1, d)
    expected = problem.log_weight(theta, obs, x) - sampler.log_probability(obs, x)
    np.testing.assert_allclose(samples.log_weights.ravel(), expected, atol=1e-4)
    assert max(weighted_tv(problem, theta, samples)) < 0.08
    plain = Samples(x=samples.x)  # the same draws, equally weighted
    assert min(weighted_tv(problem, theta, plain)) > 0.3


def test_gflownet_cost_accounting() -> None:
    _, counting, theta = setup()
    sampler = CategoricalGFlowNetSampler(
        counting, np.random.default_rng(0), batch_size=16, steps_per_update=3
    )
    snapshot = counting.tracker.snapshot
    sampler.update(theta)  # N offsets + 3 batches
    assert snapshot().loss_evaluations == 3 + 3 * 16
    sampler.update(theta + 0.1)  # new predictor: offsets again
    assert snapshot().loss_evaluations == 2 * 3 + 6 * 16
    sampler.sample(theta, 100)
    assert snapshot().loss_evaluations == 2 * 3 + 6 * 16
    sampler.reweight = True
    sampler.sample(theta, 100)
    assert snapshot().loss_evaluations == 2 * 3 + 6 * 16 + 3 * 100
    assert snapshot().gradient_evaluations == 0


def test_gflownet_is_reproducible_and_leaves_global_torch_state_alone() -> None:
    _, counting, theta = setup()
    state = torch.get_rng_state()
    runs = []
    for seed in (4, 4, 5):
        sampler = CategoricalGFlowNetSampler(counting, np.random.default_rng(seed), batch_size=16)
        for _ in range(5):
            sampler.update(theta)
        runs.append(sampler.sample(theta, 50).x)
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])


# ---------------------------------------------------------------------- hydra


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("categorical_importance", CategoricalImportanceSampler),
        ("categorical_importance_prior", CategoricalImportanceSampler),
        ("categorical_mcmc", CategoricalMetropolisSampler),
        ("categorical_gflownet", CategoricalGFlowNetSampler),
        ("categorical_gflownet_reweighted", CategoricalGFlowNetSampler),
    ],
)
def test_hydra_configs_instantiate(name: str, cls: type) -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"+sampler={name}"])
    problem, counting, theta = setup()
    sampler = instantiate(cfg.sampler, problem=counting, rng=np.random.default_rng(0))
    assert isinstance(sampler, cls)
    sampler.update(theta)
    assert_legal(problem, sampler.sample(theta, 16))
