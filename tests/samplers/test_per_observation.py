"""Per-observation samplers: views, cost accounting, and the reweighted target."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from gflownet_robustml.metrics import CostTracker, CountingCategoricalProblem
from gflownet_robustml.problems import CachedHeadProblem, legal_states
from gflownet_robustml.reference import conditional_distribution
from gflownet_robustml.samplers import CategoricalGFlowNetSampler, Samples
from gflownet_robustml.samplers.per_observation import ObservationView, PerObservationSampler

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sampler"
ARITY = [[3, 2, 4, 2, 3], [2, 3, 3, 2, 2], [4, 2, 2, 3, 2]]
CAPS = [2, 1, 3]


def setup(seed: int = 1):
    """The small cached-head problem of ``test_categorical.py``."""
    rng = np.random.default_rng(seed)
    features = [
        rng.normal(size=(len(legal_states(a, c)), 5)) for a, c in zip(ARITY, CAPS, strict=True)
    ]
    problem = CachedHeadProblem(features, [1, 0, 1], ARITY, CAPS, 0.4, 2.0)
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


def policy_tv(sampler: PerObservationSampler, problem: CachedHeadProblem, theta, i: int) -> float:
    exact = conditional_distribution(problem, theta, i)
    obs = np.full(len(exact.perturbations), i)
    policy = np.exp(sampler.log_probability(obs, exact.perturbations))
    return 0.5 * float(np.abs(policy - exact.probabilities).sum())


def _inner(**kwargs):
    def build(problem, rng):
        return CategoricalGFlowNetSampler(problem, rng, hidden=[32], batch_size=32, **kwargs)

    return build


def test_view_maps_to_its_observation():
    problem, _, theta = setup()
    view = ObservationView(problem, 2)
    x = problem.perturbations(2)
    np.testing.assert_allclose(
        view.log_weight(theta, np.zeros(len(x), int), x),
        problem.log_weight(theta, np.full(len(x), 2), x),
    )
    np.testing.assert_array_equal(view.arity, problem.arity[[2]])
    assert view.num_observations == 1 and view.max_changes[0] == problem.max_changes[2]
    with pytest.raises(ValueError, match="only has observation 0"):
        view.loss(theta, np.ones(1, int), x[:1])


def test_costs_shapes_and_policy_probabilities():
    problem, counting, theta = setup()
    sampler = PerObservationSampler(counting, np.random.default_rng(0), _inner(reweight=True))
    sampler.update(theta)
    # each inner network: 3 offsets in total (one per observation) + one batch of 32
    assert counting.tracker.snapshot().loss_evaluations == 3 * (1 + 32)
    samples = sampler.sample(theta, 10)
    assert samples.x.shape == (3, 10, 5) and samples.log_weights is not None
    assert counting.tracker.snapshot().loss_evaluations == 3 * (1 + 32) + 30
    for i, inner in enumerate(sampler.samplers):
        x = problem.perturbations(i)
        np.testing.assert_allclose(
            sampler.log_probability(np.full(len(x), i), x),
            inner.log_probability(np.zeros(len(x), int), x),  # type: ignore[attr-defined]
        )


def test_reweighted_per_observation_sampler_matches_exact():
    problem, counting, theta = setup()
    sampler = PerObservationSampler(counting, np.random.default_rng(1), _inner(reweight=True))
    tv = weighted_tv(problem, theta, sampler.sample(theta, 20000))
    assert max(tv) < 0.04  # same budget as the shared reweighted test (<= 0.037)


def test_training_fits_each_observation():
    problem, counting, theta = setup()
    sampler = PerObservationSampler(counting, np.random.default_rng(2), _inner(learning_rate=0.01))
    before = [policy_tv(sampler, problem, theta, i) for i in range(3)]
    for _ in range(300):
        sampler.update(theta)
    after = [policy_tv(sampler, problem, theta, i) for i in range(3)]
    assert max(after) < 0.1 and all(a < b for a, b in zip(after, before, strict=True))


def test_hydra_config_instantiates_with_overrides():
    _, counting, theta = setup()
    cfg = OmegaConf.merge(
        OmegaConf.load(CONFIG / "per_review_gflownet_reweighted.yaml"),
        {"inner": {"hidden": [16], "batch_size": 8}},
    )
    sampler = instantiate(cfg, problem=counting, rng=np.random.default_rng(3))
    assert isinstance(sampler, PerObservationSampler) and len(sampler.samplers) == 3
    inner = sampler.samplers[0]
    assert isinstance(inner, CategoricalGFlowNetSampler)
    assert inner.batch_size == 8 and inner.reweight
    sampler.update(theta)
