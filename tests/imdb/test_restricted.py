from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import logsumexp, softmax

from gflownet_robustml.imdb.data import Review
from gflownet_robustml.imdb.sampling import HeadProblem, Metropolis, TextFlow, importance


def _fixture():
    reviews = [
        Review("a", 0, ["nice", "film"], [0, 1], [["nice", "fine", "good"], ["film", "movie"]], 1),
        Review("b", 1, ["bad", "film"], [0, 1], [["bad", "poor"], ["film", "movie", "picture"]], 2),
    ]
    rng = np.random.default_rng(2)
    features = [rng.normal(size=(len(r.states()), 3)) for r in reviews]
    return reviews, features, HeadProblem(reviews, features, 0.4, 1.2)


def test_reference_matches_finite_difference_and_sampler_costs():
    reviews, features, p = _fixture()
    theta = np.array([0.2, 0.5, -0.3])
    probs, grads = p.reference(theta)
    assert [len(x) for x in probs] == [4, 6]
    for i, (r, phi) in enumerate(zip(reviews, features, strict=True)):
        states = r.states()

        for j, h in enumerate(np.eye(3) * 1e-5):
            values = []
            for w in (theta + h, theta - h):
                logits = phi @ w
                loss = -np.log(expit_gold(logits, r.label))
                score = (loss - p.lam * (states != 0).sum(1)) / (p.lam * p.eps)
                values.append(p.lam * p.eps * logsumexp(score))
            assert abs(grads[i, j] - (values[0] - values[1]) / 2e-5) < 1e-8
        assert len({r.render(x) for x in states}) == len(states)
    assert p.loss_rows == p.grad_rows == 0
    obs = np.repeat(np.arange(2), 20000)
    states, logw = importance(p, theta, obs, np.random.default_rng(8))
    assert p.loss_rows == len(obs)
    for i, r in enumerate(reviews):
        q = softmax(logw[obs == i])
        estimate = np.array([q[(states[obs == i] == x).all(1)].sum() for x in r.states()])
        np.testing.assert_allclose(estimate, probs[i], atol=0.015)
    chains = Metropolis(p, 8, np.random.default_rng(9))
    draws = chains.draw(theta, 32, 20000).reshape(2, 20000, 2)
    for i, r in enumerate(reviews):
        empirical = [(draws[i] == x).all(1).mean() for x in r.states()]
        np.testing.assert_allclose(empirical, probs[i], atol=0.025)


def expit_gold(logits, label):
    return 1 / (1 + np.exp((1 - 2 * label) * logits))


@pytest.mark.parametrize("per_site_logits", [True, False])
def test_masked_policy_normalizes_over_legal_support_after_update(per_site_logits):
    _, _, p = _fixture()
    rng = np.random.default_rng(42)
    flow = TextFlow(p, rng, per_site_logits=per_site_logits)
    flow.adapt(np.ones(3), 2, 16, rng)
    assert p.loss_rows == 34
    with torch.no_grad():
        for i, states in enumerate(p.states):
            _, logp = flow.paths(np.full(len(states), i), fixed=states)
            assert abs(float(logp.exp().sum()) - 1) < 1e-6
        obs = np.repeat(np.arange(p.n), 100)
        draws, _ = flow.paths(obs)
        assert np.all(p.ids(obs, draws) >= 0)


def test_reweighted_untrained_policy_recovers_the_exact_distribution():
    # R / P_w weights with the exact path log-probabilities make any full-support policy a valid
    # importance proposal, so even an untrained policy reproduces the enumerated target.
    _, _, p = _fixture()
    theta = np.array([0.2, 0.5, -0.3])
    probs, _ = p.reference(theta)
    flow = TextFlow(p, np.random.default_rng(3))
    obs = np.repeat(np.arange(p.n), 20000)
    with torch.no_grad():
        states, logp = flow.paths(obs)
    logw = p.reward(theta, obs, states) - logp.numpy().astype(np.float64)
    for i, r in enumerate(p.states):
        q = softmax(logw[obs == i])
        estimate = np.array([q[(states[obs == i] == x).all(1)].sum() for x in r])
        np.testing.assert_allclose(estimate, probs[i], atol=0.015)
