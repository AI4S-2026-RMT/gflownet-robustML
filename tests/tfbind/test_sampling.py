"""Checks on a small synthetic panel with no dependency on cached TFBind data."""

import numpy as np
import pytest
from scipy.special import softmax

from gflownet_robustml.tfbind.panel import Panel
from gflownet_robustml.tfbind.sampling import (
    BATCH,
    TIERS,
    Prior,
    allocate,
    budget,
    estimate,
    proposal,
)


@pytest.fixture
def panel():
    rng = np.random.default_rng(48)
    ids = np.arange(85)
    labels = rng.choice([-1, 1], size=len(ids))
    return Panel(ids, labels, rng.normal(size=(len(ids), 6)), ids[:12], 3, 2.0, 0.125, length=10)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("native", [False, True])
def test_equal_queries_and_rotation(tier, native):
    N = 1024
    updates, samples = TIERS[tier]
    queries = budget(updates, samples, N, native)
    assert queries == updates * BATCH + N + (0 if native else samples * N)
    order = np.random.default_rng(123).permutation(N)
    for cost in (0, 2 * N):
        draws = np.stack([allocate(N, queries - cost, order, i) for i in range(50)])
        assert np.all(draws.sum(axis=1) + cost == queries)
        assert np.ptp(draws.sum(axis=0)) <= 1 and draws.min() > 0


@pytest.mark.parametrize("mh", [False, True])
def test_variable_draws_against_direct_calculation(panel, mh):
    prior = Prior(panel)
    rng1, rng2 = (np.random.default_rng(114) for _ in range(2))
    theta = np.arange(6) / 3
    counts = np.arange(len(panel.anchors)) % 2 + 7
    state = np.repeat(panel.start[:, None], 2, axis=1) if mh else None
    g, final = estimate(prior, theta, rng1, counts, state)
    ids, rows, _ = proposal(prior, rng2, counts)
    if not mh:
        for i in range(len(counts)):
            values = ids[rows == i]
            expected = softmax(4 * panel.losses(theta, values)) @ panel.gradients(theta, values)
            np.testing.assert_allclose(g[i], expected)
        return
    assert state is not None
    # Independent scalar accept/reject calculation using the same order of uniforms.
    draws = rng2.random(len(ids))
    offset = 0
    mean = np.zeros_like(g)
    by_obs = [ids[rows == i] for i in range(len(counts))]
    for j in range(0, counts.max(), 2):
        for i, c in enumerate(counts):
            for k in range(2):
                if j + k >= c:
                    continue
                current = state[i, k]
                candidate = by_obs[i][j + k]
                losses = panel.losses(theta, np.array([current, candidate]))
                if np.log(draws[offset]) < 4 * (losses[1] - losses[0]):
                    state[i, k] = candidate
                mean[i] += panel.gradients(theta, np.array([state[i, k]]))[0] / c
                offset += 1
    assert offset == counts.sum()
    state[counts % 2 == 1] = state[counts % 2 == 1, ::-1]
    np.testing.assert_array_equal(final, state)
    np.testing.assert_allclose(mean, g, atol=1e-12)
