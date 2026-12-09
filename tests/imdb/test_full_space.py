"""Validate the full-space dynamic program and its learned proposal by small enumeration."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import softmax

from gflownet_robustml.imdb.data import Review
from gflownet_robustml.imdb.full_space import EditSpace, WordFlow


@pytest.mark.parametrize("cap", [0, 1, 3])
def test_prior_and_learned_probabilities(cap: int):
    review = Review(
        "fixture",
        1,
        ["a", "b", "c"],
        [0, 1, 2],
        [["a", "p", "q"], ["b", "r"], ["c", "s", "t", "u"]],
        cap,
    )
    space = EditSpace(review, epsilon=1.5)
    states = review.states()
    prior = softmax(-np.count_nonzero(states, axis=1) / 1.5)
    np.testing.assert_allclose(space.log_prior(states), np.log(prior))
    with torch.random.fork_rng():
        torch.manual_seed(31)
        flow = WordFlow()
        bias, _ = flow(space)
    np.testing.assert_allclose(space.log_policy(states, bias).detach().exp(), prior, atol=1e-6)
    # A nonzero learned bias changes conditional choices. Check drawing and scoring agree.
    rng = np.random.default_rng(14)
    offsets = rng.normal(size=bias.shape)
    mass = space.log_policy(states, torch.as_tensor(offsets)).exp().numpy()
    assert mass.sum() == pytest.approx(1)
    draws = space.draw(rng, 15000, offsets)
    assert np.all(np.count_nonzero(draws, axis=1) <= cap)
    empirical = [(draws == s).all(1).mean() for s in states]
    np.testing.assert_allclose(empirical, mass, atol=0.014)
