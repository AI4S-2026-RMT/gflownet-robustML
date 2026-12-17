"""Screening helpers: single-substitution states and the stratified selection."""

from __future__ import annotations

import numpy as np
import pytest

from gflownet_robustml.imdb.data import Review
from gflownet_robustml.imdb.screening import Screen, select, single_substitution_states


def _review(name: str, label: int) -> Review:
    return Review(name, label, ["a", "b", "c"], [0, 2], [["a", "x", "y"], ["c", "z"]], 1)


def test_single_substitution_states():
    states = single_substitution_states(_review("r", 1))
    expected = [[0, 0], [1, 0], [2, 0], [0, 1]]
    np.testing.assert_array_equal(states, expected)


def test_select_keeps_most_vulnerable_and_a_random_rest():
    reviews = [_review(f"r{i}", i % 2) for i in range(12)]
    scores = [Screen(r.file, r.label, 0.1, float(i), False) for i, r in enumerate(reviews)]
    chosen, strata = select(reviews, scores, 2, 1, np.random.default_rng(0))
    vulnerable = {r.file for r, s in zip(chosen, strata, strict=True) if s == "vulnerable"}
    assert vulnerable == {"r10", "r8", "r11", "r9"}  # top two scores per label
    random = [r for r, s in zip(chosen, strata, strict=True) if s == "random"]
    assert len(random) == 2 and {r.label for r in random} == {0, 1}
    assert not vulnerable & {r.file for r in random}
    assert strata == ["vulnerable"] * 4 + ["random"] * 2


def test_select_needs_enough_reviews():
    reviews = [_review("r0", 0), _review("r1", 1)]
    scores = [Screen(r.file, r.label, 0.1, 0.2, False) for r in reviews]
    with pytest.raises(ValueError, match="only 1 reviews"):
        select(reviews, scores, 1, 1, np.random.default_rng(0))
