"""Fixed snapshots independent of the problem and sampler random streams."""

from __future__ import annotations

import numpy as np

from gflownet_robustml.problems.base import Array


def uniform_snapshot(d: int, seed: int, bound: float = 1.5) -> Array:
    """An untrained classifier, as in the prototype; not an ERM initialization."""
    if not 0 < bound <= 2:
        raise ValueError("snapshot bound must lie in (0, 2]")
    return np.random.default_rng(np.random.SeedSequence([seed, 614])).uniform(-bound, bound, d)
