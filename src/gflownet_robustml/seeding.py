"""Reproducible, independent random streams derived from one master seed.

Every stream is a ``SeedSequence`` built from ``seed`` and the keys,
so changing the master seed changes all streams, while different keys
give statistically independent ones. (The problem generator spawns its own
graph/train/test streams from ``SeedSequence(seed)``, which these never collide with.)
"""

from __future__ import annotations

import zlib

import numpy as np

THETA_STREAM = 1  # the fixed predictor snapshot
SAMPLER_STREAM = 2  # sampler runs; further keys: method, checkpoint


def make_rng(seed: int, key: int, *keys: int) -> np.random.Generator:
    """Generator for the stream identified by ``(key, *keys)`` under master seed ``seed``.

    Keys are shifted by one before use: numpy ignores *trailing zeros* in a seed sequence's
    entropy, so ``[3, 1]`` and ``[3, 1, 0]`` would otherwise be the same stream.
    """
    if min((key, *keys)) < 0:
        raise ValueError("stream keys must be non-negative")
    return np.random.default_rng(np.random.SeedSequence([seed, key + 1, *(k + 1 for k in keys)]))


def name_key(name: str) -> int:
    """Stable integer key for a name (independent of dict ordering and ``PYTHONHASHSEED``)."""
    return zlib.crc32(name.encode())
