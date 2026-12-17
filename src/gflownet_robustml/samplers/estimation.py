"""Turn samples into gradient estimates; shared by all samplers so they are compared fairly."""

from __future__ import annotations

import numpy as np

from gflownet_robustml.problems.base import Array, Problem
from gflownet_robustml.samplers.base import Samples

MAX_GRADIENT_ENTRIES = 1 << 24  # per-sample gradients held at once (128 MB in float64)


def estimate_gradients(problem: Problem, theta: Array, samples: Samples) -> Array:
    """Estimate ``G_i = E_{P*(.|i)}[grad_theta f]`` for every observation, shape ``(N, p)``.

    Weighted average of ``loss_gradient`` over each observation's samples, with the
    self-normalized weights of :class:`Samples`. Costs one gradient evaluation per sample.
    Observations are processed in blocks so that at most about ``MAX_GRADIENT_ENTRIES``
    per-sample gradient entries exist at once (predictors with many parameters would otherwise
    need gigabytes); the result and the cost do not depend on the blocking.
    """
    n, s, d = samples.x.shape
    weights = samples.weights
    p = int(np.size(theta))
    block = max(1, MAX_GRADIENT_ENTRIES // max(1, s * p))
    out = np.empty((n, p))
    for start in range(0, n, block):
        stop = min(n, start + block)
        obs = np.repeat(np.arange(start, stop), s)
        grads = problem.loss_gradient(theta, obs, samples.x[start:stop].reshape(-1, d))
        out[start:stop] = np.einsum(
            "ns,nsp->np", weights[start:stop], grads.reshape(stop - start, s, p)
        )
    return out
