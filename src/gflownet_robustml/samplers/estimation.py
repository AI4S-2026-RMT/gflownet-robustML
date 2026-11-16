"""Turn samples into gradient estimates; shared by all samplers so they are compared fairly."""

from __future__ import annotations

import numpy as np

from gflownet_robustml.problems.base import Array, Problem
from gflownet_robustml.samplers.base import Samples


def estimate_gradients(problem: Problem, theta: Array, samples: Samples) -> Array:
    """Estimate ``G_i = E_{P*(.|i)}[grad_theta f]`` for every observation, shape ``(N, p)``.

    Weighted average of ``loss_gradient`` over each observation's samples, with the
    self-normalized weights of :class:`Samples`. Costs one gradient evaluation per sample.
    """
    n, s, d = samples.x.shape
    obs = np.repeat(np.arange(n), s)
    grads = problem.loss_gradient(theta, obs, samples.x.reshape(n * s, d))
    return np.einsum("ns,nsp->np", samples.weights, grads.reshape(n, s, -1))
