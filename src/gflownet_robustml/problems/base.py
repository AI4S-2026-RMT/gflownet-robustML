"""The interface that samplers, the exact reference and training code rely on.

A *problem* fixes the observations and the model family. For an observation ``i`` and a
predictor ``theta`` it defines the unnormalized adversarial weight ``R_theta(z | z_i)`` over
perturbations ``z`` of that observation (spec section 1). Samplers only ever see this weight and
the loss gradient; they never see the normalizing constant.

Perturbations are represented as arrays of ``num_choices`` discrete entries (here: +-1 bits).
Methods take a *batch of (observation, perturbation) pairs*, so callers control memory: ``obs``
has shape ``(B,)`` and ``x`` has shape ``(B, num_choices)``.

This protocol is deliberately small. It grows only when a second problem (e.g. the IMDB
word-substitution application) shows what is genuinely shared.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.integer]


class Problem(Protocol):
    @property
    def num_observations(self) -> int:
        """Number of clean observations ``N``."""
        ...

    @property
    def num_choices(self) -> int:
        """Number of discrete entries ``d`` that make up one perturbation."""
        ...

    @property
    def num_parameters(self) -> int:
        """Dimension ``p`` of the predictor ``theta``."""
        ...

    def log_weight(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        """``log R_theta(x | obs)`` up to a constant that is shared by all ``x`` of one obs."""
        ...

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        """``grad_theta f(theta, x)``, shape ``(B, num_parameters)``."""
        ...
