"""The interface that samplers, the exact reference and training code rely on.

A *problem* fixes the observations and the model family. For an observation ``i`` and a
predictor ``theta`` it defines the unnormalized adversarial weight ``R_theta(z | z_i)`` over
perturbations ``z`` of that observation (spec section 1). Samplers only ever see this weight and
the loss gradient; they never see the normalizing constant.

Perturbations are represented as arrays of ``num_choices`` discrete entries. Their encoding is
problem-specific: +-1 measurements for the binary problem, option indices for a
:class:`CategoricalProblem`. Methods take a *batch of (observation, perturbation) pairs*, so
callers control memory: ``obs`` has shape ``(B,)`` and ``x`` has shape ``(B, num_choices)``.

The protocol mirrors the paper's general formulation (loss ``f``, change cost, ``lambda``,
``epsilon``, reference ``nu``). It grows only when a second problem (e.g. the IMDB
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

    @property
    def clean_inputs(self) -> IntArray:
        """The clean observations, as perturbations with zero change; ``(N, num_choices)``."""
        ...

    @property
    def observation_features(self) -> Array:
        """Real-valued description of each observation (inputs and labels), ``(N, F)``.

        What a learned sampler conditions on; the same row identifies the same observation.
        """
        ...

    @property
    def separable(self) -> bool:
        """True if ``log_weight`` is a sum of independent per-choice terms (exact coordinatewise
        sampling is then valid). For the binary problem this holds iff ``gamma == 0``."""
        ...

    @property
    def lam(self) -> float:
        """Transport penalty ``lambda``."""
        ...

    @property
    def epsilon(self) -> float:
        """Entropic regularization ``epsilon``."""
        ...

    @property
    def log_reference(self) -> float:
        """``log nu(z)`` of the (uniform) reference distribution."""
        ...

    def loss(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        """``f(theta, x)`` for each pair, shape ``(B,)``."""
        ...

    def change_cost(self, obs: IntArray, x: IntArray) -> Array:
        """``||z_obs - x||^2`` for each pair, shape ``(B,)``."""
        ...

    def log_weight(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        """``log R_theta(x | obs) - log_reference``, i.e. ``(f - lam * cost) / (lam * eps)``.

        The constant ``nu`` is dropped because it is shared by all ``x``; it cancels in every
        conditional probability.
        """
        ...

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        """``grad_theta f(theta, x)``, shape ``(B, num_parameters)``."""
        ...


class EnumerableProblem(Problem, Protocol):
    """A problem small enough to list every allowed perturbation (needed for the exact reference).

    Only evaluation code may use this; samplers must work from ``Problem`` alone.
    """

    def perturbations(self, obs: int) -> IntArray:
        """All allowed perturbations of observation ``obs``, shape ``(S, num_choices)``."""
        ...


class CategoricalProblem(Problem, Protocol):
    """Perturbations made of independent categorical choices under a shared change budget.

    Entry ``j`` of a perturbation of observation ``i`` is an option index in
    ``{0, ..., arity[i, j] - 1}``; option ``0`` is the clean value, so ``clean_inputs`` is all
    zeros. At most ``max_changes[i]`` entries may be nonzero. A word-substitution attack is the
    motivating case: sites are editable word positions, options are the original word and its
    allowed replacements, and the budget limits the number of replaced words.

    Samplers for this protocol must respect both constraints; ``log_weight`` is only defined on
    legal perturbations.
    """

    @property
    def arity(self) -> IntArray:
        """Number of options at every site, ``(N, num_choices)``; at least one (the clean value)."""
        ...

    @property
    def max_changes(self) -> IntArray:
        """Maximum number of sites that may differ from the clean value, ``(N,)``."""
        ...
