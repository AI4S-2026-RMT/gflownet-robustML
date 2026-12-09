"""Compute-cost accounting shared by every method (spec: "one shared counter").

Costs are measured, not self-reported: samplers receive a :class:`CountingProblem` instead of
the raw problem, so every call that evaluates the loss is charged automatically and a method
cannot forget (or choose) what to count. Charging rules:

* one **loss evaluation** = one evaluation of ``f`` on one full input, i.e. one row passed to
  ``loss`` or ``log_weight`` (the weight needs ``f``);
* one **gradient evaluation** = one row passed to ``loss_gradient``;
* ``change_cost`` and the constants are free.

A method's cost includes everything it needs: setup, training, burn-in and rejected proposals.
Work that is only for evaluation (exact references, error computation) runs inside
:meth:`CostTracker.paused`, which excludes it from both counts and wall-clock time. Work that
must be charged to one result but not carried into later ones (a checkpoint's gradient estimate
while a sampler keeps training) runs inside :meth:`CostTracker.side_cost`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from gflownet_robustml.problems.base import Array, CategoricalProblem, IntArray, Problem


@dataclass(frozen=True)
class CostSnapshot:
    """Cumulative cost at one moment, e.g. a checkpoint row."""

    loss_evaluations: int
    gradient_evaluations: int
    seconds: float

    def __add__(self, other: CostSnapshot) -> CostSnapshot:
        return CostSnapshot(
            self.loss_evaluations + other.loss_evaluations,
            self.gradient_evaluations + other.gradient_evaluations,
            self.seconds + other.seconds,
        )

    def __sub__(self, other: CostSnapshot) -> CostSnapshot:
        """Cost accrued between two snapshots of the same tracker."""
        return CostSnapshot(
            self.loss_evaluations - other.loss_evaluations,
            self.gradient_evaluations - other.gradient_evaluations,
            self.seconds - other.seconds,
        )


@dataclass
class SideCost:
    """Cost of a :meth:`CostTracker.side_cost` block, filled in when the block exits."""

    cost: CostSnapshot = field(default_factory=lambda: CostSnapshot(0, 0, 0.0))


class CostTracker:
    """Counts evaluations and wall-clock time since creation, minus paused sections.

    Create one tracker per method run, immediately before its work starts.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._elapsed = 0.0
        self._running_since: float | None = clock()
        self._pause_depth = 0
        self._loss_evaluations = 0
        self._gradient_evaluations = 0

    def add_loss_evaluations(self, n: int) -> None:
        if self._pause_depth == 0:
            self._loss_evaluations += n

    def add_gradient_evaluations(self, n: int) -> None:
        if self._pause_depth == 0:
            self._gradient_evaluations += n

    @property
    def seconds(self) -> float:
        if self._running_since is None:
            return self._elapsed
        return self._elapsed + self._clock() - self._running_since

    def snapshot(self) -> CostSnapshot:
        return CostSnapshot(self._loss_evaluations, self._gradient_evaluations, self.seconds)

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Exclude the enclosed work (evaluations and time) from the cost. May be nested."""
        if self._pause_depth == 0:
            self._elapsed = self.seconds
            self._running_since = None
        self._pause_depth += 1
        try:
            yield
        finally:
            self._pause_depth -= 1
            if self._pause_depth == 0:
                self._running_since = self._clock()

    @contextmanager
    def side_cost(self) -> Iterator[SideCost]:
        """Measure the enclosed work, then remove it from this tracker's running totals.

        The block is charged normally while it runs (so every evaluation the sampler makes is
        seen, whichever problem object it goes through), and on exit its evaluations and time
        are moved out of the tracker into the yielded :class:`SideCost`. Later snapshots are
        therefore as if the block never ran. Paused sections inside the block stay uncharged.
        """
        if self._pause_depth:
            raise RuntimeError("side_cost inside a paused section would measure nothing")
        before = self.snapshot()
        result = SideCost()
        try:
            yield result
        finally:
            result.cost = self.snapshot() - before
            self._loss_evaluations -= result.cost.loss_evaluations
            self._gradient_evaluations -= result.cost.gradient_evaluations
            self._elapsed -= result.cost.seconds


class CountingProblem:
    """A :class:`Problem` that charges every loss/gradient evaluation to a tracker.

    Deliberately not an ``EnumerableProblem``: methods under test cannot list perturbations.
    """

    def __init__(self, problem: Problem, tracker: CostTracker) -> None:
        self._problem = problem
        self.tracker = tracker

    @property
    def num_observations(self) -> int:
        return self._problem.num_observations

    @property
    def num_choices(self) -> int:
        return self._problem.num_choices

    @property
    def num_parameters(self) -> int:
        return self._problem.num_parameters

    @property
    def clean_inputs(self) -> IntArray:
        return self._problem.clean_inputs

    @property
    def observation_features(self) -> Array:
        return self._problem.observation_features

    @property
    def separable(self) -> bool:
        return self._problem.separable

    @property
    def lam(self) -> float:
        return self._problem.lam

    @property
    def epsilon(self) -> float:
        return self._problem.epsilon

    @property
    def log_reference(self) -> float:
        return self._problem.log_reference

    def loss(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        self.tracker.add_loss_evaluations(len(x))
        return self._problem.loss(theta, obs, x)

    def change_cost(self, obs: IntArray, x: IntArray) -> Array:
        return self._problem.change_cost(obs, x)

    def log_weight(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        self.tracker.add_loss_evaluations(len(x))
        return self._problem.log_weight(theta, obs, x)

    def loss_gradient(self, theta: Array, obs: IntArray, x: IntArray) -> Array:
        self.tracker.add_gradient_evaluations(len(x))
        return self._problem.loss_gradient(theta, obs, x)


class CountingCategoricalProblem(CountingProblem):
    """:class:`CountingProblem` that also forwards the categorical constraints (free to read)."""

    def __init__(self, problem: CategoricalProblem, tracker: CostTracker) -> None:
        super().__init__(problem, tracker)
        self._categorical = problem

    @property
    def arity(self) -> IntArray:
        return self._categorical.arity

    @property
    def max_changes(self) -> IntArray:
        return self._categorical.max_changes
