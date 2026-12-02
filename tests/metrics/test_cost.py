import numpy as np
import pytest

from gflownet_robustml.metrics import CostTracker, CountingProblem
from gflownet_robustml.problems import BinaryClassificationProblem


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_counting() -> tuple[CountingProblem, BinaryClassificationProblem, FakeClock]:
    clock = FakeClock()
    problem = BinaryClassificationProblem.generate(d=6, n=4, seed=0)
    return CountingProblem(problem, CostTracker(clock)), problem, clock


def batch(problem: BinaryClassificationProblem, b: int) -> tuple[np.ndarray, np.ndarray]:
    obs = np.arange(b) % problem.num_observations
    return obs, np.ones((b, problem.d), dtype=np.int8)


def test_results_are_unchanged_by_counting() -> None:
    counting, problem, _ = make_counting()
    theta = np.linspace(-1, 1, problem.d)
    obs, x = batch(problem, 7)
    np.testing.assert_array_equal(counting.loss(theta, obs, x), problem.loss(theta, obs, x))
    np.testing.assert_array_equal(
        counting.log_weight(theta, obs, x), problem.log_weight(theta, obs, x)
    )
    np.testing.assert_array_equal(
        counting.loss_gradient(theta, obs, x), problem.loss_gradient(theta, obs, x)
    )
    assert counting.num_observations == problem.num_observations
    assert counting.log_reference == problem.log_reference


def test_each_row_is_charged_and_cost_change_is_free() -> None:
    counting, problem, _ = make_counting()
    theta = np.zeros(problem.d)
    obs, x = batch(problem, 5)
    counting.loss(theta, obs, x)
    counting.log_weight(theta, obs, x)
    counting.loss_gradient(theta, obs[:3], x[:3])
    counting.change_cost(obs, x)
    snap = counting.tracker.snapshot()
    assert snap.loss_evaluations == 10  # 5 from loss + 5 from log_weight
    assert snap.gradient_evaluations == 3


def test_paused_work_is_excluded_from_counts_and_time_even_when_nested() -> None:
    counting, problem, clock = make_counting()
    theta = np.zeros(problem.d)
    obs, x = batch(problem, 4)
    clock.now = 2.0
    counting.log_weight(theta, obs, x)
    with counting.tracker.paused():
        clock.now = 10.0
        counting.log_weight(theta, obs, x)
        with counting.tracker.paused():
            clock.now = 11.0
            counting.loss_gradient(theta, obs, x)
        clock.now = 12.0
        assert counting.tracker.seconds == pytest.approx(2.0)
    clock.now = 15.0  # 3 more counted seconds after resuming at t=12
    snap = counting.tracker.snapshot()
    assert snap.loss_evaluations == 4
    assert snap.gradient_evaluations == 0
    assert snap.seconds == pytest.approx(5.0)


def test_pause_is_released_after_an_exception() -> None:
    counting, problem, _ = make_counting()
    obs, x = batch(problem, 2)
    with pytest.raises(RuntimeError), counting.tracker.paused():
        raise RuntimeError
    counting.loss(np.zeros(problem.d), obs, x)
    assert counting.tracker.snapshot().loss_evaluations == 2


def test_side_cost_is_measured_then_removed_from_the_running_totals() -> None:
    counting, problem, clock = make_counting()
    tracker = counting.tracker
    theta = np.zeros(problem.d)
    obs, x = batch(problem, 4)
    clock.now = 1.0
    counting.log_weight(theta, obs, x)  # 4 evaluations, 1 s before the block
    with tracker.side_cost() as side:
        clock.now = 3.0
        counting.log_weight(theta, obs, x)
        counting.loss_gradient(theta, obs[:2], x[:2])
        with tracker.paused():  # still excluded inside a side block
            clock.now = 10.0
            counting.loss(theta, obs, x)
        clock.now = 11.0
    assert (side.cost.loss_evaluations, side.cost.gradient_evaluations) == (4, 2)
    assert side.cost.seconds == pytest.approx(3.0)  # 1 -> 3 and 10 -> 11
    clock.now = 12.0  # 1 more counted second after the block
    after = tracker.snapshot()
    assert (after.loss_evaluations, after.gradient_evaluations) == (4, 0)
    assert after.seconds == pytest.approx(2.0)


def test_side_cost_is_removed_after_an_exception_and_refused_while_paused() -> None:
    counting, problem, _ = make_counting()
    obs, x = batch(problem, 3)
    with pytest.raises(RuntimeError), counting.tracker.side_cost():
        counting.loss(np.zeros(problem.d), obs, x)
        raise RuntimeError
    assert counting.tracker.snapshot().loss_evaluations == 0
    with pytest.raises(RuntimeError), counting.tracker.paused(), counting.tracker.side_cost():
        pass


def test_counting_problem_cannot_enumerate() -> None:
    counting, _, _ = make_counting()
    assert not hasattr(counting, "perturbations")


def test_snapshots_add_componentwise() -> None:
    from gflownet_robustml.metrics import CostSnapshot

    total = CostSnapshot(1, 2, 0.5) + CostSnapshot(10, 20, 1.5)
    assert total == CostSnapshot(11, 22, 2.0)


def test_snapshot_subtraction_is_the_cost_between_two_snapshots() -> None:
    tracker = CostTracker()
    tracker.add_loss_evaluations(5)
    before = tracker.snapshot()
    tracker.add_loss_evaluations(3)
    tracker.add_gradient_evaluations(2)
    after = tracker.snapshot()
    delta = after - before
    assert (delta.loss_evaluations, delta.gradient_evaluations) == (3, 2)
    assert delta.seconds >= 0
    assert before + delta == after
