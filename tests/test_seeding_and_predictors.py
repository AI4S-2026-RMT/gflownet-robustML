import numpy as np
import pytest

from gflownet_robustml.predictors import uniform_snapshot
from gflownet_robustml.seeding import SAMPLER_STREAM, THETA_STREAM, make_rng, name_key


def draw(rng: np.random.Generator) -> np.ndarray:
    return rng.random(5)


def test_streams_are_deterministic_and_independent() -> None:
    np.testing.assert_array_equal(draw(make_rng(3, 1, 2)), draw(make_rng(3, 1, 2)))
    base = draw(make_rng(3, THETA_STREAM))
    for other in (make_rng(4, THETA_STREAM), make_rng(3, SAMPLER_STREAM), make_rng(3, 1, 0)):
        assert not np.array_equal(base, draw(other))


def test_a_trailing_zero_key_is_a_different_stream() -> None:
    # numpy would treat SeedSequence([3, 1]) and SeedSequence([3, 1, 0]) as the same stream
    assert not np.array_equal(draw(make_rng(3, 1)), draw(make_rng(3, 1, 0)))
    with pytest.raises(ValueError):
        make_rng(3, -1)


def test_name_key_is_a_stable_function_of_the_name() -> None:
    assert name_key("importance") == name_key("importance")
    assert name_key("importance") != name_key("mcmc_joint")
    assert name_key("importance") == 1251589529  # crc32; guards against accidental changes


def test_uniform_snapshot_stays_in_the_requested_box() -> None:
    theta = uniform_snapshot(10_000, np.random.default_rng(0), low=-1.5, high=1.5)
    assert theta.shape == (10_000,)
    assert theta.min() >= -1.5 and theta.max() <= 1.5
    assert abs(theta.mean()) < 0.05


@pytest.mark.parametrize("low, high", [(-3.0, 1.0), (-1.0, 2.5), (1.0, 1.0), (1.0, -1.0)])
def test_uniform_snapshot_rejects_boxes_outside_the_allowed_range(low: float, high: float) -> None:
    with pytest.raises(ValueError):
        uniform_snapshot(3, np.random.default_rng(0), low=low, high=high)
