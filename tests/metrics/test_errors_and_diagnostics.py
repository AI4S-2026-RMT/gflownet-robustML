import numpy as np
import pytest

from gflownet_robustml.metrics import effective_sample_size, gradient_errors


def test_zero_error_for_exact_estimate() -> None:
    g = np.random.default_rng(0).normal(size=(5, 3))
    errors = gradient_errors(g, g)
    assert errors.per_observation == 0.0
    assert errors.averaged == 0.0


def test_relative_error_scales_with_perturbation() -> None:
    g = np.random.default_rng(0).normal(size=(5, 3))
    errors = gradient_errors(1.1 * g, g)
    assert errors.per_observation == pytest.approx(0.1)
    assert errors.averaged == pytest.approx(0.1)


def test_averaged_error_can_hide_per_observation_error() -> None:
    g = np.random.default_rng(0).normal(size=(4, 3))
    noise = np.random.default_rng(1).normal(size=(2, 3))
    estimate = g + np.concatenate([noise, -noise])  # cancels in the mean over observations
    errors = gradient_errors(estimate, g)
    assert errors.per_observation > 0.1
    assert errors.averaged == pytest.approx(0.0, abs=1e-12)


def test_errors_reject_bad_input() -> None:
    with pytest.raises(ValueError):
        gradient_errors(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        gradient_errors(np.ones((2, 3)), np.zeros((2, 3)))


def test_ess_extremes_and_invariance() -> None:
    assert effective_sample_size(np.zeros(50)) == pytest.approx(50.0)
    assert effective_sample_size(np.array([0.0, -800.0, -900.0])) == pytest.approx(1.0)
    log_w = np.random.default_rng(0).normal(size=20)
    assert effective_sample_size(log_w + 123.0) == pytest.approx(effective_sample_size(log_w))


def test_ess_matches_direct_formula_and_batches_over_leading_axes() -> None:
    log_w = np.random.default_rng(0).normal(size=(3, 40))
    w = np.exp(log_w)
    expected = w.sum(axis=1) ** 2 / (w**2).sum(axis=1)
    ess = effective_sample_size(log_w)
    assert ess.shape == (3,)
    np.testing.assert_allclose(ess, expected)
