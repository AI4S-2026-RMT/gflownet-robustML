from __future__ import annotations

import numpy as np
import pytest

from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.reference.independent import independent_reference


@pytest.mark.parametrize("d", [5, 8])
@pytest.mark.parametrize("tau", [0.1, 0.5, 1])
def test_independent_reference_matches_full_enumeration(d: int, tau: float) -> None:
    problem = BinaryClassificationProblem.generate(d=d, gamma=0, tau=tau, n=3, seed=7)
    theta = np.linspace(-1.5, 1.5, d)
    actual = independent_reference(problem, theta)
    expected = enumerate_reference(problem, theta)
    for name in ["log_z", "gradients", "expected_loss", "expected_cost", "objective"]:
        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), atol=1e-12)


def test_independent_reference_rejects_interactions() -> None:
    problem = BinaryClassificationProblem.generate(d=5, gamma=1, n=3)
    with pytest.raises(ValueError, match="gamma=0"):
        independent_reference(problem, np.zeros(5))
