from pathlib import Path

import numpy as np
import pytest

from gflownet_robustml.analysis.aggregate import Curve
from gflownet_robustml.analysis.paper_figures import BUDGET, error_at_budget, error_table


def curve(method: str, d: int, gamma: float, costs: list[float], errors: list[float]) -> Curve:
    cost, error = np.array(costs), np.array(errors)
    return Curve(
        d=d,
        gamma=gamma,
        tau=0.5,
        method=method,
        seeds=1,
        gradient_weight=3.0,
        model_evaluations=cost,
        loss_evaluations=cost,
        gradient_evaluations=cost,
        seconds=cost,
        error=error,
        error_low=error,
        error_high=error,
    )


def test_error_is_read_at_the_checkpoint_closest_to_the_budget_in_ratio() -> None:
    # 0.6 x and 1.5 x the budget: 1.5 is closer in ratio, although 0.6 is closer in difference
    c = curve("importance", 8, 0.0, [0.6 * BUDGET, 1.5 * BUDGET], [0.2, 0.1])
    assert error_at_budget(c)[0] == 0.1


def test_table_takes_the_median_over_settings_and_marks_missing_cells() -> None:
    curves = [
        curve("importance", 8, gamma, [BUDGET], [error])
        for gamma, error in ((0.0, 0.01), (1.0, 0.03), (2.0, 0.5))
    ] + [curve("gflownet", 16, 0.0, [BUDGET], [0.2])]
    table = error_table(curves)
    assert r"Importance sampling & 3\% & -- \\" in table
    assert r"GFlowNet & -- & 20\% \\" in table


@pytest.mark.parametrize("count", [0, 4])
def test_the_command_needs_four_sweeps_and_an_output(tmp_path: Path, count: int) -> None:
    from gflownet_robustml.analysis.paper_figures import main

    with pytest.raises(SystemExit, match="usage"):
        main([str(tmp_path)] * count)
