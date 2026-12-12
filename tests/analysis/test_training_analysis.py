from pathlib import Path

import pytest

from gflownet_robustml.analysis import load_metrics
from gflownet_robustml.analysis.report import main
from gflownet_robustml.analysis.training import aggregate_training
from gflownet_robustml.experiments.records import TrainingRecord, write_records


def record(method: str, step: int, loss: int, test_objective: float) -> TrainingRecord:
    return TrainingRecord(
        method=method,
        step=step,
        loss_evaluations=loss,
        gradient_evaluations=10,
        seconds=1.0,
        error_per_observation=0.1,
        error_averaged=0.1,
        train_objective=0.0,
        test_objective=test_objective,
        clean_test_loss=0.5,
        adversarial_expected_test_loss=1.0,
        projected_gradient_norm=0.1,
    )


@pytest.fixture
def results(tmp_path: Path) -> Path:
    # seed: (erm, exact, sampler) final test objectives; the step-0 rows must be ignored
    for seed, (erm, exact, low) in enumerate([(3.0, 1.0, 1.5), (5.0, 1.0, 3.0)]):
        run = tmp_path / str(seed)
        run.mkdir()
        context = {"d": 8, "gamma": 1.0, "tau": 0.1, "seed": seed}
        rows = []
        for method, final in (("erm", erm), ("exact", exact), ("mcmc_joint_low", low)):
            rows += [record(method, 0, 0, 9.0), record(method, 50, 100, final)]
        write_records(run / "training.csv", context, rows, TrainingRecord)
    return tmp_path


def test_gap_is_the_share_of_the_erm_to_exact_difference_left_open(results: Path) -> None:
    (point,) = aggregate_training(load_metrics(results, "training.csv"))
    assert (point.method, point.sampler, point.seeds) == ("mcmc_joint_low", "mcmc_joint", 2)
    # per seed: 0.5 / 2 and 2 / 4
    assert (point.gap_low, point.gap, point.gap_high) == pytest.approx((0.25, 0.375, 0.5))
    assert point.model_evaluations == 130  # 100 + 3 x 10


def test_command_line_detects_training_results(results: Path, tmp_path: Path, capsys) -> None:
    main([str(results), str(tmp_path / "out")])
    assert "training_gap_d8.png" in capsys.readouterr().out
    assert (tmp_path / "out" / "training_gap.csv").read_text().startswith("d,gamma,tau,method")
