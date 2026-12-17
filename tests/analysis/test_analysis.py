from pathlib import Path

import numpy as np
import pytest

from gflownet_robustml.analysis import Curve, aggregate, build_report, load_metrics
from gflownet_robustml.analysis.report import main
from gflownet_robustml.experiments.records import CheckpointRecord, write_records


def record(method: str, k: int, evals: int, seconds: float, error: float) -> CheckpointRecord:
    return CheckpointRecord(
        method=method,
        checkpoint=k,
        updates=0,
        num_samples=16,
        loss_evaluations=evals,
        gradient_evaluations=evals,
        seconds=seconds,
        error_per_observation=2 * error,
        error_averaged=error,
    )


def write_run(root: Path, name: str, seed: int, errors: list[float], gamma: float = 1.0) -> None:
    """One job with two methods; `a` has the given errors, `b` is a flat 0.5."""
    run = root / name
    run.mkdir(parents=True)
    context = {"d": 8, "gamma": gamma, "tau": 0.5, "seed": seed}
    records = [record("a", k, 100 * 4**k, 0.1 * 4**k, e) for k, e in enumerate(errors)]
    records += [record("b", k, 50 * 4**k, 0.05 * 4**k, 0.5) for k in range(len(errors))]
    write_records(run / "metrics.csv", context, records)


@pytest.fixture
def results(tmp_path: Path) -> Path:
    write_run(tmp_path, "0", seed=0, errors=[0.8, 0.4, 0.2])
    write_run(tmp_path, "1", seed=1, errors=[0.6, 0.2, 0.1])
    write_run(tmp_path, "2", seed=2, errors=[1.0, 0.3, 0.3])
    return tmp_path


def curve_of(curves: list[Curve], method: str) -> Curve:
    return next(c for c in curves if c.method == method)


def test_load_metrics_reads_all_files_and_parses_numbers(results: Path) -> None:
    rows = load_metrics(results)
    assert len(rows) == 3 * 2 * 3
    assert rows[0]["method"] == "a" and rows[0]["d"] == 8.0


def test_load_metrics_rejects_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_metrics(tmp_path)


def test_aggregate_takes_median_and_range_over_seeds(results: Path) -> None:
    a = curve_of(aggregate(load_metrics(results)), "a")
    assert a.seeds == 3
    # per-checkpoint errors over seeds: (0.8, 0.6, 1.0), (0.4, 0.2, 0.3), (0.2, 0.1, 0.3)
    np.testing.assert_allclose(a.error, [0.8, 0.3, 0.2])
    np.testing.assert_allclose(a.error_low, [0.6, 0.2, 0.1])
    np.testing.assert_allclose(a.error_high, [1.0, 0.4, 0.3])
    np.testing.assert_allclose(a.loss_evaluations, [100, 400, 1600])
    np.testing.assert_allclose(a.gradient_evaluations, [100, 400, 1600])
    np.testing.assert_allclose(a.model_evaluations, [400, 1600, 6400])  # loss + 3 x gradient
    np.testing.assert_allclose(a.seconds, [0.1, 0.4, 1.6])


def test_aggregate_can_use_the_per_observation_error(results: Path) -> None:
    a = curve_of(aggregate(load_metrics(results), "error_per_observation"), "a")
    np.testing.assert_allclose(a.error, [1.6, 0.6, 0.4])  # twice the averaged error in `record`


def test_aggregate_drops_checkpoints_missing_for_some_seed(results: Path) -> None:
    write_run(results, "3", seed=3, errors=[0.9, 0.5])  # crashed before the last checkpoint
    a = curve_of(aggregate(load_metrics(results)), "a")
    assert a.seeds == 4
    assert len(a.error) == 2


def test_aggregate_separates_settings(results: Path) -> None:
    write_run(results, "4", seed=0, errors=[0.8, 0.4, 0.2], gamma=0.0)
    curves = aggregate(load_metrics(results))
    assert sorted({c.gamma for c in curves}) == [0.0, 1.0]
    assert len(curves) == 4


def test_aggregate_validates_error_name(results: Path) -> None:
    with pytest.raises(ValueError, match="error"):
        aggregate(load_metrics(results), "bogus")


def test_gradient_weight_sets_the_cost_of_a_gradient_evaluation(results: Path) -> None:
    a = curve_of(aggregate(load_metrics(results), gradient_weight=1.0), "a")
    np.testing.assert_allclose(a.model_evaluations, [200, 800, 3200])
    with pytest.raises(ValueError, match="gradient_weight"):
        aggregate(load_metrics(results), gradient_weight=-1.0)


def test_build_report_writes_tables_and_figures(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "report"
    written = build_report(results, out)
    assert {p.name for p in written} == {
        "curves.csv",
        "error_vs_model_evaluations_d8.png",
        "error_vs_seconds_d8.png",
    }
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)
    lines = (out / "curves.csv").read_text().splitlines()
    assert lines[0].startswith("d,gamma,tau,method,checkpoint,seeds,model_evaluations,")
    assert lines[1].startswith("8,1.0,0.5,a,0,3,400.0,100.0,100.0")


def test_command_line_entry_point(results: Path, tmp_path: Path, capsys) -> None:
    main([str(results), str(tmp_path / "out"), "--gradient-weight", "1"])
    assert "curves.csv" in capsys.readouterr().out
    lines = (tmp_path / "out" / "curves.csv").read_text().splitlines()
    assert lines[1].startswith("8,1.0,0.5,a,0,3,200.0")  # 100 + 1 x 100
