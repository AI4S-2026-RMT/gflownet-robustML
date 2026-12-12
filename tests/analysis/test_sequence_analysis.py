from pathlib import Path

import numpy as np
import pytest

from gflownet_robustml.analysis import (
    aggregate_sequence,
    build_sequence_report,
    load_metrics,
    reuse_savings,
)
from gflownet_robustml.analysis.report import main
from gflownet_robustml.experiments.records import StepRecord, write_records


def step_records(
    method: str, mode: str, errors: list[float], loss: list[int], seconds: list[float]
) -> list[StepRecord]:
    """Records of one arm; per-step costs given, cumulative columns derived by hand-free sums."""
    return [
        StepRecord(
            method=method,
            mode=mode,
            step=t,
            updates=0,
            num_samples=16,
            loss_evaluations=loss[t],
            gradient_evaluations=1,
            seconds=seconds[t],
            cumulative_loss_evaluations=sum(loss[: t + 1]),
            cumulative_seconds=sum(seconds[: t + 1]),
            error_per_observation=2 * errors[t],
            error_averaged=errors[t],
            objective=1.0,
            theta_step=0.3 if t else 0.0,
        )
        for t in range(len(errors))
    ]


def write_run(
    root: Path, name: str, seed: int, fresh_error: list[float], reuse_error: list[float]
) -> None:
    """Fresh pays 100 evals and 1 s per step; reuse pays 100 then 20 per step (0.2 s)."""
    run = root / name
    run.mkdir(parents=True)
    context = {"d": 8, "gamma": 1.0, "tau": 0.5, "seed": seed, "steps": 2, "step_length": 0.25}
    records = step_records("mcmc_fresh", "fresh", fresh_error, [100] * 3, [1.0] * 3)
    records += step_records("mcmc_reuse", "reuse", reuse_error, [100, 20, 20], [1.0, 0.2, 0.2])
    records += step_records("importance_fresh", "fresh", [0.5] * 3, [50] * 3, [0.1] * 3)
    write_records(run / "sequence.csv", context, records, StepRecord)


@pytest.fixture
def results(tmp_path: Path) -> Path:
    write_run(tmp_path, "0", 0, fresh_error=[0.4, 0.2, 0.3], reuse_error=[0.4, 0.1, 0.1])
    write_run(tmp_path, "1", 1, fresh_error=[0.2, 0.2, 0.2], reuse_error=[0.2, 0.1, 0.3])
    return tmp_path


def test_aggregate_sequence_summarises_each_arm(results: Path) -> None:
    curves = aggregate_sequence(load_metrics(results, "sequence.csv"))
    assert {c.method for c in curves} == {"mcmc_fresh", "mcmc_reuse", "importance_fresh"}
    reuse = next(c for c in curves if c.method == "mcmc_reuse")
    assert (reuse.sampler, reuse.mode, reuse.seeds) == ("mcmc", "reuse", (0.0, 1.0))
    # per step over the two seeds: (0.4, 0.2), (0.1, 0.1), (0.1, 0.3)
    np.testing.assert_allclose(reuse.error, [0.3, 0.1, 0.2])
    np.testing.assert_allclose(reuse.error_low, [0.2, 0.1, 0.1])
    np.testing.assert_allclose(reuse.error_high, [0.4, 0.1, 0.3])
    np.testing.assert_allclose(reuse.mean_error, [0.2, 0.2])  # (0.4+0.1+0.1)/3, (0.2+0.1+0.3)/3
    np.testing.assert_allclose(reuse.total_loss_evaluations, [140, 140])
    np.testing.assert_allclose(reuse.total_gradient_evaluations, [3, 3])  # 1 per step
    np.testing.assert_allclose(reuse.total_model_evaluations, [149, 149])  # 140 + 3 x 3
    np.testing.assert_allclose(reuse.total_seconds, [1.4, 1.4])


def test_reuse_savings_are_paired_per_seed(results: Path) -> None:
    savings = reuse_savings(aggregate_sequence(load_metrics(results, "sequence.csv")))
    assert [s.sampler for s in savings] == ["mcmc"]  # importance has no reuse arm to pair with
    (saving,) = savings
    assert saving.seeds == 2
    assert saving.model_evaluation_ratio == pytest.approx(149 / 309)
    assert saving.seconds_ratio == pytest.approx(1.4 / 3.0)
    # per-seed error ratios: seed 0: 0.2/0.3, seed 1: 0.2/0.2 -> median of (0.667, 1.0)
    assert saving.error_ratio == pytest.approx(np.median([0.2 / 0.3, 1.0]))


def test_aggregate_sequence_validates_error_name(results: Path) -> None:
    with pytest.raises(ValueError, match="error"):
        aggregate_sequence(load_metrics(results, "sequence.csv"), "bogus")


def test_steps_missing_for_a_seed_are_dropped(results: Path) -> None:
    run = results / "2"
    run.mkdir()
    context = {"d": 8, "gamma": 1.0, "tau": 0.5, "seed": 2, "steps": 1, "step_length": 0.25}
    short = step_records("mcmc_reuse", "reuse", [0.3, 0.3], [100, 20], [1.0, 0.2])
    write_records(run / "sequence.csv", context, short, StepRecord)
    reuse = next(
        c for c in aggregate_sequence(load_metrics(results, "sequence.csv")) if c.mode == "reuse"
    )
    assert len(reuse.error) == 2


def test_build_sequence_report_writes_tables_and_figures(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "report"
    written = build_sequence_report(results, out)
    assert {p.name for p in written} == {
        "sequence_curves.csv",
        "arm_summary.csv",
        "reuse_vs_fresh.csv",
        "error_along_path_d8_step0.25.png",
        "cost_vs_error_d8_step0.25.png",
    }
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)
    lines = (out / "reuse_vs_fresh.csv").read_text().splitlines()
    assert lines[0] == (
        "d,gamma,tau,step_length,sampler,seeds,model_evaluation_ratio,seconds_ratio,error_ratio"
    )
    assert len(lines) == 2 and lines[1].startswith("8,1.0,0.5,0.25,mcmc,2,0.4822")


def test_command_line_detects_sequence_results(results: Path, tmp_path: Path, capsys) -> None:
    main([str(results), str(tmp_path / "out")])
    assert "reuse_vs_fresh.csv" in capsys.readouterr().out


def test_budget_arms_are_split_into_sampler_and_budget(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    context = {"d": 8, "gamma": 1.0, "tau": 0.5, "seed": 0, "steps": 1, "step_length": 0.25}
    records = []
    for budget in ("b16k", "b65k"):
        for mode in ("fresh", "reuse"):
            label = f"mcmc_joint_{budget}_{mode}"
            records += step_records(label, mode, [0.3, 0.2], [100, 20], [1.0, 0.2])
    write_records(run / "sequence.csv", context, records, StepRecord)
    curves = aggregate_sequence(load_metrics(tmp_path, "sequence.csv"))
    assert {(c.base_sampler, c.budget) for c in curves} == {
        ("mcmc_joint", "b16k"),
        ("mcmc_joint", "b65k"),
    }
    assert {p.name for p in build_sequence_report(tmp_path, tmp_path / "out")} >= {
        "error_along_path_d8_step0.25_b16k.png",
        "error_along_path_d8_step0.25_b65k.png",
        "cost_vs_error_d8_step0.25.png",
    }
