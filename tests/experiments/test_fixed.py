from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from gflownet_robustml.cli import run

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _run(path: Path, sampler: str, updates: str) -> list[dict[str, str]]:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=fixed_smoke",
                f"sampler={sampler}",
                "problem.d=5",
                "problem.n=3",
                "problem.gamma=0",
                "experiment.samples=[8]",
                f"experiment.updates={updates}",
            ],
        )
    run(cfg, path)
    with (path / "metrics.csv").open() as handle:
        return list(csv.DictReader(handle))


def test_importance_checkpoint_costs_and_reference(tmp_path: Path) -> None:
    rows = _run(tmp_path, "importance", "[0,2]")
    for row in rows:
        assert int(row["loss_evaluations"]) == 24
        assert int(row["gradient_evaluations"]) == 24
    reference = np.load(tmp_path / "reference.npz")
    assert reference["gradients"].shape == (3, 5)
    # Stateless updates and checkpoint diagnostics cannot consume subsequent draws.
    np.testing.assert_array_equal(
        np.load(tmp_path / "estimate_u0_s8.npz")["gradients"],
        np.load(tmp_path / "estimate_u2_s8.npz")["gradients"],
    )


@pytest.mark.parametrize("sampler", ["mcmc_individual", "gflownet", "gflownet_reweighted"])
def test_diagnostics_do_not_change_future_training(tmp_path: Path, sampler: str) -> None:
    dense = tmp_path / "dense"
    sparse = tmp_path / "sparse"
    rows = _run(dense, sampler, "[0,1,2]")
    other = _run(sparse, sampler, "[2]")
    np.testing.assert_array_equal(
        np.load(dense / "estimate_u2_s8.npz")["gradients"],
        np.load(sparse / "estimate_u2_s8.npz")["gradients"],
    )
    for field in ["loss_evaluations", "gradient_evaluations", "averaged_error"]:
        assert rows[-1][field] == other[-1][field]
    # Independent accounting. MCMC: N=3, 8 chains, 16 transitions per update plus 1 sampled
    # step. GFlowNet: N clean offsets plus two batches of 128; reweighting adds N * S = 3 * 8.
    expected = {
        "mcmc_individual": 3 * 8 * (1 + 2 * 16 + 1),
        "gflownet": 3 + 2 * 128,
        "gflownet_reweighted": 3 + 2 * 128 + 3 * 8,
    }[sampler]
    assert int(rows[-1]["loss_evaluations"]) == expected
