from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from gflownet_robustml.cli import run

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def test_grid_uses_declared_seeds_and_shares_only_matching_references(tmp_path: Path) -> None:
    from gflownet_robustml.experiments.classifier import uniform_snapshot
    from gflownet_robustml.problems import BinaryClassificationProblem

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+experiment=grid"])
    cfg.experiment.seeds = [4, 5]
    cfg.experiment.dimensions = [5]
    cfg.experiment.gammas = [0]
    cfg.experiment.taus = [0.5]
    cfg.problem.n = 3
    cfg.experiment.methods = {
        "importance": {"updates": [0], "samples": [8]},
        "exact_independent": {"updates": [0], "samples": [8]},
    }
    run(cfg, tmp_path)
    records = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert len(records) == 4
    assert all(record["status"] == "completed" for record in records)
    for seed in (4, 5):
        path = tmp_path / f"seed{seed}_d5_g0_t0.5"
        a = np.load(path / "importance/reference.npz")
        b = np.load(path / "exact_independent/reference.npz")
        np.testing.assert_array_equal(a["gradients"], b["gradients"])
        np.testing.assert_array_equal(a["theta"], uniform_snapshot(5, seed))
        problem = BinaryClassificationProblem.generate(d=5, gamma=0, n=3, seed=seed)
        np.testing.assert_array_equal(a["x_hat"], problem.x_hat)
    # Resuming cannot append duplicate data or silently reuse a different experiment.
    run(cfg, tmp_path)
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 4
    cfg.experiment.methods["importance"]["samples"] = [16]
    with pytest.raises(ValueError, match="config changed"):
        run(cfg, tmp_path)
