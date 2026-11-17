from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from gflownet_robustml.cli import run
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _config(name: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"+experiment={name}"])
    cfg.experiment.seeds = [4]
    cfg.experiment.dimensions = [5]
    cfg.experiment.gammas = [0]
    cfg.experiment.taus = [0.5]
    cfg.problem.n = 3
    cfg.problem.n_test = 7
    return cfg


def test_sequence_first_target_matches_and_exact_path_descends(tmp_path: Path) -> None:
    cfg = _config("sequence")
    cfg.experiment.targets = 2
    cfg.experiment.step_sizes = [0.5]
    cfg.experiment.methods = {
        "mcmc_individual": {"sampler": {"steps_per_update": 1}, "budgets": [2], "samples": 16}
    }
    run(cfg, tmp_path)
    with (tmp_path / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["averaged_error"] == rows[2]["averaged_error"]
    assert rows[0]["loss_evaluations"] == rows[2]["loss_evaluations"] == "120"
    # At the next theta, both re-evaluate 24 states, adapt twice and draw twice.
    assert rows[1]["loss_evaluations"] == rows[3]["loss_evaluations"] == "240"
    data = np.load(next(tmp_path.glob("path_*.npz")))
    np.testing.assert_allclose(
        data["theta"][1], data["theta"][0] - 0.5 * data["gradients"][0].mean(axis=0)
    )
    problem = BinaryClassificationProblem.generate(d=5, gamma=0, n=3, seed=4)
    assert (
        enumerate_reference(problem, data["theta"][1]).objective
        < enumerate_reference(problem, data["theta"][0]).objective
    )
