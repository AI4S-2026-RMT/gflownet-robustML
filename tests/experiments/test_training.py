from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from gflownet_robustml.cli import run
from gflownet_robustml.experiments.training import exact_training_gradient
from gflownet_robustml.metrics import CostTracker, CountingProblem
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _config(name: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"experiment={name}"])
    cfg.experiment.seeds = [4]
    cfg.experiment.dimensions = [5]
    cfg.experiment.gammas = [0]
    cfg.experiment.taus = [0.5]
    cfg.problem.n = 3
    cfg.problem.n_test = 7
    return cfg


def test_enumeration_training_gradient_matches_reference_and_cost() -> None:
    problem = BinaryClassificationProblem.generate(d=5, gamma=1, n=3, seed=4)
    theta = np.linspace(-1, 1, 5)
    tracker = CostTracker()
    gradient = exact_training_gradient(problem, CountingProblem(problem, tracker), theta)
    np.testing.assert_allclose(gradient, enumerate_reference(problem, theta).average_gradient)
    assert tracker.snapshot().loss_evaluations == tracker.snapshot().gradient_evaluations == 96


def test_training_excludes_test_and_reference_costs(tmp_path: Path) -> None:
    cfg = _config("training")
    cfg.experiment.steps = 2
    cfg.experiment.checkpoints = [0, 2]
    cfg.experiment.methods = {
        "enumeration": {"sampler_name": "enumeration"},
        "erm": {"sampler_name": "clean"},
    }
    run(cfg, tmp_path)
    with (tmp_path / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["loss_evaluations"] == rows[0]["gradient_evaluations"] == "0"
    assert rows[1]["loss_evaluations"] == rows[1]["gradient_evaluations"] == "192"
    assert float(rows[1]["train_objective"]) < float(rows[0]["train_objective"])
    assert rows[3]["loss_evaluations"] == "0"
    assert rows[3]["gradient_evaluations"] == "6"
    data = np.load(next(tmp_path.glob("predictor_*.npz")))
    assert data["theta"].shape == (3, 5)
    assert np.max(np.abs(data["theta"])) <= 2


def test_hard_training_profile_runs_every_method(tmp_path: Path) -> None:
    cfg = _config("training_hard")
    cfg.experiment.gammas = [1]
    cfg.experiment.steps = 1
    cfg.experiment.checkpoints = [0, 1]
    for settings in cfg.experiment.methods.values():
        if "samples" in settings:  # tiny budgets: this only checks the profile is valid
            settings.initial_updates = min(int(settings.initial_updates), 2)
            settings.updates = min(int(settings.updates), 1)
            settings.samples = 8  # a multiple of the MCMC chain count
    run(cfg, tmp_path)
    with (tmp_path / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["method"] for r in rows} == set(cfg.experiment.methods)
    assert len(rows) == 2 * len(cfg.experiment.methods)
