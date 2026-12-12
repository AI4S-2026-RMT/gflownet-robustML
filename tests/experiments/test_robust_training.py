from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from gflownet_robustml.experiments.robust_training import run_experiment
from gflownet_robustml.predictors import uniform_snapshot
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.seeding import THETA_STREAM, make_rng

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
N, D = 4, 6
SMALL = (f"problem.n={N}", f"problem.d={D}", "problem.n_test=7")


def compose_config(experiment: str, *overrides: str) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose("config", overrides=[f"experiment={experiment}", *SMALL, *overrides])


def read_rows(path: Path) -> list[dict[str, str]]:
    with (path / "training.csv").open() as handle:
        return list(csv.DictReader(handle))


def test_exact_control_descends_the_robust_objective(tmp_path: Path) -> None:
    steps = 20
    cfg = compose_config(
        "robust_smoke", f"training.steps={steps}", f"training.checkpoints={list(range(steps + 1))}"
    )
    cfg.methods = {}
    run_experiment(cfg, tmp_path)
    rows = [r for r in read_rows(tmp_path) if r["method"] == "exact"]
    objective = [float(r["train_objective"]) for r in rows]
    assert np.all(np.diff(objective) < 0)
    assert float(rows[-1]["projected_gradient_norm"]) < 0.2 * float(
        rows[0]["projected_gradient_norm"]
    )
    assert {r["error_averaged"] for r in rows} == {"0.0"}

    # the first step is a gradient step on F_eps, checked against central finite differences
    problem = BinaryClassificationProblem.generate(d=D, n=N, gamma=1.0, tau=0.5, seed=0, n_test=7)
    theta0 = uniform_snapshot(D, make_rng(0, THETA_STREAM))
    h = 1e-6
    gradient = [
        (
            enumerate_reference(problem, theta0 + h * e).objective
            - enumerate_reference(problem, theta0 - h * e).objective
        )
        / (2 * h)
        for e in np.eye(D)
    ]
    theta1 = np.load(tmp_path / "training.npz")["exact"][1]
    np.testing.assert_allclose(theta1, np.clip(theta0 - np.array(gradient), -2, 2), atol=1e-7)


def test_costs_are_what_it_took_to_reach_each_predictor(tmp_path: Path) -> None:
    batch, initial, updates, samples = 16, 5, 2, 8
    cfg = compose_config("robust_smoke", "training.checkpoints=[0,1,3]")
    cfg.methods.gflownet.sampler.batch_size = batch
    cfg.methods.gflownet.arm = {
        "initial_updates": initial,
        "updates": updates,
        "num_samples": samples,
    }
    run_experiment(cfg, tmp_path)
    costs: dict[str, list[tuple[int, int]]] = {}
    for r in read_rows(tmp_path):
        costs.setdefault(r["method"], []).append(
            (int(r["loss_evaluations"]), int(r["gradient_evaluations"]))
        )
    assert costs["exact"] == [(0, 0)] * 3
    assert costs["erm"] == [(0, t * N) for t in (0, 1, 3)]
    assert costs["importance"] == [(t * N * 16, t * N * 16) for t in (0, 1, 3)]
    # one persistent sampler: N clean offsets per predictor, `initial` updates once
    assert costs["gflownet"] == [(0, 0)] + [
        (t * N + batch * (initial + (t - 1) * updates), t * N * samples) for t in (1, 3)
    ]


def test_runs_are_reproducible_apart_from_wall_clock(tmp_path: Path) -> None:
    outputs = []
    for run in ("a", "b"):
        run_experiment(compose_config("robust_smoke", "seed=3"), tmp_path / run)
        rows = read_rows(tmp_path / run)
        outputs.append([{k: v for k, v in r.items() if k != "seconds"} for r in rows])
    assert outputs[0] == outputs[1]


def test_study_profile_runs_every_method(tmp_path: Path) -> None:
    cfg = compose_config("robust_study", "training.steps=1", "training.checkpoints=[1]")
    for method in cfg.methods.values():  # tiny budgets: this only checks the profile is valid
        method.arm.initial_updates = min(method.arm.initial_updates, 2)
        method.arm.updates = min(method.arm.updates, 1)
    run_experiment(cfg, tmp_path)
    assert {r["method"] for r in read_rows(tmp_path)} == {"erm", "exact", *cfg.methods}


@pytest.mark.parametrize("override", ["training.checkpoints=[0]", "training.step_size=0"])
def test_invalid_training_settings_are_rejected(tmp_path: Path, override: str) -> None:
    with pytest.raises(ValueError, match="checkpoints"):
        run_experiment(compose_config("robust_smoke", override), tmp_path)
