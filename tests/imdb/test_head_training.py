"""Closed-loop head training on a tiny cached-head problem, against direct computations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from scipy.special import expit, logsumexp

from gflownet_robustml.imdb.benchmark import build_problem
from gflownet_robustml.imdb.data import Review
from gflownet_robustml.imdb.head_training import (
    choose_step,
    evaluate,
    split_folds,
    train_and_evaluate,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _reviews() -> list[Review]:
    words = ["nice", "film", "plot"]
    choices = [["nice", "fine", "good"], ["film", "movie"], ["plot", "story", "tale"]]
    return [Review(f"r{i}", i % 2, words, [0, 1, 2], choices, 2) for i in range(4)]


def _problem(seed: int, rows: list[int]):
    reviews = _reviews()
    rng = np.random.default_rng(seed)
    features = [rng.normal(size=(len(r.states()), 3)) for r in reviews]
    pick = [reviews[i] for i in rows]
    return build_problem(pick, [features[i] for i in rows], 0.4, 1.5), features


def test_split_folds_alternates_ranks_within_label_and_stratum() -> None:
    labels = [0, 0, 0, 0, 1, 1, 1]
    strata = ["v", "v", "v", "r", "v", "v", "r"]
    vulnerability = [0.1, 0.9, 0.5, 0.2, 0.3, 0.8, 0.0]
    # label 0 / v ranks: 1 (0.9), 2 (0.5), 0 (0.1) -> folds 0, 1, 0
    assert split_folds(labels, strata, vulnerability) == [0, 0, 1, 0, 1, 0, 0]


def test_evaluate_matches_direct_formulas() -> None:
    problem, features = _problem(3, [0, 1, 2, 3])
    theta = np.array([0.4, -0.7, 0.2])
    result = evaluate(problem, theta)
    for i, review in enumerate(_reviews()):
        states = review.states()
        margin = features[i] @ theta
        sign = 1 if review.label == 1 else -1
        loss = np.logaddexp(0.0, -sign * margin)  # logistic loss of every legal variant
        lam_eps = 0.4 * 1.5
        changes = np.count_nonzero(states, axis=1)
        objective = lam_eps * logsumexp((loss - 0.4 * changes) / lam_eps)
        assert result["objective"][i] == pytest.approx(objective)
        assert result["clean_loss"][i] == pytest.approx(loss[0])
        assert result["worst_loss"][i] == pytest.approx(loss.max())
        assert result["robust_correct"][i] == float((sign * margin > 0).all())
        assert result["clean_correct"][i] == float(sign * margin[0] > 0)
        assert expit(sign * margin[0]) == pytest.approx(np.exp(-loss[0]))


def test_choose_step_halves_an_oscillating_path() -> None:
    problem, _ = _problem(1, [0, 1, 2, 3])
    theta = np.zeros(3)
    small, _ = choose_step(problem, theta, 0.01, 6, 0.9)
    assert small == 0.01
    large, heads = choose_step(problem, theta, 40.0, 6, 0.9)
    assert large < 40.0 and len(heads) == 7


def test_train_and_evaluate_runs_every_arm(tmp_path: Path) -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=imdb_training",
                "~experiment.methods.metropolis",
                "~experiment.methods.gflownet",
            ],
        )
    c = cfg.experiment
    c.updates, c.seeds = 3, [0]
    c.methods.importance_prior.samples = 16
    c.methods.importance.samples = 16
    c.methods.gflownet_reweighted.samples = 8
    c.methods.gflownet_reweighted.updates = 2
    c.methods.gflownet_reweighted.first_updates = 2
    initial = np.array([0.3, -0.2, 0.1])
    problems = {0: (_problem(5, [0, 1])[0], _problem(5, [2, 3])[0])}
    problems[1] = (problems[0][1], problems[0][0])
    held_out = {0: [2, 3], 1: [0, 1]}
    info = [{"file": f"r{i}", "label": i % 2, "stratum": "v"} for i in range(4)]
    train_and_evaluate(cfg, problems, held_out, initial, tmp_path, info)

    with (tmp_path / "runs.csv").open() as handle:
        runs = list(csv.DictReader(handle))
    arms = {r["arm"] for r in runs}
    assert arms == {
        "initial",
        "erm",
        "exact",
        "importance_prior",
        "importance",
        "gflownet_reweighted",
    }
    heads = np.load(tmp_path / "heads.npz")
    np.testing.assert_allclose(heads["fold0/initial/seed-1"], initial)
    # exact arm: plain exact robust gradient descent on the training fold
    step = json.loads((tmp_path / "steps.json").read_text())["0"]
    train = problems[0][0]
    theta = initial.copy()
    for _ in range(3):
        grads = []
        for i in range(train.num_observations):
            states = train.perturbations(i)
            log_w = train.log_weight(theta, np.full(len(states), i), states)
            p = np.exp(log_w - np.logaddexp.reduce(log_w))
            g = train.loss_gradient(theta, np.full(len(states), i), states)
            grads.append(p @ g)
        theta = theta - step * np.mean(grads, axis=0)
    np.testing.assert_allclose(heads["fold0/exact/seed-1"], theta, rtol=1e-10)
    # importance sampling costs one loss per draw: updates * reviews * samples
    prior = next(r for r in runs if r["arm"] == "importance_prior" and r["fold"] == "0")
    assert float(prior["loss_evaluations"]) == 3 * 2 * 16
    with (tmp_path / "per_review.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * (3 + 3) * 2  # folds * (controls + methods) * held-out reviews
    assert {r["file"] for r in rows if r["fold"] == "0"} == {"r2", "r3"}


def test_run_external_scores_every_head_on_every_review(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import asdict

    from omegaconf import OmegaConf

    from gflownet_robustml.imdb import head_training

    problem, features = _problem(7, [0, 1, 2, 3])
    monkeypatch.setattr(head_training, "cached_features", lambda *a, **k: (features, None, True))
    (tmp_path / "reviews.json").write_text(json.dumps([asdict(r) for r in _reviews()]))
    (tmp_path / "strata.json").write_text(json.dumps(["v", "v", "r", "r"]))
    mlp = np.arange(3 + 2 * 3 + 2) / 10  # a two-layer head (hidden 2) is recognised by size
    heads = {
        "fold0/exact/seed-1": np.array([0.1, 0.2, 0.3]),
        "fold1/m/seed2": np.ones(3),
        "fold1/mlp/seed0": mlp,
    }
    np.savez(tmp_path / "heads.npz", **heads)
    cfg = OmegaConf.create(
        {
            "experiment": {
                "cohort": str(tmp_path),
                "heads": str(tmp_path),
                "assets": "x",
                "lam": 0.4,
                "epsilon": 1.5,
            }
        }
    )
    head_training.run_external(cfg, tmp_path)
    with (tmp_path / "per_review.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3 * 4
    assert {(r["arm"], r["seed"]) for r in rows} == {
        ("exact", "-1/0"),
        ("m", "2/1"),
        ("mlp", "0/1"),
    }
    expected = evaluate(problem, np.ones(3))["objective"]
    got = [float(r["objective"]) for r in rows if r["arm"] == "m"]
    np.testing.assert_allclose(got, expected)
    from gflownet_robustml.problems import CachedMLPHeadProblem

    reviews = _reviews()
    two_layer = CachedMLPHeadProblem(
        features,
        labels=[r.label for r in reviews],
        arity=[[len(ch) for ch in r.choices] for r in reviews],
        max_changes=[r.cap for r in reviews],
        lam=0.4,
        epsilon=1.5,
        hidden=2,
    )
    got = [float(r["objective"]) for r in rows if r["arm"] == "mlp"]
    np.testing.assert_allclose(got, evaluate(two_layer, mlp)["objective"])


def test_scale_budget_divides_draws_and_updates() -> None:
    from omegaconf import OmegaConf

    from gflownet_robustml.imdb.head_training import scale_budget

    mh = OmegaConf.create({"samples": 384, "updates": 32, "overrides": {"chains": 8}})
    scaled = scale_budget(mh, 10)
    assert (scaled.samples, scaled.updates) == (40, 3)  # 38.4 -> 5 chains' worth
    assert scale_budget(mh, 100).samples == 8  # never fewer than one draw per chain
    gfn = OmegaConf.create({"samples": 512, "updates": 150, "first_updates": 1500})
    scaled = scale_budget(gfn, 100)
    assert (scaled.samples, scaled.updates, scaled.first_updates) == (5, 2, 15)
    assert scale_budget(gfn, 1) is gfn


def test_two_layer_head_trains_from_the_linear_start(tmp_path: Path) -> None:
    from gflownet_robustml.imdb.head_training import initial_head, make_problem
    from gflownet_robustml.problems import CachedMLPHeadProblem

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=imdb_training_mlp",
                "~experiment.methods.metropolis",
                "~experiment.methods.gflownet",
                "~experiment.methods.gflownet_reweighted",
                "~experiment.methods.importance_prior",
                "experiment.head.hidden=2",
                "experiment.budget_divisor=40",
            ],
        )
    c = cfg.experiment
    c.updates, c.seeds = 3, [0]
    _, features = _problem(5, [0, 1, 2, 3])
    reviews = _reviews()
    train = make_problem([reviews[i] for i in (0, 1)], [features[i] for i in (0, 1)], c)
    test = make_problem([reviews[i] for i in (2, 3)], [features[i] for i in (2, 3)], c)
    assert isinstance(train, CachedMLPHeadProblem) and train.num_parameters == 3 * 3 + 2
    linear = np.array([0.3, -0.2, 0.1])
    initial = initial_head(train, linear, c)
    linear_problem, _ = _problem(5, [0, 1])
    clean = np.zeros((2, 3), dtype=np.int64)
    np.testing.assert_allclose(
        train.loss(initial, np.arange(2), clean), linear_problem.loss(linear, np.arange(2), clean)
    )
    problems = {0: (train, test), 1: (test, train)}
    info = [{"file": f"r{i}", "label": i % 2, "stratum": "v"} for i in range(4)]
    train_and_evaluate(cfg, problems, {0: [2, 3], 1: [0, 1]}, initial, tmp_path, info)
    with (tmp_path / "runs.csv").open() as handle:
        runs = {(r["arm"], r["fold"]): r for r in csv.DictReader(handle)}
    # 640 draws / 40 = 16 per review per update: 3 updates * 2 reviews * 16
    assert float(runs[("importance", "0")]["loss_evaluations"]) == 3 * 2 * 16
    heads = np.load(tmp_path / "heads.npz")
    assert heads["fold0/exact/seed-1"].shape == (11,)
    assert not np.allclose(heads["fold0/exact/seed-1"][-2:], 0)  # the hidden layer was used
