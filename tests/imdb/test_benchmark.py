"""IMDb head benchmark: review/feature alignment and the runner, without BERT or downloads."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from scipy.special import expit, logsumexp

from gflownet_robustml.imdb.benchmark import build_problem, describe_path, run_benchmark
from gflownet_robustml.imdb.data import Review
from gflownet_robustml.problems import legal_states
from gflownet_robustml.reference import enumerate_reference

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _fixture():
    reviews = [
        Review("a", 0, ["nice", "film"], [0, 1], [["nice", "fine", "good"], ["film", "movie"]], 1),
        Review("b", 1, ["bad", "film"], [0, 1], [["bad", "poor"], ["film", "movie", "picture"]], 2),
    ]
    rng = np.random.default_rng(2)
    features = [rng.normal(size=(len(r.states()), 3)) for r in reviews]
    return reviews, features, build_problem(reviews, features, 0.4, 1.2)


def test_review_states_follow_the_problem_row_order() -> None:
    # The encoder writes one feature row per Review.states() entry; the problem must agree.
    reviews, _, problem = _fixture()
    for i, r in enumerate(reviews):
        arity = [len(c) for c in r.choices]
        np.testing.assert_array_equal(r.states(), legal_states(arity, r.cap))
        np.testing.assert_array_equal(r.states(), problem.perturbations(i))
        assert len({r.render(x) for x in r.states()}) == len(r.states())


def test_exact_gradient_matches_finite_differences_of_the_paper_objective() -> None:
    reviews, features, problem = _fixture()
    theta = np.array([0.2, 0.5, -0.3])

    def objective(w: np.ndarray) -> float:
        # lam * eps * mean_i log sum_z exp((-log p(y_i | z) - lam * edits) / (lam * eps))
        total = 0.0
        for r, phi in zip(reviews, features, strict=True):
            p_gold = expit((2 * r.label - 1) * (phi @ w))
            edits = (r.states() != 0).sum(1)
            total += float(logsumexp((-np.log(p_gold) - 0.4 * edits) / (0.4 * 1.2)))
        return 0.4 * 1.2 * total / len(reviews)

    gradient = enumerate_reference(problem, theta).average_gradient
    for j, h in enumerate(np.eye(3) * 1e-6):
        fd = (objective(theta + h) - objective(theta - h)) / 2e-6
        assert abs(gradient[j] - fd) < 1e-8


def _profile(name: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=[f"experiment={name}"])


def _rows(folder: Path) -> list[dict[str, str]]:
    with (folder / "metrics.csv").open() as handle:
        return list(csv.DictReader(handle))


def test_cohort_profile_pairs_fresh_and_reuse_and_counts_costs(tmp_path: Path) -> None:
    _, _, problem = _fixture()
    cfg = _profile("imdb_cohort1")
    cfg.experiment.heads, cfg.experiment.seeds = 2, [0]
    for name, samples, first_updates, updates in (
        ("importance", 16, 0, 0),
        ("importance_prior", 16, 0, 0),
        ("metropolis", 16, 2, 2),
        ("gflownet", 16, 3, 1),
        ("gflownet_reweighted", 16, 3, 1),
        ("per_review_reweighted", 16, 3, 1),
    ):
        method = cfg.experiment.methods[name]
        OmegaConf.update(method, "samples", samples, force_add=True)
        OmegaConf.update(method, "first_updates", first_updates, force_add=True)
        method.updates = updates
    run_benchmark(cfg, problem, np.array([0.2, 0.5, -0.3]), tmp_path)
    rows = _rows(tmp_path)
    # four methods with one mode, two with both; two heads each
    assert len(rows) == 2 * (4 + 2 * 2)
    by = {(r["method"], r["mode"], r["head"]): r for r in rows}
    for method in ("metropolis", "gflownet_reweighted"):
        reuse, fresh = by[(method, "reuse", "0")], by[(method, "fresh", "0")]
        for field in ("averaged_relative_error", "loss_evaluations", "empirical_tv"):
            assert reuse[field] == fresh[field]
    # Independent accounting (N=2, S=16): IS evaluates every draw; a GFlowNet head costs the
    # N clean offsets plus its batches of 64 in either mode; reweighting adds N * S per head.
    for method in ("importance", "importance_prior"):
        assert by[(method, "reuse", "1")]["loss_evaluations"] == str(2 * 2 * 16)
    gfn = 2 * 2 + (3 + 1) * 64
    assert by[("gflownet", "reuse", "1")]["loss_evaluations"] == str(gfn)
    for mode in ("reuse", "fresh"):
        cost = by[("gflownet_reweighted", mode, "1")]["loss_evaluations"]
        assert cost == str(gfn + 2 * 2 * 16)
    assert all(r["gradient_evaluations"] == str(2 * 16 * (int(r["head"]) + 1)) for r in rows)
    assert all(float(r["policy_tv"]) <= 1 for r in rows if "gflownet" in r["method"])


def test_path_description_by_hand() -> None:
    heads = [np.array([1.0, 0.0]), np.array([1.0, 0.5]), np.array([1.0, 0.5])]
    gradients = [np.array([[3.0, 0], [0, 2], [1, 0]]), np.array([[-1.0, 0.0], [-3, -2], [0, 0]])]
    gradients.append(gradients[1])
    first = [np.array([0.5, 0.5]), np.array([1.0, 0.0]), np.array([0.2, 0.8])]
    second = [np.array([0.5, 0.5]), np.array([0.6, 0.4]), np.array([0.9, 0.1])]
    path = describe_path(heads, gradients, [first, second, second])
    assert path["relative_movement_median"] == pytest.approx(0.25)  # of 0.5 and 0
    assert path["relative_movement_max"] == pytest.approx(0.5)
    assert path["gradient_cosine_median"] == pytest.approx(0.0)  # of -1 and 1
    assert path["target_tv_median"] == pytest.approx(0.2)  # of median(0, 0.4, 0.7) and 0
    assert path["top_two_gradient_share"] == pytest.approx(13 / 14)


def test_method_samples_first_updates_per_review_sampler(tmp_path: Path) -> None:
    _, _, problem = _fixture()
    cfg = _profile("imdb_cohort1")
    cfg.experiment.heads, cfg.experiment.samples, cfg.experiment.seeds = 3, 16, [0]
    cfg.experiment.methods = {
        "importance": {
            "sampler": "categorical_importance",
            "updates": 0,
            "samples": 40,
            "modes": ["reuse"],
        },
        "per_review": {
            "sampler": "per_review_gflownet_reweighted",
            "updates": 2,
            "first_updates": 5,
            "modes": ["reuse", "fresh"],
            "overrides": {"inner": {"hidden": [8], "batch_size": 4}},
        },
    }
    run_benchmark(cfg, problem, np.array([0.2, 0.5, -0.3]), tmp_path)
    rows = _rows(tmp_path)
    by = {(r["method"], r["mode"], r["head"]): r for r in rows}
    assert by[("importance", "reuse", "2")]["loss_evaluations"] == str(3 * 2 * 40)
    assert by[("importance", "reuse", "0")]["samples"] == "40"
    # Per review and head: 1 offset + updates * batch 4 + reweighting S = 16; 5 updates at head 0.
    head0 = 2 * (1 + 5 * 4 + 16)
    assert by[("per_review", "reuse", "0")]["loss_evaluations"] == str(head0)
    assert by[("per_review", "reuse", "1")]["loss_evaluations"] == str(head0 + 2 * (1 + 2 * 4 + 16))
    assert (
        by[("per_review", "fresh", "1")]["loss_evaluations"]
        == by[("per_review", "reuse", "1")]["loss_evaluations"]
    )
    assert float(by[("per_review", "reuse", "2")]["policy_tv"]) <= 1
