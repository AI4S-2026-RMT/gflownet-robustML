"""IMDB head benchmark: review/feature alignment and the runner, without BERT or downloads."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from scipy.special import expit, logsumexp

from gflownet_robustml.imdb.benchmark import build_problem, run_benchmark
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


def test_runner_pairs_fresh_and_reuse_and_counts_costs(tmp_path: Path) -> None:
    _, _, problem = _fixture()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+experiment=imdb_restricted"])
    cfg.experiment.heads, cfg.experiment.samples, cfg.experiment.seeds = 2, 16, [0]
    cfg.experiment.gfn_updates, cfg.experiment.mcmc_updates = 3, 2
    run_benchmark(cfg, problem, np.array([0.2, 0.5, -0.3]), tmp_path)
    with (tmp_path / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    # importance: one mode; four stateful methods: two modes; two heads each
    assert len(rows) == 2 * (1 + 4 * 2)
    by = {(r["method"], r["mode"], r["head"]): r for r in rows}
    for method in ("metropolis", "gflownet_shared", "gflownet", "gflownet_reweighted"):
        reuse, fresh = by[(method, "reuse", "0")], by[(method, "fresh", "0")]
        for field in ("averaged_relative_error", "loss_evaluations", "empirical_tv"):
            assert reuse[field] == fresh[field]
    # Independent accounting (N=2, S=16): IS evaluates every draw; a GFlowNet head costs the
    # N clean offsets plus 3 batches of 64 in either mode; reweighting adds N * S per head.
    assert by[("importance", "reuse", "1")]["loss_evaluations"] == str(2 * 2 * 16)
    gfn = 2 * (2 + 3 * 64)
    assert by[("gflownet", "reuse", "1")]["loss_evaluations"] == str(gfn)
    assert by[("gflownet", "fresh", "1")]["loss_evaluations"] == str(gfn)
    assert by[("gflownet_reweighted", "reuse", "1")]["loss_evaluations"] == str(gfn + 2 * 2 * 16)
    assert all(r["gradient_evaluations"] == str(2 * 16 * (int(r["head"]) + 1)) for r in rows)
    assert all(float(r["policy_tv"]) <= 1 for r in rows if r["method"].startswith("gflownet"))
