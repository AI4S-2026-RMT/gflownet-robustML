"""Check the training loop on a tiny panel with no file downloads."""

import numpy as np

from gflownet_robustml.tfbind.experiment import METHODS, RATE, train
from gflownet_robustml.tfbind.panel import Exact, Panel
from gflownet_robustml.tfbind.sampling import TIERS, Prior, estimate


def test_one_step_and_matched_budgets(monkeypatch):
    monkeypatch.setitem(TIERS, "tiny", (1, 4))
    ids = np.arange(16)
    x = np.random.default_rng(7).normal(size=(len(ids), 3))
    p = Panel(ids, np.where(ids % 3, 1, -1), x, ids[:4], 2, 2.0, 0.125, length=10)
    ref = Exact(p)
    theta = np.ones(3)
    rows = {}
    for method in ("exact", "erm", *METHODS):
        head, row = train(p, theta, 0, method, "tiny", ref, steps=1)
        assert np.isfinite(head).all()
        if method == "exact":
            np.testing.assert_allclose(head, theta - RATE * ref.gradient(theta).mean(0))
        elif method == "erm":
            np.testing.assert_allclose(head, theta - RATE * p.gradients(theta, p.start).mean(0))
        else:
            observed = np.linalg.norm((theta - head) / RATE - ref.gradient(theta).mean(0))
            np.testing.assert_allclose(row["update_error"], observed, atol=1e-12)
        rows[method] = row["loss_queries"]
    assert rows["weighted"] == rows["is"] == rows["mh"] == 84
    assert rows["flow"] == rows["is_native"] == rows["mh_native"] == 68


def test_tracking_uses_same_path_and_exactly_matched_queries():
    from gflownet_robustml.tfbind.tracking import exact_path, track

    ids = np.arange(16)
    x = np.random.default_rng(33).normal(size=(16, 3))
    p = Panel(ids, np.where(ids % 3, 1, -1), x, ids[:4], 2, 2.0, 0.125, length=8)
    path = exact_path(p, np.ones(3), steps=3)
    rows = track(p, path, seed=3, updates=4, draws=16)
    assert len(rows) == 6 * len(path)
    for t in (1, 2):
        np.testing.assert_allclose(path[t][0], path[t - 1][0] - RATE * path[t - 1][1].mean(0))
    for row in rows:
        assert row["loss_queries"] == (row["step"] + 1) * (4 * 64 + 4 * 17)
    initial = {r["mode"]: r["stacked"] for r in rows if r["step"] == 0}
    assert initial["shared fresh"] == initial["shared reuse"]
    assert set(initial) == {
        "equal weight",
        "shared fresh",
        "shared reuse",
        "separate reuse",
        "Metropolis",
        "IS",
    }

    # Reproduce the one Metropolis baseline by continuing the same two chains.
    rng = np.random.default_rng([3, 31])
    prior = Prior(p)
    state = np.repeat(p.start[:, None], 2, axis=1)
    metropolis = [row for row in rows if row["mode"] == "Metropolis"]
    for (theta, truth), row in zip(path, metropolis, strict=True):
        # Per example, the two rescoring queries leave 79 proposals.
        grad, state = estimate(prior, theta, rng, np.full(4, 79), state)
        np.testing.assert_allclose(row["update_error"], np.linalg.norm((grad - truth).mean(0)))


def test_tracking_grid_is_paired_and_counts_cached_scores(monkeypatch):
    from gflownet_robustml.tfbind import tracking

    ids = np.arange(32)
    x = np.random.default_rng(12).normal(size=(len(ids), 3))
    p = Panel(ids, np.where(ids % 2, 1, -1), x, ids[:8], 2, 2.0, 0.125, length=8)
    monkeypatch.setattr(tracking, "BUDGETS", {"low": 8})
    rows = tracking.run_tracking(p, np.ones(3), seeds=[0])
    assert len(rows) == 3 * 6 * 6
    initial = {}
    for row in rows:
        mode, step = row["mode"], row["step"]
        frozen = row["speed"] == "stationary"
        cached = frozen and mode in ("shared reuse", "separate reuse", "equal weight")
        assert row["loss_queries"] == 584 * (step + 1) - (8 * step if cached else 0)
        per_head = {"IS": 584, "Metropolis": 568}.get(mode, 64)
        assert row["gradient_rows"] == per_head * (step + 1)
        if step == 0:
            assert initial.setdefault(mode, row["stacked"]) == row["stacked"]
        if frozen or step == 0:
            assert row["target_tv"] == 0
        else:
            assert 0 < row["target_tv"] <= 1


def test_cross_radius_reference_and_neighbor_counts():
    from gflownet_robustml.tfbind.evaluation import HeldOut
    from gflownet_robustml.tfbind.experiment import compare

    rng = np.random.default_rng(4)
    ids, test = np.split(rng.permutation(256)[:150], [82])
    y, labels = rng.choice([-1, 1], len(ids)), rng.choice([-1, 1], len(test))
    ev = HeldOut(ids, y, test, labels, 2.0, 0.125, 3, length=4)
    x, features = rng.normal(size=(len(ids), 3)), rng.normal(size=(len(test), 3))
    initial = np.ones(3)
    for radius in (1, 2, 3):
        p = Panel(ids, y, x, ids[:8], radius, 2.0, 0.125, length=4)
        exact, erm = compare(p, initial, 0, radius, (), features, ev)
        assert exact["robust_loss"] == exact[f"exact_test_r{radius}"]
        assert exact["mean_neighbors"] == (p.counts - 1).mean()
        assert exact["isolated"] == np.mean(p.counts == 1)
        for k in (1, 2, 3):
            key = f"exact_test_r{k}"
            assert exact[key] == erm[key]
            assert np.isfinite(exact[key])
