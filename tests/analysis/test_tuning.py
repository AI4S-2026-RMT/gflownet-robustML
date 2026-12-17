from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from gflownet_robustml.analysis.tuning import score_configurations, select

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def rows(method: str, errors: list[list[float]]) -> list[dict]:
    """``errors[checkpoint][instance]``."""
    return [
        dict(method=method, checkpoint=c, seed=s, d=12, gamma=1, tau=1, error_averaged=e)
        for c, per_instance in enumerate(errors)
        for s, e in enumerate(per_instance)
    ]


def test_score_is_the_median_log_error_averaged_over_checkpoints() -> None:
    # medians of log10: -1 and -3, so the score is -2 (the outliers do not matter)
    scores = score_configurations(rows("m__a", [[0.01, 0.1, 10], [1e-3, 1e-3, 1]]))
    assert scores == {"m__a": pytest.approx(-2.0)}


def test_incomplete_sweeps_are_rejected() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        score_configurations(rows("m__a", [[0.1, 0.1]]) + rows("m__b", [[0.1]]))


def test_reweighted_gflownet_inherits_the_network_of_the_plain_one() -> None:
    scores = {
        "gflownet__lr1e-3_h64_s1": -1.0,
        "gflownet__lr1e-2_h64_s2": -2.0,
        "gflownet_reweighted__lr1e-3_h64_s1": -9.0,
        "gflownet_reweighted__lr1e-2_h64_s1": -3.0,
        "gflownet_reweighted__lr1e-2_h64_s3": -4.0,
        "importance__flip20": -1.0,
        "importance__flip50": -0.5,
    }
    assert select(scores) == {
        "gflownet": "gflownet__lr1e-2_h64_s2",
        "gflownet_reweighted": "gflownet_reweighted__lr1e-2_h64_s3",
        "importance": "importance__flip20",
    }


def test_every_tuning_configuration_spends_the_two_stated_budgets() -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose("config", overrides=["experiment=tune"])
    n = 64
    assert len(cfg.methods) == 3 + 9 + 18 + 24 + 24
    for label, method in cfg.methods.items():
        for checkpoint, budget in zip(method.schedule.checkpoints, (2**18, 2**20), strict=True):
            u, s = checkpoint.updates, checkpoint.num_samples
            # loss evaluations per method, from the cost table of the plan
            if label.startswith("importance"):
                loss = n * s
            elif label.startswith("mcmc"):
                sampler = method.sampler
                loss = n * sampler.chains * (1 + u * sampler.steps_per_update) + n * s
            else:
                loss = n + method.sampler.batch_size * u
                loss += n * s if method.sampler.reweight else 0
            assert loss + 3 * n * s == pytest.approx(budget, rel=0.01), label
