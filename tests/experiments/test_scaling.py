from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from gflownet_robustml.cli import run

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def test_scaling_uses_exact_reference_without_enumeration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gflownet_robustml.problems import BinaryClassificationProblem

    def forbidden(*args: object) -> None:
        raise AssertionError("scaling must not enumerate")

    monkeypatch.setattr(BinaryClassificationProblem, "perturbations", forbidden)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=["+experiment=scaling"])
    cfg.experiment.seeds = [0]
    cfg.experiment.dimensions = [32]
    cfg.problem.n = 3
    cfg.experiment.methods = {"importance": {"updates": [0], "samples": [8]}}
    run(cfg, tmp_path)
    assert len(list(tmp_path.glob("seed*/*/DONE"))) == 1
