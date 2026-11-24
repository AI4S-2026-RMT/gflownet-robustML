import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from gflownet_robustml.cli import run
from gflownet_robustml.metadata import METADATA_FILENAME, write_metadata

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def cfg() -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=["seed=7", "name=test"])


def test_config_composes_with_overrides(cfg: DictConfig) -> None:
    assert cfg.seed == 7
    assert cfg.name == "test"


def test_metadata_contents(cfg: DictConfig, tmp_path: Path) -> None:
    path = write_metadata(cfg, tmp_path / "nested" / "run")
    data = json.loads(path.read_text())
    assert data["seed"] == 7
    assert data["config"]["name"] == "test"
    assert {"commit", "dirty"} <= data["git"].keys()
    assert data["environment"]["python"]


def test_run_writes_metadata_and_results(cfg: DictConfig, tmp_path: Path) -> None:
    run(cfg, tmp_path)  # the default profile is the (fast) smoke experiment
    assert (tmp_path / METADATA_FILENAME).is_file()
    assert (tmp_path / "metrics.csv").is_file()


def test_run_dispatches_to_the_runner_named_by_the_experiment_profile(tmp_path: Path) -> None:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        sequence_cfg = compose(config_name="config", overrides=["experiment=sequence_smoke"])
    run(sequence_cfg, tmp_path)
    assert (tmp_path / "sequence.csv").is_file()
    assert not (tmp_path / "metrics.csv").exists()
