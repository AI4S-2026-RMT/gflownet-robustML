"""Check the Hydra entry point and CSV contracts without the assay files."""

import csv

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from gflownet_robustml.cli import CONFIG_PATH, run
from gflownet_robustml.tfbind import study


@pytest.mark.parametrize("part", ["fixed", "tracking", "training"])
def test_quick_profile(part, tmp_path, monkeypatch):
    with initialize_config_dir(config_dir=CONFIG_PATH, version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=["experiment=tfbind", f"tfbind.part={part}", "tfbind.quick=true", "seed=7"],
        )

    ids = np.arange(64)
    x = np.random.default_rng(13).normal(size=(64, 3))

    def split(values, seed, length):
        assert seed == 7 and length == 8
        return ids, np.where(ids % 2, 1, -1), ids, None, np.ones(3), None, None

    monkeypatch.setattr(study, "load_scores", lambda path, length: None)
    monkeypatch.setattr(study, "training_split", split)
    monkeypatch.setattr(study, "encode", lambda model, ids: x)
    monkeypatch.setattr(
        study,
        "run_split",
        lambda data, seed, quick, length, radii: [dict(seed=seed, quick=quick, radii=radii)],
    )
    run(cfg, tmp_path)
    suffix = "" if part == "training" else f"_{part}"
    with (tmp_path / f"tfbind8{suffix}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if part == "training":
        assert rows == [{"seed": "7", "quick": "True", "radii": "(1, 2, 3)"}]
    elif part == "fixed":
        assert {r["method"] for r in rows} == {"is", "mh", "weighted", "flow"}
        assert {r["tier"] for r in rows} == {"small"}
        assert {r["loss_queries"] for r in rows if r["method"] != "flow"} == {"832"}
    else:
        assert len(rows) == 6 * 6
        assert {(r["speed"], r["tier"]) for r in rows} == {("slow", "medium")}
        assert {float(r["target_tv"]) for r in rows if r["step"] == "0"} == {0.0}
        assert max(float(r["target_tv"]) for r in rows) > 0
        assert {r["loss_queries"] for r in rows if r["step"] == "5"} == {"13872"}


def test_single_radius_uses_all_splits(monkeypatch):
    def record(data, seed, quick, length, *, radii):
        return [(seed, radii)]

    monkeypatch.setattr(study, "run_split", record)
    assert study.training(None, 8, False, 1, radii=(1,)) == [(s, (1,)) for s in range(5)]
    with pytest.raises(ValueError, match="distinct"):
        study.training(None, 8, False, 1, radii=(1, 1))
