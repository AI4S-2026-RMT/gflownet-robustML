"""The report's IMDb tables and figure, from small hand-made runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gflownet_robustml.imdb.paper_figures import (
    ARMS,
    NAMES,
    Paths,
    gap,
    main,
    paths_table,
    training_runs,
)

IS, RW = ("importance", "reuse"), ("gflownet_reweighted", "reuse")


def write_run(folder: Path, entry_point: str, rows: list[dict], name: str, **config) -> None:
    folder.mkdir(parents=True)
    config["_target_"] = f"gflownet_robustml.imdb.{entry_point}"
    (folder / "metadata.json").write_text(json.dumps({"config": {"experiment": config}}))
    with (folder / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_path(
    folder: Path, errors: dict[tuple[str, str], list[list[float]]], rate: float, words: int = 200
) -> None:
    """``errors[method, mode][head][seed]``."""
    rows = [
        {
            "method": method,
            "mode": mode,
            "seed": seed,
            "head": head,
            "averaged_relative_error": error,
            "policy_tv": 0.2,
            "loss_evaluations": 100 * (head + 1),
            "seconds": head + 1,
        }
        for (method, mode), table in errors.items()
        for head, line in enumerate(table)
        for seed, error in enumerate(line)
    ]
    screen = {"vulnerable_per_label": 1}
    write_run(
        folder,
        "benchmark.run",
        rows,
        "metrics.csv",
        screen=screen,
        max_words=words,
        head_step=rate,
    )
    (folder / "path.json").write_text(
        json.dumps({"relative_movement_median": 0.01, "gradient_cosine_median": 1.0})
    )
    (folder / "preparation.json").write_text(json.dumps({"support_sizes": [3, 5]}))
    (folder / "screening.csv").write_text("file,flips\na,True\nb,False\nc,False\n")


def write_training(folder: Path, entry_point: str, **config) -> None:
    rows = [
        {"arm": arm, "seed": seed, "file": file, "objective": objective}
        | {"robust_correct": int(file == "a"), "clean_correct": 1}
        for arm, seeds in {
            "initial": [(2.0, 2.0)],
            "exact": [(1.0, 1.0)],
            # per review: a 1.3, b 0.9 -> gap 0.1
            **{arm: [(1.2, 0.8), (1.4, 1.0)] for arm in ARMS},
        }.items()
        for seed, values in enumerate(seeds)
        for file, objective in zip("ab", values, strict=True)
    ]
    write_run(folder, entry_point, rows, "per_review.csv", **config)


def test_path_error_averages_heads_per_seed_before_the_median(tmp_path: Path) -> None:
    # seed means 2%, 4%, 9% -> median 4%; the first head's median is 1%
    errors = [[0.01, 0.01, 0.08], [0.03, 0.07, 0.10]]
    write_path(tmp_path / "x", {IS: errors}, 0.01)
    write_path(tmp_path / "y", {RW: [[0.05], [0.01]]}, 0.01)  # a method run separately
    paths = Paths(tmp_path)
    assert paths.path_error((1, 0.01), IS) == pytest.approx(4)
    assert paths.first_error(1, IS) == pytest.approx(1)
    table = paths_table(paths, [(1, None), (1, 0.01)], [IS, RW])
    assert r"Uniform IS & \textbf{1.00} & 4.00 \\" in table
    assert r"GFlowNet, reweighted, reused & 5.00 & \textbf{3.00} \\" in table


def test_the_same_method_twice_on_a_path_is_refused(tmp_path: Path) -> None:
    for name in ("x", "y"):
        write_path(tmp_path / name, {IS: [[0.1], [0.1]]}, 0.01)
    with pytest.raises(ValueError, match="already read"):
        Paths(tmp_path)


def test_training_gap_pairs_reviews_with_exact_training(tmp_path: Path) -> None:
    write_training(tmp_path / "full", "head_training.run")
    write_training(tmp_path / "mlp", "head_training.run", head={"hidden": 8})
    write_training(tmp_path / "tenth", "head_training.run", budget_divisor=10)
    write_training(tmp_path / "external", "head_training.run_external")
    training = training_runs(tmp_path)
    assert training.keys() == {("linear", 1), ("two-layer", 1), ("linear", 10), ("cohort 2", 1)}
    assert gap(training["linear", 1], "importance") == pytest.approx(0.1)


def test_the_command_writes_every_file(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for words, rates in ((200, (0.002, 0.01, 0.1, 0.3)), (320, (0.002, 0.01))):
        for rate in rates:
            errors = {m: rng.uniform(0.01, 0.1, size=(4, 2)).tolist() for m in NAMES}
            write_path(tmp_path / "runs" / f"{words}-{rate}", errors, rate, words)
    for divisor in (1, 10, 100):
        write_training(
            tmp_path / "runs" / f"t{divisor}", "head_training.run", budget_divisor=divisor
        )
    write_training(tmp_path / "runs" / "mlp", "head_training.run", head={"hidden": 8})
    write_training(tmp_path / "runs" / "external", "head_training.run_external")
    main([str(tmp_path / "runs"), str(tmp_path / "out")])
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "imdb_paths.pdf",
        "imdb_table_main.tex",
        "imdb_table_paths.tex",
        "imdb_table_training.tex",
        "imdb_numbers.json",
    }
    numbers = json.loads((tmp_path / "out" / "imdb_numbers.json").read_text())
    assert numbers["equal_weight_share_of_gain_missed"] == pytest.approx(1)
    assert numbers["cohorts"]["1"]["variants_per_review"] == [3, 5]
    assert numbers["worst_case_accuracy_percent"]["exact"] == 50
    with pytest.raises(SystemExit, match="usage"):
        main([str(tmp_path)])
