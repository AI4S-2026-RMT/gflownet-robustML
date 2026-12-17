"""Figure and tables for imdb_results.ipynb, from the committed archive results/imdb.tar.xz.

The numbers come from the functions that make the report's figure and tables
(``gflownet_robustml.imdb.paper_figures``); this module only displays them.
"""

from __future__ import annotations

import tarfile
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Image

from gflownet_robustml.imdb import paper_figures as report

Training = dict[tuple[str, int], list[report.Row]]


def load(results: Path) -> tuple[report.Paths, Training, dict[str, Any]]:
    """Path runs, training runs and quoted numbers; unpacks the archive on first use."""
    if not (results / "imdb").exists():
        with tarfile.open(results / "imdb.tar.xz") as archive:
            archive.extractall(results, filter="data")
    paths, training = report.Paths(results / "imdb"), report.training_runs(results / "imdb")
    return paths, training, report.numbers(paths, training)


def path_name(path: report.PathKey) -> str:
    return f"Cohort {path[0]}, {path[1]:g}"


def cohort_table(numbers: dict[str, Any]) -> pd.DataFrame:
    columns = {
        "reviews": "Reviews",
        "variants": "Legal variants",
        "eligible_reviews": "Reviews screened",
        "flipped_by_one_substitution": "Flipped by one substitution (of those screened)",
    }
    table = pd.DataFrame(numbers["cohorts"]).T[list(columns)].rename(columns=columns)
    return table.rename(index=lambda c: f"Cohort {c}")


def movement_table(numbers: dict[str, Any]) -> pd.DataFrame:
    rows = {
        name.replace("cohort", "Cohort").replace("learning rate ", ""): {
            "Head movement per update (%)": round(drift["head_movement_per_update_percent"], 1),
            "Cosine between consecutive gradients": round(drift["gradient_cosine"], 2),
        }
        for name, drift in numbers["paths"].items()
    }
    return pd.DataFrame(rows).T


def path_figure(paths: report.Paths) -> Image:
    with tempfile.TemporaryDirectory() as folder, plt.rc_context({"savefig.dpi": 170}):
        file = Path(folder) / "imdb_paths.png"
        report.plot_paths(paths, file)
        return Image(data=file.read_bytes(), width=900)


def error_table(paths: report.Paths) -> HTML:
    """Relative error (%) at the first head and over each path; lowest per column in bold."""
    columns = {}
    for cohort in (1, 2):
        columns[f"Cohort {cohort}, first head"] = {
            name: paths.first_error(cohort, method) for method, name in report.NAMES.items()
        }
        for path in sorted(p for p in paths.rows if p[0] == cohort):
            columns[path_name(path)] = {
                name: paths.path_error(path, method) for method, name in report.NAMES.items()
            }
    table = pd.DataFrame(columns)
    cells = table.apply(
        lambda column: [f"<b>{v:.2f}</b>" if v == column.min() else f"{v:.2f}" for v in column]
    )
    return HTML(cells.to_html(escape=False))


def cost_table(numbers: dict[str, Any], path: str) -> pd.DataFrame:
    run = numbers["paths"][path]
    table = pd.DataFrame(
        {"Loss evaluations (millions)": run["loss_evaluations"], "Seconds": run["seconds"]}
    )
    table["Loss evaluations (millions)"] = (table.iloc[:, 0] / 1e6).round(2)
    return table.round({"Seconds": 0}).astype({"Seconds": int})


def reuse_table(numbers: dict[str, Any]) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "Uniform IS / reused GFlowNet, second half": numbers["uniform_is_over_rw_second_half"],
            "Fresh / reused GFlowNet, whole path": numbers["rw_fresh_over_reused"],
        }
    )
    return table.rename(index=lambda name: name.capitalize()).round(2)


def training_table(training: Training) -> pd.DataFrame:
    """Held-out robust objective minus that of exact-gradient training, in units of 1e-3."""
    names = ["Cohort 1 folds", "Cohort 2", "Two-layer head", "Budget / 10", "Budget / 100"]
    cells = {
        name: {
            label: "n/a"  # clean training draws no samples, so it has no budget
            if arm == "erm" and key[1] > 1
            else f"{1e3 * report.gap(training[key], arm):.2f}"
            for arm, label in report.ARMS.items()
        }
        for name, key in zip(names, report.SETTINGS.values(), strict=True)
    }
    return pd.DataFrame(cells)


def accuracy_table(numbers: dict[str, Any]) -> pd.DataFrame:
    clean, worst = numbers["clean_accuracy_percent"], numbers["worst_case_accuracy_percent"]
    rows = {"ERM": "erm", "Exact robust gradient": "exact"}
    return pd.DataFrame(
        {
            "Clean accuracy (%)": {name: clean[arm] for name, arm in rows.items()},
            "Worst-case accuracy (%)": {name: worst[arm] for name, arm in rows.items()},
        }
    ).round(1)
