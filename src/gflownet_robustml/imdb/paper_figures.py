"""The IMDb figure, tables and quoted numbers of the report, from saved runs.

    uv run python -m gflownet_robustml.imdb.paper_figures results/imdb reports/figures

Reads every run below the first folder; what a run is (cohort, learning rate, head, budget) comes
from the configuration in its ``metadata.json``, not from its path. Writes ``imdb_paths.pdf``,
``imdb_table_main.tex``, ``imdb_table_paths.tex``, ``imdb_table_training.tex`` and
``imdb_numbers.json`` (the numbers quoted in the text). Nothing is sampled or trained.

Path errors are the relative errors of the averaged gradient: per seed the mean over the heads of
a path, then the median over seeds. Training gaps are per review the mean over seeds, then the
mean over reviews, minus the same for exact-gradient training.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

Row = dict[str, str]
Method = tuple[str, str]  # (method, mode)
PathKey = tuple[int, float]  # (cohort, learning rate)

NAMES: dict[Method, str] = {
    ("importance", "reuse"): "Uniform IS",
    ("importance_prior", "reuse"): "Prior IS",
    ("metropolis", "fresh"): "Metropolis, fresh",
    ("metropolis", "reuse"): "Metropolis, reused",
    ("gflownet", "reuse"): "GFlowNet, equal weights",
    ("gflownet_reweighted", "fresh"): "GFlowNet, reweighted, fresh",
    ("gflownet_reweighted", "reuse"): "GFlowNet, reweighted, reused",
    ("per_review_reweighted", "reuse"): "Per-review GFlowNets",
}
COLOURS = {  # Okabe-Ito palette
    "importance": "#0072B2",
    "importance_prior": "#56B4E9",
    "metropolis": "#E69F00",
    "gflownet": "#D55E00",
    "gflownet_reweighted": "#009E73",
    "per_review_reweighted": "#CC79A7",
}
ARMS = {
    "erm": "ERM",
    "importance": "Uniform IS",
    "importance_prior": "Prior IS",
    "metropolis": "Metropolis",
    "gflownet": "GFlowNet EW",
    "gflownet_reweighted": "GFlowNet RW",
}
SETTINGS = {  # columns of the training table
    "folds": ("linear", 1),
    "cohort 2": ("cohort 2", 1),
    "2-layer": ("two-layer", 1),
    r"$\div10$": ("linear", 10),
    r"$\div100$": ("linear", 100),
}
SMOOTH = (0.002, 0.01)
OSCILLATING = (0.1, 0.3)
IS, RW, RW_FRESH, EW, PER_REVIEW = (
    ("importance", "reuse"),
    ("gflownet_reweighted", "reuse"),
    ("gflownet_reweighted", "fresh"),
    ("gflownet", "reuse"),
    ("per_review_reweighted", "reuse"),
)


# ----------------------------------------------------------------- loading
def read(path: Path) -> list[Row]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def runs(root: Path, entry_point: str) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Folder and experiment configuration of every run of ``entry_point`` below ``root``."""
    for metadata in sorted(root.rglob("metadata.json")):
        experiment = json.loads(metadata.read_text())["config"].get("experiment", {})
        if experiment.get("_target_") == f"gflownet_robustml.imdb.{entry_point}":
            yield metadata.parent, experiment


class Paths:
    """Metrics of the screened path runs, as ``(heads, seeds)`` arrays per method."""

    def __init__(self, root: Path) -> None:
        self.rows: dict[PathKey, dict[Method, list[Row]]] = {}
        self.folders: dict[PathKey, Path] = {}
        for folder, c in runs(root, "benchmark.run"):
            if not c.get("screen"):
                continue
            key = (1 if c["max_words"] <= 200 else 2, float(c["head_step"]))
            self.folders.setdefault(key, folder)
            found: dict[Method, list[Row]] = defaultdict(list)
            for row in read(folder / "metrics.csv"):
                found[row["method"], row["mode"]].append(row)
            path = self.rows.setdefault(key, {})
            if twice := path.keys() & found.keys():
                raise ValueError(f"{folder}: {sorted(twice)} already read for the same path")
            path.update(found)

    def get(self, path: PathKey, method: Method, column: str) -> np.ndarray:
        rows = self.rows[path][method]
        values = {(int(r["head"]), int(r["seed"])): float(r[column]) for r in rows}
        heads = sorted({h for h, _ in values})
        seeds = sorted({s for _, s in values})
        return np.array([[values[h, s] for s in seeds] for h in heads])

    def error(self, path: PathKey, method: Method) -> np.ndarray:
        """Relative error (%) of the averaged gradient, ``(heads, seeds)``."""
        return 100 * self.get(path, method, "averaged_relative_error")

    def path_error(self, path: PathKey, method: Method) -> float:
        return float(np.median(self.error(path, method).mean(axis=0)))

    def first_error(self, cohort: int, method: Method) -> float:
        """Median error at the first head, which is the same on every path of a cohort."""
        path = min(p for p in self.rows if p[0] == cohort)
        return float(np.median(self.error(path, method)[0]))


def training_runs(root: Path) -> dict[tuple[str, int], list[Row]]:
    """``per_review.csv`` of every training run, by (head or evaluation cohort, divisor)."""
    result = {}
    for folder, c in runs(root, "head_training.run"):
        head = "two-layer" if (c.get("head") or {}).get("hidden") else "linear"
        result[head, int(c.get("budget_divisor", 1))] = read(folder / "per_review.csv")
    for folder, _ in runs(root, "head_training.run_external"):
        result["cohort 2", 1] = read(folder / "per_review.csv")
    return result


def review_means(rows: list[Row], arm: str, measure: str) -> np.ndarray:
    """Per review, the mean of ``measure`` over the seeds of ``arm``; reviews sorted by file."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["arm"] == arm:
            values[row["file"]].append(float(row[measure]))
    return np.array([np.mean(values[f]) for f in sorted(values)])


def gap(rows: list[Row], arm: str) -> float:
    """Held-out robust objective of ``arm`` minus that of exact-gradient training."""
    return float(
        (review_means(rows, arm, "objective") - review_means(rows, "exact", "objective")).mean()
    )


# ----------------------------------------------------------------- figure
def plot_paths(paths: Paths, path: Path) -> None:
    style: dict[Any, Any] = {
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.4), sharex=True)
        for cohort in (1, 2):
            for column, rate in enumerate(SMOOTH):
                ax = axes[cohort - 1, column]
                for method, name in NAMES.items():
                    if method == ("metropolis", "fresh"):
                        continue
                    error, colour = paths.error((cohort, rate), method), COLOURS[method[0]]
                    heads, fresh = np.arange(len(error)), method[1] == "fresh"
                    ax.plot(
                        heads,
                        np.median(error, axis=1),
                        "--" if fresh else "-",
                        color=colour,
                        label=name,
                        linewidth=1.0 if fresh else 1.3,
                    )
                    if method in (IS, RW):
                        low, high = error.min(axis=1), error.max(axis=1)
                        ax.fill_between(heads, low, high, color=colour, alpha=0.15, linewidth=0)
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.set_title(f"Cohort {cohort}, learning rate {rate:g}")
        for ax in axes[:, 0]:
            ax.set_ylabel("Gradient error (%)")
        for ax in axes[1]:
            ax.set_xlabel("Head along the predictor path")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.01)
        )
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


# ----------------------------------------------------------------- tables
def tabular(header: Sequence[str], names: Sequence[str], cells: Sequence[Sequence[str]]) -> str:
    lines = [rf"\begin{{tabular}}{{l{'r' * (len(header) - 1)}}}", r"\toprule"]
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join([name, *row]) + r" \\" for name, row in zip(names, cells, strict=True)]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def paths_table(
    paths: Paths, columns: Sequence[tuple[int, float | None]], methods: Sequence[Method]
) -> str:
    """Error (%) per method and column: a path, or the first head if the rate is ``None``."""
    values = np.array(
        [
            [
                paths.first_error(cohort, m)
                if rate is None
                else paths.path_error((cohort, rate), m)
                for cohort, rate in columns
            ]
            for m in methods
        ]
    )
    best = values.argmin(axis=0)
    cells = [
        [rf"\textbf{{{v:.2f}}}" if best[j] == i else f"{v:.2f}" for j, v in enumerate(row)]
        for i, row in enumerate(values)
    ]
    header = [
        "Method",
        *(f"C{c} {'first' if rate is None else f'{rate:g}'}" for c, rate in columns),
    ]
    return tabular(header, [NAMES[m] for m in methods], cells)


def training_table(training: dict[tuple[str, int], list[Row]]) -> str:
    """Gap to exact-gradient training (x 1e-3); ERM does not depend on the budget."""
    cells = [
        [
            "--" if arm == "erm" and key[1] > 1 else f"{1e3 * gap(training[key], arm):.2f}"
            for key in SETTINGS.values()
        ]
        for arm in ARMS
    ]
    return tabular(["Method", *SETTINGS], list(ARMS.values()), cells)


# ----------------------------------------------------------------- numbers in the text
def numbers(paths: Paths, training: dict[tuple[str, int], list[Row]]) -> dict[str, Any]:
    smooth = [p for p in sorted(paths.rows) if p[1] in SMOOTH]
    oscillating = [p for p in sorted(paths.rows) if p[1] in OSCILLATING]
    result: dict[str, Any] = {"paths": {}, "cohorts": {}}
    for p in sorted(paths.rows):
        drift = json.loads((paths.folders[p] / "path.json").read_text())
        result["paths"][f"cohort {p[0]}, learning rate {p[1]:g}"] = {
            "head_movement_per_update_percent": 100 * drift["relative_movement_median"],
            "gradient_cosine": drift["gradient_cosine_median"],
            "equal_weight_policy_tv": float(  # median over seeds, then over heads
                np.median(np.median(paths.get(p, EW, "policy_tv"), axis=1))
            ),
            "loss_evaluations": {
                NAMES[m]: float(np.median(paths.get(p, m, "loss_evaluations")[-1])) for m in NAMES
            },
            "seconds": {NAMES[m]: float(np.median(paths.get(p, m, "seconds")[-1])) for m in NAMES},
        }
    for cohort in (1, 2):
        folder = paths.folders[min(p for p in paths.rows if p[0] == cohort)]
        sizes = json.loads((folder / "preparation.json").read_text())["support_sizes"]
        screening = read(folder / "screening.csv")
        result["cohorts"][str(cohort)] = {
            "reviews": len(sizes),
            "variants_per_review": [min(sizes), max(sizes)],
            "variants": sum(sizes),
            "eligible_reviews": len(screening),
            "flipped_by_one_substitution": sum(r["flips"] == "True" for r in screening),
        }

    def late(p: PathKey, m: Method) -> float:  # second half of the path, as in path_error
        error = paths.error(p, m)
        return float(np.median(error[len(error) // 2 :].mean(axis=0)))

    def label(p: PathKey) -> str:
        return f"cohort {p[0]}, {p[1]:g}"

    result["uniform_is_over_rw_second_half"] = {label(p): late(p, IS) / late(p, RW) for p in smooth}
    result["rw_fresh_over_reused"] = {
        label(p): paths.path_error(p, RW_FRESH) / paths.path_error(p, RW) for p in smooth
    }
    result["rw_over_uniform_is_oscillating"] = {
        label(p): paths.path_error(p, RW) / paths.path_error(p, IS) for p in oscillating
    }
    result["peak_error_percent_learning_rate_0.01"] = {
        label(p): {NAMES[m]: float(np.median(paths.error(p, m), axis=1).max())
                   for m in (PER_REVIEW, RW)}
        for p in smooth if p[1] == 0.01
    }  # fmt: skip

    rows = training["linear", 1]
    result["equal_weight_share_of_gain_missed"] = gap(rows, "gflownet") / gap(rows, "erm")
    exact, erm = (review_means(rows, arm, "robust_correct") for arm in ("exact", "erm"))
    draws = np.random.default_rng(0).integers(0, len(exact), size=(10_000, len(exact)))
    interval = np.quantile((exact - erm)[draws].mean(axis=1), [0.025, 0.975])
    result["worst_case_accuracy_percent"] = {
        "exact": 100 * float(exact.mean()),
        "erm": 100 * float(erm.mean()),
        "difference_95_interval": [100 * float(v) for v in interval],  # bootstrap over reviews
    }
    result["clean_accuracy_percent"] = {
        arm: 100 * float(review_means(rows, arm, "clean_correct").mean())
        for arm in ("initial", "erm", "exact")
    }
    return result


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        raise SystemExit("usage: python -m gflownet_robustml.imdb.paper_figures <runs> <output>")
    root, output = Path(args[0]), Path(args[1])
    paths, training = Paths(root), training_runs(root)
    if not paths.rows or not training:
        raise SystemExit(f"no IMDb path and training runs below {root}")
    output.mkdir(parents=True, exist_ok=True)
    plot_paths(paths, output / "imdb_paths.pdf")
    main_columns = [(1, None), (1, 0.002), (1, 0.01), (1, 0.3)]
    all_columns = [(1, None), *((1, r) for r in (*SMOOTH, *OSCILLATING))]
    all_columns += [(2, None), *((2, r) for r in SMOOTH)]
    without_fresh_metropolis = [m for m in NAMES if m != ("metropolis", "fresh")]
    tables = {
        "main": paths_table(paths, main_columns, without_fresh_metropolis),
        "paths": paths_table(paths, all_columns, list(NAMES)),
        "training": training_table(training),
    }
    for name, table in tables.items():
        (output / f"imdb_table_{name}.tex").write_text(table)
    (output / "imdb_numbers.json").write_text(json.dumps(numbers(paths, training), indent=2) + "\n")
    print(f"Wrote the IMDb figure, tables and numbers to {output}")


if __name__ == "__main__":
    main()
