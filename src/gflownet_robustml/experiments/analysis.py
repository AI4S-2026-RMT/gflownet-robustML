"""Saved scientific figures and seed summaries; no reference-driven stopping rules."""

from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

# Methods whose cost includes an adaptation prefix; figures show their S=2048 estimates only.
STATEFUL_METHODS = ("gflownet", "gflownet_reweighted", "mcmc_individual", "mcmc_joint")
COLORS = {
    "importance": "C0",
    "exact_independent": "C1",
    "mcmc_individual": "C2",
    "mcmc_joint": "C3",
    "gflownet": "C4",
    "gflownet_reweighted": "C5",
}
# Checkpoints near 130,000 loss evaluations at S=2048. The reweighted GFlowNet is left out: its
# estimate alone costs 131,072 evaluations, so it has no checkpoint near that budget.
NEAR_130K_UPDATES = {
    "importance": 0,
    "exact_independent": 0,
    "mcmc_individual": 0,
    "mcmc_joint": 0,
    "gflownet": 1000,
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_analysis(cfg: DictConfig, output_dir: Path) -> None:
    """Summarize paired seeds and plot prescribed checkpoints, with seed ranges."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = Path(str(cfg.experiment.source)).resolve()
    raw = []
    for path in sorted(source.glob("seed*/*/metrics.csv")):
        if not (path.parent / "DONE").exists():
            continue
        for row in read_rows(path):
            row["method"] = path.parent.name
            raw.append(row)
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    fields = ["d", "gamma", "tau", "method", "updates", "samples"]
    measurements = [
        "loss_evaluations",
        "gradient_evaluations",
        "seconds",
        "per_observation_error",
        "averaged_error",
        "ess_fraction",
        "acceptance_rate",
        "tb_loss",
    ]
    for row in raw:
        groups[tuple(row[f] for f in fields)].append(row)
    summaries: list[dict[str, Any]] = []
    for key, records in sorted(groups.items()):
        summary: dict[str, Any] = dict(zip(fields, key, strict=True))
        summary["seeds"] = len(records)
        for metric in measurements:
            values = np.array([float(row[metric]) for row in records])
            values = values[np.isfinite(values)]
            for suffix, value in zip(
                ["median", "min", "max"],
                [np.median(values), np.min(values), np.max(values)]
                if len(values)
                else [np.nan] * 3,
                strict=True,
            ):
                summary[f"{metric}_{suffix}"] = value
        summaries.append(summary)
    write_rows(output_dir / "summary.csv", summaries)
    write_rows(output_dir / "all_metrics.csv", raw)
    matched = [
        r
        for r in summaries
        if int(r["samples"]) == 2048 and int(r["updates"]) == NEAR_130K_UPDATES.get(r["method"])
    ]
    write_rows(output_dir / "near_130k_loss_evaluations.csv", matched)
    settings = sorted({(r["d"], r["gamma"], r["tau"]) for r in summaries})
    for d, gamma, tau in settings:
        selected = [r for r in summaries if (r["d"], r["gamma"], r["tau"]) == (d, gamma, tau)]
        for error in ["averaged_error", "per_observation_error"]:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
            for method in sorted({r["method"] for r in selected}):
                points = [r for r in selected if r["method"] == method]
                if method in STATEFUL_METHODS:
                    points = [r for r in points if int(r["samples"]) == 2048]
                for ax, cost in zip(axes, ["loss_evaluations", "seconds"], strict=True):
                    ordered = sorted(points, key=lambda r: float(r[f"{cost}_median"]))
                    # An untrained GFlowNet uses zero loss evaluations: omit only that point
                    # on the logarithmic loss axis, while retaining it in all CSV outputs.
                    ordered = [r for r in ordered if float(r[f"{cost}_median"]) > 0]
                    x = [float(r[f"{cost}_median"]) for r in ordered]
                    y = [float(r[f"{error}_median"]) for r in ordered]
                    (line,) = ax.plot(
                        x, y, marker="o", markersize=3, label=method, color=COLORS[method]
                    )
                    ax.fill_between(
                        x,
                        [float(r[f"{error}_min"]) for r in ordered],
                        [float(r[f"{error}_max"]) for r in ordered],
                        color=line.get_color(),
                        alpha=0.12,
                    )
                    ax.set(xscale="log", yscale="log", xlabel=cost.replace("_", " "))
                    ax.grid(alpha=0.2)
            axes[0].set_ylabel(error.replace("_", " "))
            axes[1].legend(fontsize=7)
            fig.suptitle(f"d={d}, gamma={gamma}, tau={tau}; median and seed range")
            fig.savefig(output_dir / f"d{d}_g{gamma}_t{tau}_{error}.png", dpi=160)
            plt.close(fig)
    # Prespecified final checkpoints, rather than selecting a winner using reference errors.
    finals = []
    for setting, method in itertools.product(settings, sorted({r["method"] for r in raw})):
        selected = [
            r for r in raw if (r["d"], r["gamma"], r["tau"]) == setting and r["method"] == method
        ]
        if not selected:
            continue
        endpoint = max((int(r["updates"]), int(r["samples"])) for r in selected)
        finals.extend(r for r in selected if (int(r["updates"]), int(r["samples"])) == endpoint)
    write_rows(output_dir / "final_checkpoints.csv", finals)
    endpoint_summary: list[dict[str, Any]] = []
    for d, method in sorted({(r["d"], r["method"]) for r in finals}):
        records = [r for r in finals if r["d"] == d and r["method"] == method]
        record: dict[str, Any] = {"d": d, "method": method, "cases": len(records)}
        for metric in [
            "averaged_error",
            "per_observation_error",
            "seconds",
            "loss_evaluations",
            "gradient_evaluations",
        ]:
            record[f"median_{metric}"] = float(np.median([float(r[metric]) for r in records]))
        endpoint_summary.append(record)
    write_rows(output_dir / "endpoints_by_dimension.csv", endpoint_summary)
    sequence = Path(str(cfg.experiment.get("sequence_source", ""))) / "metrics.csv"
    training = Path(str(cfg.experiment.get("training_source", ""))) / "metrics.csv"
    if sequence.is_file():
        summarize_sequence(sequence, output_dir)
    if training.is_file():
        summarize_training(training, output_dir)


def summarize_sequence(source: Path, output_dir: Path) -> None:
    """Paired final-target reuse ratios; each pair has identical data and predictor path."""
    rows = read_rows(source)
    last = max(int(row["target"]) for row in rows)
    fields = ["seed", "d", "gamma", "tau", "step_size", "method", "budget"]
    pairs: dict[tuple[str, ...], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        if int(row["target"]) == last:
            pairs[tuple(row[f] for f in fields)][row["mode"]] = row
    paired: list[dict[str, Any]] = []
    for key, pair in sorted(pairs.items()):
        if set(pair) != {"fresh", "reuse"}:
            continue
        record: dict[str, Any] = dict(zip(fields, key, strict=True))
        path_key = (
            f"s{record['seed']}_d{record['d']}_g{record['gamma']}_t{record['tau']}"
            f"_eta{record['step_size']}"
        )
        exact = np.load(source.parent / f"path_{path_key}.npz")["gradients"][-1]
        record["reference_average_gradient_norm"] = float(np.linalg.norm(exact.mean(axis=0)))
        for mode, row in pair.items():
            for metric in [
                "averaged_error",
                "per_observation_error",
                "seconds",
                "loss_evaluations",
            ]:
                record[f"{mode}_{metric}"] = float(row[metric])
            estimate_path = source.parent / (
                f"estimates_{path_key}_{record['method']}_{record['budget']}_{mode}.npz"
            )
            estimate = np.load(estimate_path)["gradients"][-1]
            record[f"{mode}_absolute_averaged_error"] = float(
                np.linalg.norm(estimate.mean(axis=0) - exact.mean(axis=0))
            )
        record["reuse_over_fresh_error"] = (
            record["reuse_averaged_error"] / record["fresh_averaged_error"]
        )
        paired.append(record)
    write_rows(output_dir / "sequence_paired_final.csv", paired)
    import matplotlib.pyplot as plt

    for (d, eta), error_metric in itertools.product(
        sorted({(r["d"], r["step_size"]) for r in paired}),
        ["averaged_error", "absolute_averaged_error"],
    ):
        selected = [r for r in paired if r["d"] == d and r["step_size"] == eta]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for method in sorted({r["method"] for r in selected}):
            for mode in ["fresh", "reuse"]:
                budgets = sorted({int(r["budget"]) for r in selected if r["method"] == method})
                records = [
                    [r for r in selected if r["method"] == method and int(r["budget"]) == b]
                    for b in budgets
                ]
                for ax, cost in zip(axes, ["loss_evaluations", "seconds"], strict=True):
                    ax.plot(
                        [np.median([r[f"{mode}_{cost}"] for r in group]) for group in records],
                        [
                            np.median([r[f"{mode}_{error_metric}"] for r in group])
                            for group in records
                        ],
                        marker="o",
                        linestyle="-" if mode == "reuse" else "--",
                        label=f"{method} {mode}",
                    )
                    ax.set(xscale="log", yscale="log", xlabel=f"Cumulative {cost}")
                    ax.grid(alpha=0.2)
        axes[0].set_ylabel(f"Final-target {error_metric.replace('_', ' ')}")
        axes[1].legend(fontsize=6)
        fig.suptitle(f"Common predictor path d={d}, step size={eta}; seed medians")
        suffix = "_absolute" if error_metric.startswith("absolute") else ""
        fig.savefig(output_dir / f"sequence_d{d}_eta{eta}{suffix}.png", dpi=160)
        plt.close(fig)


def summarize_training(source: Path, output_dir: Path) -> None:
    """Final differences against the same-instance finite-iteration exact-gradient control."""
    import matplotlib.pyplot as plt

    rows = read_rows(source)
    last = max(int(row["step"]) for row in rows)
    keys = ["seed", "d", "gamma", "tau"]
    exact = {
        tuple(row[k] for k in keys): row
        for row in rows
        if row["method"] == "enumeration" and int(row["step"]) == last
    }
    paired = []
    for row in rows:
        if int(row["step"]) != last:
            continue
        reference = exact[tuple(row[k] for k in keys)]
        record: dict[str, Any] = dict(row)
        for metric in ["train_objective", "test_objective", "clean_test_loss"]:
            record[f"{metric}_minus_enumeration"] = float(row[metric]) - float(reference[metric])
        paired.append(record)
    write_rows(output_dir / "training_paired_final.csv", paired)
    for d, gamma, tau in sorted({(r["d"], r["gamma"], r["tau"]) for r in rows}):
        subset = [r for r in rows if (r["d"], r["gamma"], r["tau"]) == (d, gamma, tau)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for method in sorted({r["method"] for r in subset}):
            for ax, metric in zip(axes, ["test_objective", "clean_test_loss"], strict=True):
                steps = sorted({int(r["step"]) for r in subset})
                values = [
                    [
                        float(r[metric])
                        for r in subset
                        if r["method"] == method and int(r["step"]) == step
                    ]
                    for step in steps
                ]
                (line,) = ax.plot(steps, [np.median(v) for v in values], label=method)
                ax.fill_between(
                    steps,
                    [min(v) for v in values],
                    [max(v) for v in values],
                    color=line.get_color(),
                    alpha=0.1,
                )
                ax.set(xlabel="Predictor updates", ylabel=metric.replace("_", " "))
                ax.grid(alpha=0.2)
        axes[1].legend(fontsize=7)
        fig.suptitle(f"Robust training d={d}, gamma={gamma}, tau={tau}; median and seed range")
        fig.savefig(output_dir / f"training_d{d}_g{gamma}_t{tau}.png", dpi=160)
        plt.close(fig)
