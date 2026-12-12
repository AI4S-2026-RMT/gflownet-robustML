"""Error-versus-cost figures: one panel per (gamma, tau), one line per method, for a fixed d."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; must precede the pyplot import
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.ticker import NullFormatter

from gflownet_robustml.analysis.aggregate import COSTS, Curve
from gflownet_robustml.analysis.sequence import SequenceCurve
from gflownet_robustml.analysis.training import TrainingPoint

# Fixed colours so a method looks the same in every figure (Okabe-Ito, colour-blind safe).
METHOD_COLORS = {
    "exact_independent": "#000000",
    "importance": "#E69F00",
    "mcmc_individual": "#56B4E9",
    "mcmc_joint": "#0072B2",
    "gflownet": "#D55E00",
    "gflownet_reweighted": "#CC79A7",
}


def cost_label(cost: str, gradient_weight: float) -> str:
    if cost == "model_evaluations":
        return f"model evaluations (loss + {gradient_weight:g} x gradient)"
    return "wall-clock seconds"


def plot_error_vs_cost(curves: list[Curve], d: int, cost: str, path: Path, title: str = "") -> None:
    """Grid of log-log panels (rows: gamma, columns: tau) for dimension ``d``.

    Lines are the median over seeds and the shaded band is the seed range. Each point already
    includes the method's whole setup/training cost (see the runner's cost rules).
    """
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}, got {cost!r}")
    selected = [c for c in curves if c.d == d]
    if not selected:
        raise ValueError(f"no curves for d={d}")
    gammas = sorted({c.gamma for c in selected})
    taus = sorted({c.tau for c in selected})
    fig, axes = plt.subplots(
        len(gammas),
        len(taus),
        figsize=(3.4 * len(taus), 2.7 * len(gammas)),
        sharex="col",
        sharey=True,
        squeeze=False,
    )
    for i, gamma in enumerate(gammas):
        for j, tau in enumerate(taus):
            ax = axes[i][j]
            for curve in selected:
                if curve.gamma != gamma or curve.tau != tau:
                    continue
                color = METHOD_COLORS.get(curve.method)
                x = curve.cost(cost)
                ax.plot(x, curve.error, marker="o", ms=3, color=color, label=curve.method)
                ax.fill_between(x, curve.error_low, curve.error_high, color=color, alpha=0.18)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(rf"$\tau={tau:g}$", fontsize=10)
            if j == 0:
                ax.set_ylabel(rf"$\gamma={gamma:g}$" + "\nrelative error")
            if i == len(gammas) - 1:
                ax.set_xlabel(cost_label(cost, selected[0].gradient_weight))
    handles: dict[str, Artist] = {}
    for ax in axes.ravel():
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    fig.legend(
        list(handles.values()),
        list(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=len(handles),
        frameon=False,
    )
    fig.suptitle(
        f"d = {d}" + (f", {title}" if title else ""), y=0.995, x=0.02, ha="left", fontsize=10
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


MODE_STYLE = {"fresh": "--", "reuse": "-"}


def _sequence_grid(
    curves: list[SequenceCurve], d: int, step_length: float, draw, xlabel: str, path: Path
) -> None:
    """Shared layout for part B figures: rows gamma, columns tau, for one (d, step length)."""
    selected = [c for c in curves if c.setting[0] == d and c.setting[3] == step_length]
    if not selected:
        raise ValueError(f"no sequence curves for d={d}, step_length={step_length}")
    gammas = sorted({c.setting[1] for c in selected})
    taus = sorted({c.setting[2] for c in selected})
    fig, axes = plt.subplots(
        len(gammas),
        len(taus),
        figsize=(max(3.4 * len(taus), 7.0), 2.7 * len(gammas)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for i, gamma in enumerate(gammas):
        for j, tau in enumerate(taus):
            ax = axes[i][j]
            draw(ax, [c for c in selected if c.setting[1:3] == (gamma, tau)])
            ax.set_yscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(rf"$\tau={tau:g}$", fontsize=10)
            if j == 0:
                ax.set_ylabel(rf"$\gamma={gamma:g}$" + "\nrelative error")
            if i == len(gammas) - 1:
                ax.set_xlabel(xlabel)
    handles: dict[str, Artist] = {}
    for ax in axes.ravel():
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    fig.legend(
        list(handles.values()),
        list(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(len(handles), 3),
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(f"d = {d}, step length {step_length:g}", y=0.995, x=0.02, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_along_path(
    curves: list[SequenceCurve], d: int, step_length: float, path: Path
) -> None:
    """Error of the averaged gradient at each predictor of the sequence.

    Solid = reuse, dashed = fresh start; median over seeds, band = seed range. Pass the arms of
    one budget: several would be indistinguishable.
    """

    def draw(ax, panel: list[SequenceCurve]) -> None:
        for curve in panel:
            x = np.arange(len(curve.error))
            color = METHOD_COLORS.get(curve.base_sampler)
            label = f"{curve.base_sampler}_{curve.mode}"
            ax.plot(x, curve.error, MODE_STYLE[curve.mode], color=color, label=label, lw=1.4)
            ax.fill_between(x, curve.error_low, curve.error_high, color=color, alpha=0.12)

    _sequence_grid(curves, d, step_length, draw, "predictor step", path)


def plot_cost_vs_error(curves: list[SequenceCurve], d: int, step_length: float, path: Path) -> None:
    """Total model evaluations over the whole path against the mean error over the path.

    One line per sampler and mode, joining its budgets (median over seeds, bars = seed range);
    solid and filled = reuse, dashed and hollow = fresh.
    """

    def draw(ax, panel: list[SequenceCurve]) -> None:
        lines: dict[tuple[str, str], list[SequenceCurve]] = {}
        for curve in panel:
            lines.setdefault((curve.base_sampler, curve.mode), []).append(curve)
        for (sampler, mode), arms in lines.items():
            arms = sorted(arms, key=lambda c: np.median(c.total_model_evaluations))
            x = np.array([np.median(c.total_model_evaluations) for c in arms])
            y = np.array([np.median(c.mean_error) for c in arms])
            xerr = [
                x - [c.total_model_evaluations.min() for c in arms],
                [c.total_model_evaluations.max() for c in arms] - x,
            ]
            yerr = [
                y - [c.mean_error.min() for c in arms],
                [c.mean_error.max() for c in arms] - y,
            ]
            color = METHOD_COLORS.get(sampler)
            ax.errorbar(
                x,
                y,
                xerr=xerr,
                yerr=yerr,
                linestyle=MODE_STYLE[mode],
                marker="o" if mode == "reuse" else "s",
                mfc=color if mode == "reuse" else "white",
                color=color,
                ms=6,
                capsize=2,
                lw=1,
                label=f"{sampler}_{mode}",
            )
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())  # minor labels overlap on short ranges

    weight = curves[0].gradient_weight if curves else 3.0
    xlabel = f"total model evaluations\n(loss + {weight:g} x gradient, whole path)"
    _sequence_grid(curves, d, step_length, draw, xlabel, path)


def plot_gap_vs_cost(points: list[TrainingPoint], d: int, path: Path) -> None:
    """Share of the ERM-to-exact test gap left open against total cost, one line per sampler.

    Symmetric-log y axis: gaps span 1 to about 0 and can be slightly negative.
    """
    selected = [p for p in points if p.d == d]
    if not selected:
        raise ValueError(f"no training points for d={d}")
    gammas = sorted({p.gamma for p in selected})
    taus = sorted({p.tau for p in selected})
    fig, axes = plt.subplots(
        len(gammas),
        len(taus),
        figsize=(max(3.6 * len(taus), 7.0), 2.8 * len(gammas)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for i, gamma in enumerate(gammas):
        for j, tau in enumerate(taus):
            ax = axes[i][j]
            panel = [p for p in selected if (p.gamma, p.tau) == (gamma, tau)]
            for sampler in dict.fromkeys(p.sampler for p in panel):
                line = sorted(
                    (p for p in panel if p.sampler == sampler), key=lambda p: p.model_evaluations
                )
                x = [p.model_evaluations for p in line]
                color = METHOD_COLORS.get(sampler)
                ax.plot(x, [p.gap for p in line], "o-", ms=3, color=color, label=sampler)
                ax.fill_between(
                    x,
                    [p.gap_low for p in line],
                    [p.gap_high for p in line],
                    color=color,
                    alpha=0.15,
                )
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=0.01)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(rf"$\tau={tau:g}$", fontsize=10)
            if j == 0:
                ax.set_ylabel(rf"$\gamma={gamma:g}$" + "\ngap left open")
            if i == len(gammas) - 1:
                ax.set_xlabel("total model evaluations")
    handles: dict[str, Artist] = {}
    for ax in axes.ravel():
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    fig.legend(
        list(handles.values()),
        list(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(len(handles), 3),
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(f"d = {d}", y=0.995, x=0.02, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)
