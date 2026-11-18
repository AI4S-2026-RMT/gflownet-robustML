"""Error-versus-cost figures: one panel per (gamma, tau), one line per method, for a fixed d."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; must precede the pyplot import
import matplotlib.pyplot as plt
from matplotlib.artist import Artist

from gflownet_robustml.analysis.aggregate import COSTS, Curve

# Fixed colours so a method looks the same in every figure (Okabe-Ito, colour-blind safe).
METHOD_COLORS = {
    "exact_independent": "#000000",
    "importance": "#E69F00",
    "mcmc_individual": "#56B4E9",
    "mcmc_joint": "#0072B2",
    "gflownet": "#D55E00",
}
COST_LABELS = {"loss_evaluations": "loss evaluations", "seconds": "wall-clock seconds"}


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
                ax.set_xlabel(COST_LABELS[cost])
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
