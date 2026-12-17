"""Loaders and figures for ``results.ipynb``: the large IMDB benchmark.

Everything here reads saved outputs; nothing trains or samples. Figures show medians over seeds
with the observed min-max range shaded. The ranges are seed ranges, not confidence intervals.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

IMDB_LARGE = Path("outputs/imdb-large")

# One fixed colour per method (validated categorical palette, light mode), with a marker as
# secondary encoding.
STYLE = {
    "importance": ("#2a78d6", "o", "Uniform IS"),
    "metropolis": ("#1baf7a", "^", "Metropolis"),
    "gflownet": ("#e87ba4", "D", "GFlowNet (paper)"),
    "gflownet_reweighted": ("#6250d6", "P", "GFlowNet, reweighted"),
}
TIERS = ("low", "medium", "high")


def setup() -> None:
    """Recessive axes and grid; thin lines."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
        }
    )


def _style(method: str) -> dict:
    color, marker, label = STYLE[method]
    return {"color": color, "marker": marker, "label": label}


def _plain_log_x(ax: Axes) -> None:
    """No minor tick labels on a logarithmic x axis."""
    ax.xaxis.set_minor_formatter(NullFormatter())


def _percent(ax: Axes) -> None:
    """Percent labels at 1-2-5 steps on a logarithmic error axis; no minor labels."""
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.3g}%"))
    ax.yaxis.set_minor_formatter(NullFormatter())


# ----------------------------------------------------------------------------- IMDB large


def load_imdb(root: Path) -> pd.DataFrame:
    """All tiers and temperatures of the large IMDB benchmark."""
    frames = []
    for tier in (*TIERS, "matched"):
        for path in sorted((root / IMDB_LARGE / tier).glob("eps*/metrics.csv")):
            frame = pd.read_csv(path)
            frame["tier"] = tier
            frame["epsilon"] = float(path.parent.name[3:])
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def imdb_summary(df: pd.DataFrame, metric: str = "per_review_relative_error") -> pd.DataFrame:
    """Per method, mode, tier and eps: path-mean error over heads 1-5 (median and range over
    seeds) and the cumulative loss evaluations after the last head."""
    last = df["head"].max()
    path = df[df["head"] >= 1].groupby(["tier", "epsilon", "method", "mode", "seed"])[metric].mean()
    g = path.groupby(["tier", "epsilon", "method", "mode"])
    cost = df[df["head"] == last].groupby(["tier", "epsilon", "method", "mode"])
    return pd.DataFrame(
        {
            "error": g.median(),
            "error_min": g.min(),
            "error_max": g.max(),
            "loss_evaluations": cost.loss_evaluations.median(),
            "seconds": cost.seconds.median(),
        }
    ).reset_index()


def imdb_table(df: pd.DataFrame) -> pd.DataFrame:
    """The documentation table: error % (cumulative queries), reuse / fresh."""
    s = imdb_summary(df)
    cells = {}
    for (tier, eps, method), g in s.groupby(["tier", "epsilon", "method"]):
        parts = "/".join(f"{100 * e:.1f}" for e in g.sort_values("mode", ascending=False).error)
        cells[(tier, eps, method)] = f"{parts}% ({g.loss_evaluations.median() / 1e3:.0f}k)"
    out = pd.Series(cells).unstack()
    order = [(t, e) for t in (*TIERS, "matched") for e in (1.0, 0.5)]
    out = out.reindex([o for o in order if o in out.index])
    out.columns = [STYLE[c][2] for c in out.columns]
    return out.fillna("")


def imdb_cost_accuracy(df: pd.DataFrame, exact_cost: float | None = None) -> Figure:
    """Path-mean per-review error against cumulative head-loss queries, both temperatures."""
    s = imdb_summary(df)
    epsilons = sorted(s.epsilon.unique(), reverse=True)
    fig, axes = plt.subplots(
        1, len(epsilons), figsize=(12, 4.5), constrained_layout=True, sharey=True
    )
    for ax, eps in zip(np.atleast_1d(axes), epsilons, strict=True):
        for method in ("importance", "metropolis", "gflownet", "gflownet_reweighted"):
            for mode, ls, fill in (("reuse", "-", True), ("fresh", "--", False)):
                r = s[(s.epsilon == eps) & (s.method == method) & (s["mode"] == mode)]
                if r.empty:
                    continue
                r = r.sort_values("loss_evaluations")
                style = _style(method)
                style["label"] = style["label"] + (" (fresh)" if mode == "fresh" else "")
                style["markerfacecolor"] = style["color"] if fill else "white"
                ax.plot(r.loss_evaluations, r.error, linestyle=ls, **style)
        if exact_cost:
            ax.axvline(exact_cost, color="0.4", linestyle=":", linewidth=0.9)
            ax.annotate(
                "exact enumeration",
                (exact_cost, ax.get_ylim()[1]),
                fontsize=7,
                rotation=90,
                va="top",
                ha="right",
                color="0.35",
            )
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="cumulative head-loss queries (6 heads)",
            title=f"eps = {eps:g}",
        )
        _plain_log_x(ax)
    axes[0].set_ylabel("per-review gradient error, heads 1-5")
    _percent(axes[0])
    axes[-1].legend(fontsize=7, loc="lower left")
    fig.suptitle("Large IMDB benchmark: low / medium / high tiers, plus matched IS and Metropolis")
    return fig


def imdb_heads(
    df: pd.DataFrame,
    tier: str = "high",
    epsilon: float = 0.5,
    metric: str = "per_review_relative_error",
) -> Figure:
    """Error at every head: reuse (solid) against fresh (dashed), median and seed range."""
    sel = df[(df.tier == tier) & np.isclose(df.epsilon, epsilon)]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for method in ("importance", "metropolis", "gflownet", "gflownet_reweighted"):
        for mode, ls in (("reuse", "-"), ("fresh", "--")):
            r = sel[(sel.method == method) & (sel["mode"] == mode)]
            if r.empty:
                continue
            g = r.groupby("head")[metric]
            style = _style(method)
            style["label"] = style["label"] + (" (fresh)" if mode == "fresh" else "")
            ax.plot(g.median().index, g.median(), linestyle=ls, **style)
            if mode == "reuse":
                ax.fill_between(
                    g.median().index, g.min(), g.max(), color=style["color"], alpha=0.12
                )
    ax.set(yscale="log", xlabel="head along the predictor path", ylabel=metric.replace("_", " "))
    _percent(ax)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"{tier} tier, eps = {epsilon:g}: reuse (solid, seed range) vs fresh (dashed)")
    return fig


def imdb_tv_vs_error(df: pd.DataFrame) -> Figure:
    """Exact policy TV against gradient error for both GFlowNets, every seed/head/tier/mode."""
    sel = df[df.method.isin(["gflownet", "gflownet_reweighted"]) & (df["head"] >= 1)]
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for method in ("gflownet", "gflownet_reweighted"):
        r = sel[sel.method == method]
        ax.plot(
            r.policy_tv,
            r.per_review_relative_error,
            linestyle="none",
            alpha=0.5,
            markersize=4,
            **_style(method),
        )
    _plain_log_x(ax)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="policy total variation to the exact target",
        ylabel="per-review gradient error",
    )
    _percent(ax)
    ax.legend()
    ax.set_title("Same policy, different estimators: TV alone does not give good gradients")
    return fig


def imdb_gradient_norms(
    root: Path, tier: str = "high", epsilon: float = 0.5, head: int = 0
) -> Figure:
    """Exact robust gradient norm of every review, sorted, against the averaged gradient's norm.

    A handful of reviews whose prediction the substitutions can flip carry almost all of the
    gradient; every error measure on this benchmark is dominated by them."""
    ref = np.load(root / IMDB_LARGE / tier / f"eps{epsilon}" / "reference.npz")
    g = ref["gradients"][head]  # (reviews, features)
    norms = np.sort(np.linalg.norm(g, axis=1))[::-1]
    share = np.cumsum(norms**2) / np.sum(norms**2)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.bar(np.arange(len(norms)), norms, width=0.8, color="#2a78d6", label="one review")
    ax.axhline(
        np.linalg.norm(g.mean(axis=0)),
        color="#eb6834",
        linewidth=1.6,
        label="norm of the averaged gradient",
    )
    ax.axhline(
        np.sqrt(np.mean(norms**2)),
        color="0.3",
        linewidth=1,
        linestyle=":",
        label="root-mean-square review norm",
    )
    ax.set(yscale="log", xlabel="reviews, sorted by gradient norm", ylabel="gradient norm")
    ax.grid(axis="x", visible=False)
    ax.legend()
    ax.set_title(
        f"{tier}, eps={epsilon:g}, head {head}: the top two reviews carry "
        f"{100 * share[1]:.0f}% of the squared norm"
    )
    return fig
