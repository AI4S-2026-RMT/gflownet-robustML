"""Loaders and figures for ``results.ipynb``: Section 6.1 (v2 rerun) and the large IMDB benchmark.

Everything here reads saved outputs; nothing trains or samples. Figures show medians over seeds
(and, where stated, over grid cases) with the observed min-max range shaded. The ranges are
seed ranges, not confidence intervals.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

SECTION61 = Path("outputs/section61-v2")
IMDB_LARGE = Path("outputs/imdb-large")

# One fixed colour per method (validated categorical palette, light mode), with a marker as
# secondary encoding. IMDB's Metropolis shares the single-site MCMC slot.
STYLE = {
    "importance": ("#2a78d6", "o", "Uniform IS"),
    "exact_independent": ("#eb6834", "s", "Exact independent"),
    "mcmc_individual": ("#1baf7a", "^", "MCMC, single bit"),
    "mcmc_joint": ("#eda100", "v", "MCMC, joint"),
    "metropolis": ("#1baf7a", "^", "Metropolis"),
    "gflownet": ("#e87ba4", "D", "GFlowNet (paper)"),
    "gflownet_reweighted": ("#6250d6", "P", "GFlowNet, reweighted"),
}
STATEFUL = ("gflownet", "gflownet_reweighted", "mcmc_individual", "mcmc_joint")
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


# ----------------------------------------------------------------------------- Section 6.1


def load_fixed(root: Path) -> pd.DataFrame:
    """Every fixed-predictor checkpoint (grid d=8,12,16 plus the d=32,64 scaling control)."""
    frames = [
        pd.read_csv(root / SECTION61 / sub / "all_metrics.csv")
        for sub in ("analysis", "scaling-analysis")
    ]
    return pd.concat(frames, ignore_index=True)


def load_budget(root: Path) -> pd.DataFrame:
    """The matched-budget check: IS and MCMC with larger S (method = directory name)."""
    frames = []
    for path in sorted((root / SECTION61 / "mcmc-budget").glob("seed*/*/metrics.csv")):
        frame = pd.read_csv(path)
        frame["method"] = path.parent.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _curve_points(rows: pd.DataFrame, method: str) -> pd.DataFrame:
    """Stateful methods: S=2048 estimates after each adaptation budget; others: S sweep."""
    if method in STATEFUL:
        rows = rows[rows.samples == 2048]
    return rows


def fixed_case(
    data: pd.DataFrame, d: int, gamma: float, tau: float, metric: str = "averaged_error"
) -> Figure:
    """Error against loss evaluations and against seconds for one grid cell."""
    cell = data[(data.d == d) & np.isclose(data.gamma, gamma) & np.isclose(data.tau, tau)]
    if cell.empty:
        raise ValueError(f"no runs for d={d}, gamma={gamma}, tau={tau}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True, sharey=True)
    for method in STYLE:
        points = _curve_points(cell[cell.method == method], method)
        if points.empty:
            continue
        g = points.groupby(["updates", "samples"])
        summary = (
            g[["loss_evaluations", "seconds"]]
            .median()
            .join(g[metric].agg(["median", "min", "max"]))
        )
        for ax, cost in zip(axes, ("loss_evaluations", "seconds"), strict=True):
            s = summary[summary[cost] > 0].sort_values(cost)
            ax.plot(s[cost], s["median"], **_style(method))
            ax.fill_between(s[cost], s["min"], s["max"], color=STYLE[method][0], alpha=0.12)
            ax.set(xscale="log", yscale="log", xlabel=cost.replace("_", " "))
    axes[0].set_ylabel(metric.replace("_", " "))
    _percent(axes[0])
    axes[1].legend(loc="upper right")
    fig.suptitle(f"d={d}, gamma={gamma}, tau={tau}: median and seed range")
    return fig


def endpoints(data: pd.DataFrame, metric: str = "averaged_error") -> pd.DataFrame:
    """Each method's largest checkpoint, median over seeds, one row per grid cell."""
    rows = []
    for (d, gamma, tau, method), cell in data.groupby(["d", "gamma", "tau", "method"]):
        last = cell[(cell.updates == cell.updates.max())]
        last = last[last.samples == last.samples.max()]
        rows.append(
            {
                "d": d,
                "gamma": gamma,
                "tau": tau,
                "method": method,
                metric: last[metric].median(),
                "loss_evaluations": last.loss_evaluations.median(),
            }
        )
    return pd.DataFrame(rows)


def endpoint_cases(data: pd.DataFrame, d: int = 16, metric: str = "averaged_error") -> Figure:
    """Endpoint error in every (gamma, tau) cell at one d: where does each method win?"""
    table = endpoints(data[data.d == d], metric)
    cases = sorted({(g, t) for g, t in zip(table.gamma, table.tau, strict=True)})
    fig, ax = plt.subplots(figsize=(11, 3.8), constrained_layout=True)
    offsets = np.linspace(-0.3, 0.3, len(STYLE) - 1)
    present = [m for m in STYLE if m in set(table.method)]
    for off, method in zip(offsets, present, strict=False):
        sel = table[table.method == method].set_index(["gamma", "tau"])
        x = [i + off for i, c in enumerate(cases) if c in sel.index]
        y = [sel.loc[c, metric] for c in cases if c in sel.index]
        ax.plot(x, y, linestyle="none", markersize=7, **_style(method))
    ax.set_xticks(range(len(cases)), [f"g={g:g}\nt={t:g}" for g, t in cases], fontsize=8)
    for i in range(1, len(cases)):
        ax.axvline(i - 0.5, color="0.85", linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.set(yscale="log", ylabel=f"endpoint {metric.replace('_', ' ')}")
    _percent(ax)
    ax.legend(ncol=3, loc="upper left")
    ax.set_title(f"d={d}: endpoint error per grid cell (median over 3 seeds; lower is better)")
    return fig


def matched_budget(fixed: pd.DataFrame, budget: pd.DataFrame, d: int = 16) -> Figure:
    """Median over all grid cells and seeds (as in ``docs/results_6_1.md``) against loss
    evaluations. GFlowNets: S=2048 after each training budget. MCMC: 64 adaptation
    transitions, then more draws, extended by the matched-budget check. IS: S sweep."""
    rows = pd.concat([fixed[fixed.d == d], budget[budget.d == d]])
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    for method in (
        "importance",
        "mcmc_individual",
        "mcmc_joint",
        "gflownet",
        "gflownet_reweighted",
    ):
        r = rows[rows.method == method]
        r = r[r.updates == 64] if method.startswith("mcmc") else _curve_points(r, method)
        s = r.groupby(["updates", "samples"])[["loss_evaluations", "averaged_error"]].median()
        s = s[s.loss_evaluations > 0].sort_values("loss_evaluations")
        ax.plot(s.loss_evaluations, s.averaged_error, **_style(method))
    ax.set(xscale="log", yscale="log", xlabel="loss evaluations", ylabel="averaged error")
    _percent(ax)
    ax.legend()
    ax.set_title(f"d={d}: median over every grid cell and seed")
    return fig


def scaling(fixed: pd.DataFrame) -> Figure:
    """Separable control (gamma=0, tau=0.5): endpoint error against d up to 64."""
    sel = fixed[np.isclose(fixed.gamma, 0) & np.isclose(fixed.tau, 0.5)]
    table = endpoints(sel)
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    for method in STYLE:
        t = table[table.method == method].sort_values("d")
        if not t.empty:
            ax.plot(t.d, t.averaged_error, **_style(method))
    ax.set(yscale="log", xscale="log", xlabel="d", ylabel="endpoint averaged error")
    _plain_log_x(ax)
    ax.set_xticks([8, 12, 16, 32, 64], ["8", "12", "16", "32", "64"])
    _percent(ax)
    ax.legend()
    ax.set_title("gamma=0, tau=0.5 (exact by coordinatewise sums)")
    return fig


def load_sequence(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-target sequence metrics and the paired final-target reuse/fresh table."""
    base = root / SECTION61
    return (
        pd.read_csv(base / "sequence" / "metrics.csv"),
        pd.read_csv(base / "analysis" / "sequence_paired_final.csv"),
    )


def sequence_path(
    seq: pd.DataFrame,
    d: int = 16,
    step_size: float = 0.5,
    level: int = 1,
    metric: str = "per_observation_error",
) -> Figure:
    """Error along the predictor path; reuse solid, fresh dashed. ``level`` 0/1/2 picks each
    method's small/medium/large per-target budget."""
    sel = seq[(seq.d == d) & np.isclose(seq.step_size, step_size)]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for method in STYLE:
        rows = sel[sel.method == method]
        if rows.empty:
            continue
        budgets = sorted(rows.budget.unique())
        budget = budgets[min(level, len(budgets) - 1)]
        rows = rows[rows.budget == budget]
        for mode, ls in (("reuse", "-"), ("fresh", "--")):
            r = rows[rows["mode"] == mode]
            if r.empty or (method == "importance" and mode == "reuse"):
                continue
            m = r.groupby("target")[metric].median()
            style = _style(method)
            if method == "importance":
                style["label"] = "Uniform IS (stateless)"
            elif mode == "reuse":
                style["label"] = f"{style['label']} ({budget}/target)"
            else:
                style["label"] = None
            ax.plot(m.index, m.values, linestyle=ls, **style)
    ax.set(yscale="log", xlabel="target along the predictor path", ylabel=metric.replace("_", " "))
    _percent(ax)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"d={d}, step size {step_size}: reuse (solid) vs fresh (dashed), median")
    return fig


def reuse_ratios(paired: pd.DataFrame) -> Figure:
    """Final-target absolute error, reuse / fresh, for every paired path (below 1: reuse wins)."""
    paired = paired.assign(
        ratio=paired.reuse_absolute_averaged_error / paired.fresh_absolute_averaged_error
    )
    groups = [(m, b) for m in STATEFUL for b in sorted(paired[paired.method == m].budget.unique())]
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, (m, b) in enumerate(groups):
        r = paired[(paired.method == m) & (paired.budget == b)].ratio
        ax.plot(
            i + rng.uniform(-0.15, 0.15, len(r)),
            r,
            linestyle="none",
            alpha=0.75,
            **{
                **_style(m),
                "label": STYLE[m][2] if b == min(paired[paired.method == m].budget) else None,
            },
        )
        ax.plot([i - 0.25, i + 0.25], [r.median()] * 2, color="0.2", linewidth=1.2)
    ax.axhline(1, color="0.4", linewidth=0.8, linestyle=":")
    ax.set_xticks(range(len(groups)), [str(b) for _, b in groups], fontsize=8)
    ax.set(
        yscale="log",
        xlabel="per-target budget (updates or transitions)",
        ylabel="reuse / fresh error",
    )
    fig.legend(ncol=4, loc="outside lower center")
    ax.set_title("Final-target absolute error, paired by path (bar = median; below 1: reuse wins)")
    return fig


def training(root: Path) -> Figure:
    """Robust and clean test loss of trained predictors minus the exact-gradient control."""
    paired = pd.read_csv(root / SECTION61 / "analysis" / "training_paired_final.csv")
    order = [
        "erm",
        "importance_512",
        "importance_8192",
        "exact_independent",
        "mcmc_individual",
        "mcmc_joint",
        "gflownet_100",
        "gflownet_500",
        "gflownet_reweighted_100",
        "gflownet_reweighted_500",
    ]
    order = [m for m in order if m in set(paired.method)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True, sharey=True)
    rng = np.random.default_rng(0)
    for ax, metric, title in zip(
        axes,
        ("test_objective_minus_enumeration", "clean_test_loss_minus_enumeration"),
        ("robust test objective", "clean test loss"),
        strict=True,
    ):
        for i, m in enumerate(order):
            base = next((k for k in sorted(STYLE, key=len, reverse=True) if m.startswith(k)), None)
            color = STYLE[base][0] if base else "0.45"
            v = paired[paired.method == m][metric]
            ax.plot(
                v, i + rng.uniform(-0.15, 0.15, len(v)), "o", color=color, alpha=0.7, markersize=4
            )
            ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color="0.2", linewidth=1.2)
        ax.axvline(0, color="0.4", linewidth=0.8, linestyle=":")
        ax.set_xscale("symlog", linthresh=1e-4)
        ax.set(xlabel=f"{title} minus control (loss units)")
    axes[0].set_yticks(range(len(order)), order, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Trained predictors after 30 steps, every instance and seed (bar = median)")
    return fig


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
