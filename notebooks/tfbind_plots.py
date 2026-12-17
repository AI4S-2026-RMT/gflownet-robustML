"""Figures and tables for tfbind_results.ipynb. Only the saved CSVs are needed."""

from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image as InlineImage
from IPython.display import display
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, PercentFormatter
from PIL import Image

TIERS = ("low", "medium", "high")
DATASETS = {"TFBind8": 8, "TFBind10": 10}
ERRORS = {"Per-example error": "stacked", "Mean gradient error": "update_error"}
METHODS = {
    "is": ("#2a78d6", "o", "IS"),
    "mh": ("#1baf7a", "^", "Metropolis"),
    "weighted": ("#6250d6", "P", "Reweighted GFN"),
    "flow": ("#e87ba4", "D", "Equal-weight GFN"),
}
MODES = {
    "shared fresh": ("#bd6500", "s", "Shared, restarted"),
    "separate reuse": ("#627386", "v", "Separate, retained"),
    "shared reuse": (*METHODS["weighted"][:2], "Shared, retained"),
    "equal weight": METHODS["flow"],
    "IS": METHODS["is"],
    "Metropolis": METHODS["mh"],
}
NAMES = {key: label for key, (_, _, label) in (METHODS | MODES).items()}
NAMES.update(exact="Exact DRO", erm="ERM")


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


def load(folder: Path, tracking_folder: Path | None = None):
    """Read a curated directory or a complete six-job Hydra sweep."""

    def read(suffix, source=folder):
        frames = []
        for length in DATASETS.values():
            name = f"tfbind{length}{suffix}.csv"
            paths = list(source.rglob(name))
            if len(paths) != 1:
                raise ValueError(f"Expected one {name} under {source}, found {len(paths)}")
            frames.append(pd.read_csv(paths[0]).assign(length=length))
        return pd.concat(frames, ignore_index=True)

    fixed, tracking, training = (
        read("_fixed"),
        read("_tracking", tracking_folder or folder),
        read(""),
    )
    if (len(fixed), len(tracking), len(training)) != (96, 1944, 600):
        raise ValueError("Choose the full sweep. Quick runs cover only a subset of the study.")
    keys = ["length", "seed", "radius"]
    exact = training[training.method == "exact"].set_index(keys).robust_loss
    training = training.join(exact.rename("exact_loss"), on=keys, validate="many_to_one")
    training["gap"] = (training.robust_loss - training.exact_loss).abs()
    return fixed, tracking, training


def _line(ax, x, y, style, **kwargs):
    color, marker, label = style
    ax.plot(x, y, color=color, marker=marker, label=label, **kwargs)


def _panels(rows, title, styles):
    """Match axes within each row and use the same dataset columns throughout."""
    fig, axes = plt.subplots(
        rows, 2, figsize=(10, 2.2 * rows + 0.92), layout="constrained", sharey="row", dpi=95
    )
    fig.suptitle(title, fontsize=13)
    for ax, name in zip(axes[0], DATASETS, strict=True):
        ax.set_title(name, fontsize=11, fontweight="bold")
    handles = [Line2D([], [], color=c, marker=m, label=label) for c, m, label in styles.values()]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=3 if len(handles) == 6 else 4,
        fontsize=9,
        columnspacing=1.6,
    )
    return axes


def _show():
    """Store the charts as indexed PNGs so the executed notebook fits the 500 KB limit."""
    with BytesIO() as buf:
        plt.savefig(buf, format="png", dpi=95)
        plt.close()
        chart = Image.open(buf).convert("RGB")
    with BytesIO() as png:
        palette = chart.quantize(colors=48, method=Image.Quantize.MAXCOVERAGE)
        palette.save(png, format="PNG", optimize=True)
        display(InlineImage(data=png.getvalue()))


def _errors(ax, metric):
    if metric == "stacked":
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(bottom=0)


def _summary(frame):
    table = frame[["stacked", "update_error", "loss_queries", "seconds"]].copy()
    table["stacked"] = table.stacked.map("{:.2%}".format)
    table["update_error"] = table.update_error.map("{:.5f}".format)
    table["loss_queries"] = table.loss_queries.map("{:,.0f}".format)
    table["seconds"] = table.seconds.map("{:.4f}".format)
    table.columns = ["Per-example error", "Mean gradient error", "Loss queries", "Seconds"]
    return table.rename(index=NAMES).rename_axis(index=["Dataset", "Method"])


def fixed_head(data, cost):
    """Compare the same four budgets by queries or by elapsed time."""
    by_queries = cost == "loss_queries"
    unit = "Loss queries" if by_queries else "Seconds"
    axes = _panels(2, f"Fixed classifier · {unit}", METHODS)
    medians = data.groupby(["length", "method", "tier"]).median()
    for col, length in enumerate(DATASETS.values()):
        for row, (label, metric) in enumerate(ERRORS.items()):
            ax = axes[row, col]
            for method, style in METHODS.items():
                curve = medians.loc[(length, method)].sort_values("loss_queries")
                _line(ax, curve[cost], curve[metric], style)
            _errors(ax, metric)
            ax.set_xscale("log")
            if not col:
                ax.set_ylabel(label)
            if row:
                ax.set_xlabel(unit)
            if by_queries:
                count = data.loc[data.length == length, "exact_queries"].iloc[0]
                ax.axvline(count, ls=":", color="#536575")
                if row == 0:
                    ax.set_title(f"TFBind{length} · Exact at {count:,} queries")
            else:
                ax.set_xlim(medians.seconds.min() / 1.4, medians.seconds.max() * 1.4)
    _show()


def fixed_table(data):
    high = data[data.tier == "high"].groupby(["length", "method"]).median(numeric_only=True)
    return _summary(
        pd.concat({name: high.loc[n].loc[list(METHODS)] for name, n in DATASETS.items()})
    )


def tracking_summary(rows):
    """Average errors after step zero per seed. Charge the entire six-head trajectory."""
    keys = ["length", "speed", "tier", "mode"]
    groups = rows[rows.step > 0].groupby([*keys, "seed"])
    per_seed = (
        groups[["stacked", "update_error"]].mean().join(groups[["loss_queries", "seconds"]].max())
    )
    return per_seed.groupby(keys).median()


def moving_head(data):
    rows = data[(data.speed == "slow") & (data.tier == "medium")]
    curves = rows.groupby(["length", "mode", "step"]).stacked.median()
    axes = _panels(2, "Slow path · Medium budget", MODES)
    for col, length in enumerate(DATASETS.values()):
        for row, modes in enumerate(
            [
                ("shared fresh", "separate reuse", "shared reuse"),
                ("IS", "Metropolis", "shared reuse", "equal weight"),
            ]
        ):
            ax = axes[row, col]
            for mode in modes:
                curve = curves.loc[(length, mode)]
                _line(ax, curve.index, curve, MODES[mode])
            _errors(ax, "stacked")
            ax.set(xticks=range(6), xlabel="Classifier step" if row else "")
    axes[0, 0].set_ylabel("Sharing and reuse\nPer-example error")
    axes[1, 0].set_ylabel("Sampler comparison\nPer-example error")
    _show()
    summary = tracking_summary(rows)
    return _summary(
        pd.concat(
            {
                name: summary.loc[(n, "slow", "medium")].loc[list(MODES)]
                for name, n in DATASETS.items()
            }
        )
    )


SPEEDS = ("stationary", "slow", "fast")


def cost_to_target(data):
    summary = tracking_summary(data)
    axes = _panels(3, "Per-example error by budget", MODES)
    for col, length in enumerate(DATASETS.values()):
        for row, speed in enumerate(SPEEDS):
            ax = axes[row, col]
            grid = summary.loc[(length, speed)]
            for mode, style in MODES.items():
                curve = grid.xs(mode, level="mode").loc[list(TIERS)]
                _line(ax, curve.index, curve.stacked, style)
            ax.set_yscale("log")
            ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if not col:
                ax.set_ylabel(speed.capitalize())
            for target in (0.05, 0.1, 0.2):
                ax.axhline(target, color="#536575", ls=":", lw=0.8, zorder=0)
    _show()


def target_table(data, target):
    """Lowest qualifying query count at a measured tier, including all six steps."""
    rows = tracking_summary(data).reset_index().sort_values("loss_queries")
    hits = rows[rows.stacked <= target].drop_duplicates(["length", "mode", "speed"]).copy()
    hits["cost"] = [
        f"{q:,.0f} · {t:.3f} s" for q, t in zip(hits.loss_queries, hits.seconds, strict=True)
    ]
    grid = hits.pivot(index=["length", "mode"], columns="speed", values="cost")
    index = pd.MultiIndex.from_product([DATASETS.values(), MODES], names=["Dataset", "Method"])
    table = grid.reindex(index=index, columns=SPEEDS).fillna("—")
    table.columns = [speed.capitalize() for speed in SPEEDS]
    return table.rename(index={8: "TFBind8", 10: "TFBind10", **NAMES})


def tracking_steps(data, metric):
    """Keep each budget's six steps separate. All lines are medians over sampler seeds."""
    curves = data.groupby(["length", "speed", "mode", "tier", "step"])[metric].median()
    label = "Per-example error" if metric == "stacked" else "Mean gradient error"
    axes = _panels(3, label + " · Steps 0 to 5 within each budget", MODES)
    for col, length in enumerate(DATASETS.values()):
        for row, speed in enumerate(SPEEDS):
            ax = axes[row, col]
            for mode, style in MODES.items():
                group = curves.loc[(length, speed, mode)]
                for j, tier in enumerate(TIERS):
                    series = group.loc[tier]
                    _line(ax, series.index + 7 * j, series, style, markersize=3, lw=1.2)
            for boundary in (6, 13):
                ax.axvline(boundary, color="#8695a7", lw=0.8, ls=":")
            ax.set(yscale="log", xticks=[2.5, 9.5, 16.5], xticklabels=TIERS)
            if metric == "stacked":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not col:
                ax.set_ylabel(speed.capitalize())
    _show()


def radius_comparison(data):
    """Evaluate all exact heads at each fixed test radius, averaging over splits."""
    cols = [
        "mean_neighbors",
        "isolated",
        "balanced",
        "exact_test_r1",
        "exact_test_r2",
        "exact_test_r3",
    ]
    table = data[data.method == "exact"].groupby(["length", "radius"])[cols].mean()
    table = table.rename(index={8: "TFBind8", 10: "TFBind10"}, level="length")
    table.index.names = ["Dataset", "Train radius"]
    table.columns = ["Neighbors", "Isolated", "Balanced", "Test r=1", "Test r=2", "Test r=3"]
    losses = table.columns[-3:]

    def mark_best(column):
        best = column.groupby(level="Dataset").transform("min")
        return [
            "font-weight: bold; background-color: #d5f2e4; color: #124432" if win else ""
            for win in column == best
        ]

    return (
        table.style.set_uuid("radii")
        .format({"Neighbors": "{:.1f}", "Isolated": "{:.2%}", "Balanced": "{:.2%}"}, precision=4)
        .apply(mark_best, subset=losses)
    )


def trained_heads(data, radius):
    rows = data[data.radius == radius]
    means = rows.groupby(["length", "method", "tier"]).mean()
    axes = _panels(3, f"Training and evaluation · Radius {radius}", METHODS)
    for col, length in enumerate(DATASETS.values()):
        for row, (label, metric) in enumerate([*ERRORS.items(), ("Absolute test loss gap", "gap")]):
            ax = axes[row, col]
            for method, style in METHODS.items():
                curve = means.loc[(length, method)].loc[list(TIERS)]
                _line(ax, curve.index, curve[metric], style, ls="--" if method == "flow" else "-")
            if metric == "gap":
                ax.set(yscale="log", xlabel="Budget")
            else:
                _errors(ax, metric)
            if not col:
                ax.set_ylabel(label)
    _show()


def predictions(data, radius, budget="high"):
    rows = data[(data.radius == radius) & data.tier.isin(["base", budget])]
    means = rows.groupby(["length", "method"]).mean(numeric_only=True)
    table = pd.concat(
        {name: means.loc[n].loc[["erm", "exact", *METHODS]] for name, n in DATASETS.items()}
    )
    table = table[
        ["robust_loss", "gap", "balanced", "preserved", "changed", "disagreement", "seconds"]
    ]
    for col in ["balanced", "preserved", "changed", "disagreement"]:
        table[col] = table[col].map("{:.2%}".format)
    table.columns = [
        "Robust loss",
        "Loss gap",
        "Balanced",
        "Preserved",
        "Changed",
        "Disagree",
        "Seconds",
    ]
    return (
        table.rename(index=NAMES)
        .rename_axis(index=["Dataset", "Method"])
        .round({"Robust loss": 6, "Loss gap": 6, "Seconds": 2})
    )


def gradient_wins(data):
    """Count the high-budget splits won by each sampler at the same query cost."""
    methods = ["is", "mh", "weighted"]
    high = data[(data.tier == "high") & data.method.isin(methods)]
    errors = high.pivot(index=["length", "radius", "seed"], columns="method", values="stacked")
    wins = errors.eq(errors.min(axis=1), axis=0).groupby(["length", "radius"]).sum()
    wins = wins.rename(index={8: "TFBind8", 10: "TFBind10"}, level="length")
    return (
        wins[methods].rename(columns=NAMES).rename_axis(index=["Dataset", "Radius"], columns=None)
    )
