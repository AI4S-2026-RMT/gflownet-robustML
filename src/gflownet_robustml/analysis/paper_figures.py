"""The Section 6.1 figures and table of the paper, from the four final sweeps.

    uv run python -m gflownet_robustml.analysis.paper_figures \\
        <study> <scaling> <sequence_study> <robust_study> reports/figures

Give the dated sweep folders: a parent folder would mix in older runs. Cost is model evaluations
with gradient weight 3; see the report command for the sensitivity check.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gflownet_robustml.analysis.aggregate import COSTS, Curve, aggregate
from gflownet_robustml.analysis.load import load_metrics
from gflownet_robustml.analysis.plots import (
    METHOD_COLORS,
    plot_cost_vs_error,
    plot_error_along_path,
    plot_error_vs_cost,
    plot_gap_vs_cost,
)
from gflownet_robustml.analysis.sequence import aggregate_sequence
from gflownet_robustml.analysis.training import aggregate_training

# The budget the sampler settings were tuned at (the other one is 2**18).
BUDGET = 2**20

NAMES = {
    "exact_independent": "Exact coordinatewise",
    "importance": "Importance sampling",
    "mcmc_individual": "MCMC, single bit",
    "mcmc_joint": "MCMC, joint",
    "gflownet": "GFlowNet",
    "gflownet_reweighted": "GFlowNet, reweighted",
}


def error_at_budget(curve: Curve) -> tuple[float, float, float]:
    """(median, low, high) at the checkpoint closest to `BUDGET` in ratio."""
    k = int(np.argmin(np.abs(np.log(curve.model_evaluations / BUDGET))))
    return float(curve.error[k]), float(curve.error_low[k]), float(curve.error_high[k])


def plot_scaling(curves: Sequence[Curve], path: Path) -> None:
    """Error at `BUDGET` against ``d`` at ``gamma = 0``, one panel per ``tau``."""
    separable = [c for c in curves if c.gamma == 0]
    taus = sorted({c.tau for c in separable})
    fig, axes = plt.subplots(1, len(taus), figsize=(3.4 * len(taus), 3.0), sharey=True,
                             squeeze=False)  # fmt: skip
    for ax, tau in zip(axes[0], taus, strict=True):
        for method, name in NAMES.items():
            line = sorted(
                (c for c in separable if c.tau == tau and c.method == method), key=lambda c: c.d
            )
            if not line:
                continue
            d = [c.d for c in line]
            error, low, high = np.array([error_at_budget(c) for c in line]).T
            ax.plot(d, error, "o-", ms=3, color=METHOD_COLORS[method], label=name)
            ax.fill_between(d, low, high, color=METHOD_COLORS[method], alpha=0.18)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({c.d for c in separable}), sorted({c.d for c in separable}))
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.set_title(rf"$\tau={tau:g}$", fontsize=10)
        ax.set_xlabel("number of measurements d")
    axes[0][0].set_ylabel("relative error")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path)
    plt.close(fig)


def error_table(curves: Sequence[Curve]) -> str:
    """LaTeX tabular: per method and ``d``, the error at `BUDGET`, median over (gamma, tau)."""
    ds = sorted({c.d for c in curves})
    lines = [
        r"\begin{tabular}{l" + "r" * len(ds) + "}",
        r"\toprule",
        "Method & " + " & ".join(f"$d={d}$" for d in ds) + r" \\",
        r"\midrule",
    ]
    for method, name in NAMES.items():
        cells = []
        for d in ds:
            errors = [error_at_budget(c)[0] for c in curves if (c.d, c.method) == (d, method)]
            cells.append(f"{100 * np.median(errors):.2g}\\%" if errors else "--")
        mark = r"$^\dagger$" if method == "exact_independent" else ""
        lines.append(f"{name}{mark} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"% dagger: gamma = 0 settings only", ""]
    return "\n".join(lines)


def build(study: Path, scaling: Path, sequence: Path, training: Path, out: Path) -> list[Path]:
    """Write every figure and the table into ``out``; returns the files written."""
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def new(name: str) -> Path:
        written.append(out / name)
        return written[-1]

    rows = load_metrics(study)
    curves = aggregate(rows)
    for d in sorted({c.d for c in curves}):
        for cost in COSTS:
            plot_error_vs_cost(curves, d, cost, new(f"e1_error_vs_{cost}_d{d}.pdf"))

    large = aggregate(load_metrics(scaling))
    plot_scaling(curves + large, new("e2_error_vs_d.pdf"))
    new("table_error.tex").write_text(error_table(curves))

    arms = aggregate_sequence(load_metrics(sequence, "sequence.csv"))
    for d, step_length in sorted({(c.setting[0], c.setting[3]) for c in arms}):
        here = [c for c in arms if (c.setting[0], c.setting[3]) == (d, step_length)]
        stem = f"d{d}_step{step_length:g}"
        plot_cost_vs_error(here, d, step_length, new(f"e3_cost_vs_error_{stem}.pdf"))
        for budget in sorted({c.budget for c in here}):
            selected = [c for c in here if c.budget == budget]
            name = f"e3_error_along_path_{stem}{'_' + budget if budget else ''}.pdf"
            plot_error_along_path(selected, d, step_length, new(name))

    points = aggregate_training(load_metrics(training, "training.csv"))
    for d in sorted({p.d for p in points}):
        plot_gap_vs_cost(points, d, new(f"e5_gap_vs_cost_d{d}.pdf"))
    return written


def main(argv: Sequence[str] | None = None) -> None:
    paths = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if len(paths) != 5:
        raise SystemExit("usage: paper_figures <study> <scaling> <sequence> <training> <out>")
    for path in build(*paths):
        print(path)


if __name__ == "__main__":
    main()
