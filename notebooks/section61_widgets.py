"""Optional Jupyter controls for Section 6.1; reported data are always read-only.

Install the notebook dependency group. This module is notebook presentation code;
new toy experiments call the same Hydra runner as the recorded benchmark.
"""

from __future__ import annotations

import csv
import html
import json
import logging
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import ipywidgets as w
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display

LABELS = {
    "importance": "Importance sampling",
    "exact_independent": "Exact independent",
    "mcmc_individual": "Single-bit MCMC",
    "mcmc_joint": "Joint MCMC",
    "gflownet": "GFlowNet",
    "enumeration": "Exact-gradient control",
    "erm": "Clean ERM",
    "importance_512": "IS · 512 samples",
    "importance_8192": "IS · 8192 samples",
    "gflownet_100": "GFlowNet · 100 updates",
    "gflownet_500": "GFlowNet · 500 updates",
}
COLORS = {name: f"C{i}" for i, name in enumerate(LABELS)}


@dataclass
class Panel:
    widget: Any
    controls: dict[str, Any]
    state: dict[str, Any] = field(default_factory=dict)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing study data: {path}. See docs/experiments_6_1.md.")
    with path.open() as handle:
        return list(csv.DictReader(handle))


def table(headers: list[str], rows: list[list[Any]]) -> None:
    def td(value: Any, tag: str = "td") -> str:
        return f'<{tag} style="padding:6px 14px;text-align:right">{html.escape(str(value))}</{tag}>'

    display(
        HTML(
            "<table><tr>"
            + "".join(td(h, "th") for h in headers)
            + "</tr>"
            + "".join("<tr>" + "".join(td(v) for v in row) + "</tr>" for row in rows)
            + "</table>"
        )
    )


def dropdown(description: str, options: Any, value: Any) -> Any:
    return w.Dropdown(
        description=description,
        options=options,
        value=value,
        style={"description_width": "initial"},
        layout=w.Layout(width="270px"),
    )


def finish(panel: Panel, fig: Any) -> None:
    panel.state["figure"] = fig
    display(fig)
    plt.close(fig)


def curve(
    ax: Any,
    rows: list[dict[str, Any]],
    x: str,
    y: str,
    *,
    label: str,
    color: str,
    group: tuple[str, ...],
    relative: bool = False,
    linestyle: str = "-",
    logx: bool = False,
) -> None:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group)].append(row)
    points = []
    for records in groups.values():
        a = np.array([float(r[x]) for r in records])
        b = np.array([float(r[y]) for r in records]) * (100 if relative else 1)
        if np.isfinite(b).all() and (not logx or np.median(a) > 0):
            points.append((float(np.median(a)), float(np.median(b)), b.min(), b.max()))
    if points:
        points.sort()
        xx, yy, lo, hi = np.array(points).T
        ax.plot(xx, yy, "o", linestyle=linestyle, color=color, label=label, markersize=4)
        ax.fill_between(xx, lo, hi, color=color, alpha=0.10)
    if logx:
        ax.set_xscale("log")
    ax.grid(alpha=0.2)


def fixed_panel(root: Path) -> Panel:
    data = read_csv(root / "outputs/section61/analysis/all_metrics.csv")
    data += read_csv(root / "outputs/section61/scaling-analysis/all_metrics.csv")
    controls = {
        "d": dropdown("Dimension d", [8, 12, 16, 32, 64], 16),
        "gamma": dropdown("Interaction gamma", [0, 0.5, 1, 2], 1),
        "tau": dropdown("Temperature tau", [0.1, 0.5, 1], 0.5),
        "seed": dropdown(
            "Seeds", [("Median + seed range", "all"), ("0", "0"), ("1", "1"), ("2", "2")], "all"
        ),
        "samples": dropdown("MCMC / GFN samples", [128, 512, 2048], 2048),
        "metric": dropdown(
            "Error",
            [
                ("Averaged gradient", "averaged_error"),
                ("Stacked gradients", "per_observation_error"),
            ],
            "averaged_error",
        ),
        "gfn_budget": dropdown("GFN updates ≤", [0, 300, 1000, 3000, 10000], 10000),
        "mcmc_budget": dropdown("MCMC transitions ≤", [0, 16, 64, 256, 1024, 2048], 2048),
    }
    panel = Panel(None, controls)

    def dimensions(change: Any) -> None:
        large = change["new"] > 16
        if large:
            controls["gamma"].value, controls["tau"].value = 0, 0.5
            if controls["samples"].value == 128:
                controls["samples"].value = 512
        controls["gamma"].disabled = controls["tau"].disabled = large
        controls["samples"].options = [512, 2048] if large else [128, 512, 2048]

    controls["d"].observe(dimensions, names="value")

    def render(
        d: int,
        gamma: float,
        tau: float,
        seed: str,
        samples: int,
        metric: str,
        gfn_budget: int,
        mcmc_budget: int,
    ) -> None:
        subset = [
            r
            for r in data
            if int(r["d"]) == d
            and float(r["gamma"]) == gamma
            and float(r["tau"]) == tau
            and (seed == "all" or r["seed"] == seed)
        ]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
        endpoints = []
        for method in [
            "exact_independent",
            "importance",
            "mcmc_individual",
            "mcmc_joint",
            "gflownet",
        ]:
            rows = [r for r in subset if r["method"] == method]
            if method in ("gflownet", "mcmc_individual", "mcmc_joint"):
                cap = gfn_budget if method == "gflownet" else mcmc_budget
                rows = [
                    r for r in rows if int(r["samples"]) == samples and int(r["updates"]) <= cap
                ]
            if not rows:
                continue
            for ax, cost in zip(axes, ["loss_evaluations", "seconds"], strict=True):
                curve(
                    ax,
                    rows,
                    cost,
                    metric,
                    label=LABELS[method],
                    color=COLORS[method],
                    group=("updates", "samples"),
                    relative=True,
                    logx=True,
                )
                ax.set(
                    xlabel="Loss evaluations" if cost == "loss_evaluations" else "Seconds",
                    yscale="log",
                )
            endpoint = max((int(r["updates"]), int(r["samples"])) for r in rows)
            final = [r for r in rows if (int(r["updates"]), int(r["samples"])) == endpoint]

            def med(key: str, records: list = final) -> float:
                return float(np.median([float(r[key]) for r in records]))

            endpoints.append(
                [
                    LABELS[method],
                    *endpoint,
                    f"{100 * med(metric):.2f}%",
                    f"{med('loss_evaluations'):,.0f}",
                    f"{med('gradient_evaluations'):,.0f}",
                    f"{med('seconds'):.3f}",
                ]
            )
        axes[0].set_ylabel("Relative gradient error (%)")
        axes[1].legend(fontsize=8)
        fig.suptitle(f"Recorded runs · d={d}, gamma={gamma}, tau={tau}")
        finish(panel, fig)
        table(
            ["Selected endpoint", "Updates", "S", "Error", "Loss queries", "Gradients", "Seconds"],
            endpoints,
        )
        print("Shading shows seed ranges. Endpoints have different costs.")
        print("IS / exact curves vary sample size. Budget controls filter saved runs.")
        if d > 16:
            print("Large-d control: gamma=0 only, with an exact analytical reference.")

    output = w.interactive_output(render, controls)
    panel.widget = w.VBox(
        [
            w.GridBox(
                list(controls.values()), layout=w.Layout(grid_template_columns="repeat(3, 290px)")
            ),
            output,
        ]
    )
    return panel


@lru_cache(maxsize=128)
def gradients(path: str) -> np.ndarray:
    with np.load(path) as archive:
        return archive["gradients"]


def sequence_panel(root: Path) -> Panel:
    source = root / "outputs/section61/sequence"
    data = read_csv(source / "metrics.csv")
    controls = {
        "d": dropdown("Dimension", [8, 16], 16),
        "eta": dropdown("Predictor step size", [0.5, 5], 0.5),
        "method": dropdown(
            "Sampler",
            [(LABELS[m], m) for m in ["gflownet", "mcmc_individual", "mcmc_joint", "importance"]],
            "gflownet",
        ),
        "budget": dropdown("Updates / target", [100, 500, 2000], 2000),
        "metric": dropdown(
            "Error",
            [
                ("Absolute averaged error", "absolute"),
                ("Relative averaged error (%)", "averaged_error"),
                ("Relative stacked error (%)", "per_observation_error"),
            ],
            "absolute",
        ),
    }
    panel = Panel(None, controls)

    def budgets(change: Any) -> None:
        choices = {"gflownet": [100, 500, 2000], "importance": [0]}.get(
            change["new"], [16, 128, 512]
        )
        controls["budget"].options = choices
        controls["budget"].value = choices[-1]

    controls["method"].observe(budgets, names="value")

    def render(d: int, eta: float, method: str, budget: int, metric: str) -> None:
        rows = [
            dict(r)
            for r in data
            if int(r["d"]) == d
            and float(r["step_size"]) == eta
            and r["method"] == method
            and int(r["budget"]) == budget
        ]
        if not rows:
            return
        norms = []
        for row in rows:
            key = f"s{row['seed']}_d{d}_g{row['gamma']}_t{row['tau']}_eta{row['step_size']}"
            exact = gradients(str(source / f"path_{key}.npz"))[int(row["target"])].mean(axis=0)
            estimate = gradients(
                str(source / f"estimates_{key}_{method}_{budget}_{row['mode']}.npz")
            )[int(row["target"])].mean(axis=0)
            row["absolute"] = float(np.linalg.norm(estimate - exact))
            if row["target"] == "5":
                norms.append(np.linalg.norm(exact))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
        for mode, color in [("fresh", "C0"), ("reuse", "C1")]:
            selected = [r for r in rows if r["mode"] == mode]
            for ax, x in zip(axes, ["target", "loss_evaluations"], strict=True):
                curve(
                    ax,
                    selected,
                    x,
                    metric,
                    label=mode,
                    color=color,
                    group=("target",),
                    relative=metric != "absolute",
                    logx=x != "target",
                )
                ax.set(
                    yscale="log",
                    xlabel="Predictor target" if x == "target" else "Cumulative loss queries",
                )
        axes[0].set_ylabel(
            "Absolute gradient error" if metric == "absolute" else "Relative error (%)"
        )
        axes[1].legend()
        fig.suptitle(f"{LABELS[method]} · {budget} updates per target · d={d}, step={eta}")
        finish(panel, fig)
        print(f"Median exact average-gradient norm at final target: {np.median(norms):.4g}")
        print("Both modes receive the same path and per-target budget. First-target results agree.")
        print("Near stationarity, use absolute error when the reference norm is tiny.")

    output = w.interactive_output(render, controls)
    panel.widget = w.VBox(
        [
            w.HBox([controls["d"], controls["eta"]]),
            w.HBox([controls["method"], controls["budget"], controls["metric"]]),
            output,
        ]
    )
    return panel


def training_panel(root: Path) -> Panel:
    data = read_csv(root / "outputs/section61/training/metrics.csv")
    names = sorted({r["method"] for r in data})
    controls = {
        "d": dropdown("Dimension", [8, 12], 12),
        "gamma": dropdown("Interaction gamma", [0, 1], 1),
        "metric": dropdown(
            "Outcome",
            [
                ("Robust test objective", "test_objective"),
                ("Clean test loss", "clean_test_loss"),
                ("Robust training objective", "train_objective"),
                ("Projected-gradient norm", "projected_gradient_norm"),
            ],
            "test_objective",
        ),
        "methods": w.SelectMultiple(
            options=[(LABELS[m], m) for m in names],
            value=tuple(names),
            description="Methods",
            rows=9,
            layout=w.Layout(width="350px"),
        ),
    }
    panel = Panel(None, controls)

    def render(d: int, gamma: float, metric: str, methods: tuple[str, ...]) -> None:
        rows = [r for r in data if int(r["d"]) == d and float(r["gamma"]) == gamma]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
        final = [r for r in rows if r["step"] == "30"]
        exact = {r["seed"]: float(r[metric]) for r in final if r["method"] == "enumeration"}
        summary, gaps, labels = [], [], []
        for method in methods:
            selected = [r for r in rows if r["method"] == method]
            if not selected:
                continue
            curve(
                axes[0],
                selected,
                "step",
                metric,
                label=LABELS[method],
                color=COLORS[method],
                group=("step",),
            )
            endpoint = [r for r in final if r["method"] == method]
            gaps.append(float(np.median([float(r[metric]) - exact[r["seed"]] for r in endpoint])))
            labels.append(LABELS[method])
            summary.append(
                [
                    LABELS[method],
                    f"{np.median([float(r[metric]) for r in endpoint]):.6f}",
                    f"{gaps[-1]:+.6f}",
                    f"{np.median([float(r['loss_evaluations']) for r in endpoint]):,.0f}",
                    f"{np.median([float(r['seconds']) for r in endpoint]):.3f}",
                ]
            )
        axes[0].set(xlabel="Predictor updates", ylabel=metric.replace("_", " "))
        axes[0].legend(fontsize=7)
        axes[1].barh(labels, gaps, color="C0")
        axes[1].set_xscale("symlog", linthresh=1e-5)
        axes[1].axvline(0, color="black", linewidth=0.7)
        axes[1].set_xlabel("Paired final difference from exact-gradient control")
        fig.suptitle(f"Robust training · d={d}, gamma={gamma}, tau=0.5 · three seeds")
        finish(panel, fig)
        table(["Method", "Final outcome", "Paired difference", "Loss queries", "Seconds"], summary)
        print(
            "Lower is better. Control: 30 exact-gradient steps, without an optimality certificate."
        )
        print("The robust metric is entropy-regularized, without a worst-case certificate.")

    output = w.interactive_output(render, controls)
    panel.widget = w.VBox(
        [
            w.HBox([controls["d"], controls["gamma"], controls["metric"]]),
            controls["methods"],
            output,
        ]
    )
    return panel


def live_panel(root: Path) -> Panel:
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from gflownet_robustml.cli import run

    controls = {
        "d": dropdown("Dimension", [5, 6, 8, 10], 8),
        "gamma": dropdown("Interaction gamma", [0, 0.5, 1, 2], 1),
        "tau": dropdown("Temperature tau", [0.1, 0.5, 1], 0.5),
        "seed": w.BoundedIntText(value=42, min=0, max=9999, description="New seed"),
        "samples": dropdown("Samples / observation", [32, 128, 512, 2048], 128),
        "n": dropdown("Observations N", [8, 16, 32, 64], 16),
        "gfn_updates": dropdown("GFN updates", [0, 100, 300, 1000, 3000, 10000], 300),
        "mcmc_updates": dropdown("MCMC transitions", [0, 16, 64, 128, 512], 64),
        "hidden": dropdown(
            "GFN hidden layers",
            [("64", (64,)), ("64, 64", (64, 64)), ("128, 128", (128, 128))],
            (64, 64),
        ),
        "flip": w.FloatSlider(
            value=0.5,
            min=0.05,
            max=0.95,
            step=0.05,
            description="IS flip probability",
            continuous_update=False,
            style={"description_width": "initial"},
        ),
        "bound": w.FloatSlider(
            value=1.5,
            min=0.1,
            max=1.5,
            step=0.1,
            description="Classifier bound",
            continuous_update=False,
            style={"description_width": "initial"},
        ),
        "methods": w.SelectMultiple(
            options=[
                (LABELS[m], m)
                for m in [
                    "importance",
                    "mcmc_individual",
                    "mcmc_joint",
                    "gflownet",
                    "exact_independent",
                ]
            ],
            value=("importance", "mcmc_individual", "gflownet"),
            rows=5,
            description="Samplers",
            layout=w.Layout(width="350px"),
        ),
    }
    panel = Panel(None, controls)
    button = w.Button(
        description="Run new toy experiment",
        button_style="primary",
        layout=w.Layout(width="250px"),
        icon="play",
    )
    output = w.Output()
    panel.state["button"] = button

    def launch(_: Any) -> None:
        button.disabled = True
        with output:
            output.clear_output(wait=True)
            panel.state.pop("error", None)
            params = {key: control.value for key, control in controls.items()}
            directory = (
                root
                / "outputs/section61/notebook/live"
                / datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
            )
            directory.mkdir(parents=True)
            (directory / "ui_parameters.json").write_text(json.dumps(params, indent=2) + "\n")
            panel.state["last_run"] = directory
            records = []
            handler = logging.FileHandler(directory / "run.log")
            logger, old_level = logging.getLogger(), logging.getLogger().level
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            try:
                print(f"New exploratory run: {directory.relative_to(root)}")
                for method in params["methods"]:
                    if method == "exact_independent" and params["gamma"] != 0:
                        print("Exact independent skipped: requires gamma=0.")
                        continue
                    budget = (
                        params["gfn_updates"] if method == "gflownet" else params["mcmc_updates"]
                    )
                    if method in ("importance", "exact_independent"):
                        budget = 0
                    with initialize_config_dir(
                        config_dir=str(root / "configs"), version_base="1.3"
                    ):
                        cfg = compose(
                            config_name="config",
                            overrides=["experiment=fixed_study", f"sampler={method}"],
                        )
                    cfg.seed = params["seed"]
                    cfg.problem.d, cfg.problem.gamma, cfg.problem.tau = (
                        params["d"],
                        params["gamma"],
                        params["tau"],
                    )
                    cfg.problem.n, cfg.problem.n_test = params["n"], 64
                    cfg.classifier.bound = params["bound"]
                    cfg.experiment.updates = [0, budget] if budget else [0]
                    cfg.experiment.samples = [params["samples"]]
                    with open_dict(cfg.experiment):
                        cfg.experiment.reference_cache = str(directory / "shared_reference.npz")
                    if method.startswith("mcmc"):
                        cfg.sampler.steps_per_update = 1
                    if method == "gflownet":
                        cfg.sampler.hidden = list(params["hidden"])
                    if method == "importance":
                        cfg.sampler.flip_probability = params["flip"]
                    run(cfg, directory / method)
                    row = read_csv(directory / method / "metrics.csv")[-1]
                    row["method"] = method
                    records.append(row)
                    print(f"{LABELS[method]}: {100 * float(row['averaged_error']):.2f}% error")
                panel.state["results"] = records
                fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
                names = [LABELS[r["method"]] for r in records]
                for ax, key, label in zip(
                    axes,
                    ["averaged_error", "per_observation_error"],
                    ["Averaged gradient error (%)", "Stacked gradient error (%)"],
                    strict=True,
                ):
                    ax.barh(names, [100 * float(r[key]) for r in records])
                    ax.set_xlabel(label)
                finish(panel, fig)
                fig.savefig(directory / "comparison.png", dpi=150)
                table(
                    ["Sampler", "Averaged error", "Stacked error", "Loss queries", "Seconds"],
                    [
                        [
                            LABELS[r["method"]],
                            f"{100 * float(r['averaged_error']):.2f}%",
                            f"{100 * float(r['per_observation_error']):.2f}%",
                            r["loss_evaluations"],
                            f"{float(r['seconds']):.3f}",
                        ]
                        for r in records
                    ],
                )
                print("Exploratory single seed, separate from the study. Costs include training.")
            except Exception:
                details = traceback.format_exc()
                (directory / "error.txt").write_text(details)
                panel.state["error"] = details
                print(details)
            finally:
                logger.removeHandler(handler)
                logger.setLevel(old_level)
                handler.close()
                button.disabled = False

    button.on_click(launch)
    panel.widget = w.VBox(
        [
            w.GridBox(
                [v for k, v in controls.items() if k != "methods"],
                layout=w.Layout(grid_template_columns="repeat(3, 290px)"),
            ),
            controls["methods"],
            button,
            output,
        ]
    )
    return panel
