"""Hydra jobs for the fixed head, shared trajectory and independent training experiments."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from omegaconf import DictConfig

from .data import FILES, encode, load_scores, training_split
from .experiment import EPSILON, LAMBDA, RADII, run_split, train
from .panel import Exact, Panel
from .sampling import TIERS
from .tracking import run_tracking


def benchmark(data, length, part, split, quick):
    """A and B vary sampler seeds while holding the data split and encoder fixed."""
    ids, y, anchors, model, head, _, _ = training_split(load_scores(data, length), split, length)
    n = 64 if part == "fixed" else 8
    panel = Panel(ids, y, encode(model, ids), anchors[:n], 2, LAMBDA, EPSILON, length)
    seeds = range(1 if quick else 3)
    if part == "tracking":
        return run_tracking(panel, head, seeds, quick)

    reference = Exact(panel)
    budgets = {"small": (8, 4)}
    if not quick:
        budgets.update(TIERS)
    rows = []
    for tier in budgets:
        for seed in seeds:
            for method in ("is", "mh", "weighted", "flow"):
                _, row = train(panel, head, seed, method, tier, reference, steps=1, budgets=budgets)
                rows.append(dict(seed=seed, exact_queries=len(reference.unique), **row))
    return rows


def training(data, length, quick, workers, seed=0, *, radii=RADII):
    """C uses one sampler seed per data split, starting at the configured master seed."""
    if not 1 <= workers <= 5:
        raise ValueError("Choose 1 to 5 workers")
    if not radii or len(set(radii)) != len(radii) or not set(radii).issubset(RADII):
        raise ValueError("Choose distinct training radii from 1, 2 and 3")
    seeds = range(seed, seed + (1 if quick else 5))
    if workers == 1 or quick:
        return [row for s in seeds for row in run_split(data, s, quick, length, radii=radii)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(run_split, data, s, False, length, radii=radii) for s in seeds]
        return [row for job in jobs for row in job.result()]


def save(rows, output: Path):
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(cfg: DictConfig, output_dir: Path) -> None:
    options = cfg.tfbind
    length, part = options.length, options.part
    if length not in FILES or part not in ("fixed", "tracking", "training"):
        raise ValueError("Choose length 8 or 10 and part fixed, tracking or training")
    torch.set_num_threads(1)
    data = Path("outputs") / FILES[length]
    if part == "training":
        rows = training(
            data,
            length,
            options.quick,
            options.workers,
            cfg.seed,
            radii=tuple(options.training_radii),
        )
        filename = f"tfbind{length}.csv"
    else:
        rows = benchmark(data, length, part, cfg.seed, options.quick)
        filename = f"tfbind{length}_{part}.csv"
    save(rows, output_dir / filename)
