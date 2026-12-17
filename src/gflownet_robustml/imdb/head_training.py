"""Robust training of the IMDb head with each sampler's own gradients.

``benchmark.py`` gives every sampler the same exact predictor path. Here each sampler's gradient
estimate drives its own head for ``updates`` full-batch steps, and the resulting heads are
compared with three controls: the starting head, clean training (ERM) and training with the exact
robust gradient. Stateful samplers are reused across updates.

The reviews and cached features come from a finished benchmark run. They are split into two folds
by alternating ranks of vulnerability (the most damaging single substitution) within each label
and stratum; every method trains on one fold and is evaluated on the other, then the folds swap.
Evaluation enumerates every legal variant, so the robust objective and the worst-case accuracy
are exact, and its cost is not charged to the samplers.

With ``head.hidden`` set, the linear head is replaced by the two-layer head of
:class:`CachedMLPHeadProblem`, with the same initial weights for every method and fold.
``budget_divisor`` divides every method's draws and sampler updates. ``head_step`` is halved while
the exact path oscillates (median cosine between consecutive gradients below ``min_cosine``).

Writes ``folds.json``, ``steps.json``, ``heads.npz`` (every final head), ``per_review.csv`` (one
row per method, seed and held-out review) and ``runs.csv`` (costs and objectives per method, seed
and fold).
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from gflownet_robustml.metrics import CostTracker, CountingCategoricalProblem
from gflownet_robustml.problems import CachedHeadProblem, CachedMLPHeadProblem
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.samplers import Sampler, estimate_gradients

from .benchmark import CONFIG_ROOT, build_problem, cached_features
from .data import Review

log = logging.getLogger(__name__)
LOG_2 = float(np.log(2.0))


def split_folds(labels: list[int], strata: list[str], vulnerability: list[float]) -> list[int]:
    """Fold 0 or 1 per review: alternate ranks of vulnerability within each label and stratum."""
    folds = [0] * len(labels)
    for key in sorted(set(zip(labels, strata, strict=True))):
        members = [i for i in range(len(labels)) if (labels[i], strata[i]) == key]
        ranked = sorted(members, key=lambda i: (-vulnerability[i], i))
        for rank, i in enumerate(ranked):
            folds[i] = rank % 2
    return folds


def evaluate(problem: CachedHeadProblem, theta: np.ndarray) -> dict[str, np.ndarray]:
    """Exact per-review evaluation of a head on every legal variant."""
    reference = enumerate_reference(problem, theta)
    n, d = problem.num_observations, problem.num_choices
    clean_loss = problem.loss(theta, np.arange(n), np.zeros((n, d), dtype=np.int64))
    worst = np.array(
        [
            float(np.max(problem.loss(theta, np.full(len(x), i), x)))
            for i, x in ((i, problem.perturbations(i)) for i in range(n))
        ]
    )
    return {
        "objective": reference.lam_epsilon * reference.log_z,
        "clean_loss": clean_loss,
        "clean_correct": (clean_loss < LOG_2).astype(float),
        "worst_loss": worst,
        "robust_correct": (worst < LOG_2).astype(float),
    }


def exact_path(problem: CachedHeadProblem, theta: np.ndarray, step: float, updates: int):
    """Heads of exact robust gradient descent and the averaged gradient at each update."""
    heads, gradients = [np.asarray(theta, dtype=np.float64)], []
    for _ in range(updates):
        g = enumerate_reference(problem, heads[-1]).average_gradient
        gradients.append(g)
        heads.append(heads[-1] - step * g)
    return heads, gradients


def choose_step(
    problem: CachedHeadProblem, theta: np.ndarray, step: float, updates: int, min_cosine: float
) -> tuple[float, list[np.ndarray]]:
    """``step``, halved while the exact path oscillates; returns the step and the exact heads."""
    for _ in range(20):
        heads, gradients = exact_path(problem, theta, step, updates)
        g = np.array(gradients)
        norms = np.linalg.norm(g, axis=1)
        cosine = np.sum(g[1:] * g[:-1], axis=1) / (norms[1:] * norms[:-1])
        if len(cosine) == 0 or np.median(cosine) >= min_cosine:
            return step, heads
        log.info("step %.4g oscillates (median cosine %.2f); halving", step, np.median(cosine))
        step /= 2
    raise RuntimeError("no stable step size found")


def scale_budget(method: DictConfig, divisor: float) -> DictConfig:
    """``method`` with draws and sampler updates divided by ``divisor`` (at least one draw)."""
    if divisor == 1:
        return method
    scaled = OmegaConf.to_container(method, resolve=True)
    assert isinstance(scaled, dict)
    chains = int(scaled.get("overrides", {}).get("chains", 1))
    draws = round(int(scaled["samples"]) / divisor / chains) * chains
    scaled["samples"] = max(chains, draws)
    scaled["updates"] = round(int(scaled["updates"]) / divisor)
    if "first_updates" in scaled:
        scaled["first_updates"] = max(1, round(int(scaled["first_updates"]) / divisor))
    return OmegaConf.create(scaled)


def make_problem(
    reviews: list[Review], features: list[np.ndarray], c: DictConfig, hidden: int | None = None
) -> CachedHeadProblem:
    """The linear head problem, or the two-layer one when a hidden width is given."""
    hidden = hidden if hidden is not None else c.get("head", {}).get("hidden")
    if not hidden:
        return build_problem(reviews, features, c.lam, c.epsilon)
    return CachedMLPHeadProblem(
        features,
        labels=[r.label for r in reviews],
        arity=[[len(choices) for choices in r.choices] for r in reviews],
        max_changes=[r.cap for r in reviews],
        lam=c.lam,
        epsilon=c.epsilon,
        hidden=int(hidden),
    )


def initial_head(problem: CachedHeadProblem, linear: np.ndarray, c: DictConfig) -> np.ndarray:
    """The checkpoint's linear head, embedded in the two-layer head if one is used."""
    if not isinstance(problem, CachedMLPHeadProblem):
        return np.asarray(linear, dtype=np.float64)
    head = c.head
    rng = np.random.default_rng(int(head.init_seed))
    return problem.initial_parameters(linear, rng, float(head.init_scale), float(head.output_scale))


def train_method(
    cfg: DictConfig,
    name: str,
    method: DictConfig,
    problem: CachedHeadProblem,
    theta: np.ndarray,
    step: float,
    seed: int,
    fold: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """One closed-loop run: the method's averaged estimate drives its own head."""
    sampler_cfg = OmegaConf.load(CONFIG_ROOT / "sampler" / f"{method.sampler}.yaml")
    sampler_cfg = OmegaConf.merge(sampler_cfg, method.get("overrides", {}))
    tracker = CostTracker()
    counting = CountingCategoricalProblem(problem, tracker)
    rng = np.random.default_rng([int(cfg.seed), int(seed), int(fold)])
    sampler: Sampler = instantiate(sampler_cfg, problem=counting, rng=rng)
    first_updates = int(method.get("first_updates", method.updates))
    samples_per_review = int(method.samples)
    theta = np.asarray(theta, dtype=np.float64).copy()
    for t in range(int(cfg.experiment.updates)):
        for _ in range(first_updates if t == 0 else int(method.updates)):
            sampler.update(theta)
        estimate = estimate_gradients(counting, theta, sampler.sample(theta, samples_per_review))
        theta = theta - step * estimate.mean(axis=0)
    cost = tracker.snapshot()
    costs = {
        "loss_evaluations": float(cost.loss_evaluations),
        "gradient_evaluations": float(cost.gradient_evaluations),
        "seconds": float(cost.seconds),
    }
    return theta, costs


def train_and_evaluate(
    cfg: DictConfig,
    problems: dict[int, tuple[CachedHeadProblem, CachedHeadProblem]],
    held_out: dict[int, list[int]],
    initial: np.ndarray,
    output_dir: Path,
    review_info: list[dict[str, Any]],
) -> None:
    """Every arm on every fold; ``problems[fold] = (train, test)``, ``held_out[fold]`` indices."""
    c = cfg.experiment
    per_review, runs, heads, steps = [], [], {}, {}
    for fold, (train, test) in problems.items():
        step, exact_heads = choose_step(
            train, initial, float(c.head_step), int(c.updates), float(c.min_cosine)
        )
        steps[fold] = step
        exact_final = exact_heads[-1]
        clean = np.zeros((train.num_observations, train.num_choices), dtype=np.int64)
        erm = np.asarray(initial, dtype=np.float64).copy()
        for _ in range(int(c.updates)):
            obs = np.arange(train.num_observations)
            erm = erm - step * train.loss_gradient(erm, obs, clean).mean(axis=0)
        arms: list[tuple[str, int, np.ndarray, dict[str, float]]] = [
            ("initial", -1, np.asarray(initial, dtype=np.float64), {}),
            ("erm", -1, erm, {}),
            ("exact", -1, exact_final, {}),
        ]
        divisor = float(c.get("budget_divisor", 1))
        for seed in c.seeds:
            for name, method in c.methods.items():
                theta, costs = train_method(
                    cfg, name, scale_budget(method, divisor), train, initial, step, seed, fold
                )
                arms.append((name, int(seed), theta, costs))
                log.info("fold %d %s seed %s: %s", fold, name, seed, costs)
        for name, seed, theta, costs in arms:
            heads[f"fold{fold}/{name}/seed{seed}"] = theta
            result = evaluate(test, theta)
            runs.append(
                {
                    "arm": name,
                    "seed": seed,
                    "fold": fold,
                    "step": step,
                    "train_objective": enumerate_reference(train, theta).objective,
                    "test_objective": float(result["objective"].mean()),
                    **costs,
                }
            )
            for k, i in enumerate(held_out[fold]):
                per_review.append(
                    {
                        "arm": name,
                        "seed": seed,
                        "fold": fold,
                        **review_info[i],
                        **{key: float(value[k]) for key, value in result.items()},
                    }
                )
    np.savez_compressed(output_dir / "heads.npz", **heads)
    (output_dir / "steps.json").write_text(json.dumps(steps))
    for name, rows in (("per_review", per_review), ("runs", runs)):
        with (output_dir / f"{name}.csv").open("w", newline="") as handle:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def run_external(cfg: DictConfig, output_dir: Path) -> None:
    """Evaluate every head of a finished training run on another, encoded cohort.

    The heads of both folds are scored on every review of the external cohort; each
    (seed, fold) pair is one replicate, written as ``seed = "<seed>/<fold>"`` so that the
    analysis treats the two folds' heads as separate draws.
    """
    c = cfg.experiment
    cohort = Path(c.cohort)
    reviews = [Review(**r) for r in json.loads((cohort / "reviews.json").read_text())]
    strata = json.loads((cohort / "strata.json").read_text())
    features, _, cached = cached_features(reviews, Path(c.assets), "cpu")
    if not cached:
        raise RuntimeError(f"no cached features for {cohort}")
    p = features[0].shape[1]
    problems: dict[int, CachedHeadProblem] = {}
    rows = []
    with np.load(Path(c.heads) / "heads.npz") as saved:
        for key in saved.files:
            fold, arm, seed = key.split("/")
            hidden = (saved[key].size - p) // (p + 1)  # 0 for a linear head
            if hidden not in problems:
                problems[hidden] = make_problem(reviews, features, c, hidden)
            result = evaluate(problems[hidden], saved[key])
            for i, (review, stratum) in enumerate(zip(reviews, strata, strict=True)):
                rows.append(
                    {
                        "arm": arm,
                        "seed": f"{seed.removeprefix('seed')}/{fold.removeprefix('fold')}",
                        "fold": "external",
                        "file": review.file,
                        "label": review.label,
                        "stratum": stratum,
                        **{name: float(value[i]) for name, value in result.items()},
                    }
                )
    with (output_dir / "per_review.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(cfg: DictConfig, output_dir: Path) -> None:
    """Load a benchmark cohort's reviews and cached features, split, train and evaluate."""
    c = cfg.experiment
    cohort = Path(c.cohort)
    reviews = [Review(**r) for r in json.loads((cohort / "reviews.json").read_text())]
    strata = json.loads((cohort / "strata.json").read_text())
    with (cohort / "screening.csv").open() as handle:
        vulnerability = {r["file"]: float(r["max_single_loss"]) for r in csv.DictReader(handle)}
    features, initial, cached = cached_features(reviews, Path(c.assets), "cpu")
    if not cached:
        log.warning("features were not cached and have been encoded now")
    labels = [r.label for r in reviews]
    folds = split_folds(labels, strata, [vulnerability[r.file] for r in reviews])
    (output_dir / "folds.json").write_text(json.dumps(folds))
    review_info = [
        {"file": r.file, "label": r.label, "stratum": s}
        for r, s in zip(reviews, strata, strict=True)
    ]

    def subset(rows: list[int]) -> CachedHeadProblem:
        return make_problem([reviews[i] for i in rows], [features[i] for i in rows], c)

    problems, held_out = {}, {}
    for fold in (0, 1):
        train_rows = [i for i, f in enumerate(folds) if f == fold]
        test_rows = [i for i, f in enumerate(folds) if f != fold]
        problems[fold] = (subset(train_rows), subset(test_rows))
        held_out[fold] = test_rows
    initial = initial_head(problems[0][0], initial, c)
    train_and_evaluate(cfg, problems, held_out, initial, output_dir, review_info)
