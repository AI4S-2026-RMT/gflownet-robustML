"""Paired sampler comparison on a common path of exactly evaluated IMDb classification heads.

Reviews come from :mod:`.data`. A frozen IMDb-trained BERT encodes every legal variant once
(:mod:`.encoder`, cached on disk), and the robust problem is a
:class:`~gflownet_robustml.problems.CachedHeadProblem` on those features. The predictor path
is generated once, outside all sampler costs: ``heads`` linear heads, starting from the
checkpoint's own head, each after the first obtained by an exact robust-gradient step of size
``head_step``.

Every method is a shared categorical sampler (``configs/sampler/<sampler>.yaml`` plus
``overrides``). At each head it receives ``updates`` adaptation steps and then makes one
estimate from ``samples`` draws per review. ``reuse`` keeps the sampler across heads.
``fresh`` rebuilds it at every head after the first, from a new random stream with the same
per-head budget, so the first head is identical in both modes. A method may restrict its
``modes`` (stateless importance sampling runs once). Costs come from one ``CostTracker`` per
method run and accumulate across heads, including sampler construction; reference statistics,
diagnostics and file output are excluded.

Head-loss queries are cached dot products standing in for BERT forward passes, so wall-clock
times are not BERT timings.

Writes ``metrics.csv`` (one row per method, mode, seed and head), ``path.json`` (how far the head
and the exact targets move, :func:`describe_path`), ``reference.npz`` (heads, exact gradients and
targets) and the selection: ``reviews.json``, ``preparation.json`` and, when screening,
``screening.csv`` and ``strata.json``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from gflownet_robustml.metrics import CostTracker, CountingCategoricalProblem, gradient_errors
from gflownet_robustml.problems import CachedHeadProblem
from gflownet_robustml.reference import conditional_distribution, enumerate_reference
from gflownet_robustml.samplers import Sampler, Samples, estimate_gradients

from .data import Review, load_review_pool, load_reviews
from .encoder import encode, model_digest
from .screening import cached_screen, select, within_token_limit

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"
MODES = ("reuse", "fresh")


def build_problem(
    reviews: list[Review], features: list[np.ndarray], lam: float, epsilon: float
) -> CachedHeadProblem:
    """The exact head problem; ``features[i]`` rows follow ``reviews[i].states()``."""
    return CachedHeadProblem(
        features,
        labels=[r.label for r in reviews],
        arity=[[len(c) for c in r.choices] for r in reviews],
        max_changes=[r.cap for r in reviews],
        lam=lam,
        epsilon=epsilon,
    )


def run(cfg: DictConfig, output_dir: Path) -> None:
    """Select reviews, load or compute features, then run :func:`run_benchmark`."""
    c = cfg.experiment
    started = time.perf_counter()
    device = str(c.get("encoder_device", "cpu"))
    if c.get("screen"):
        pool = load_review_pool(c, int(cfg.seed))
        if c.screen.get("max_tokens"):  # pools of longer reviews
            pool = within_token_limit(pool, Path(c.assets) / "bert", int(c.screen.max_tokens))
        screens = cached_screen(pool, Path(c.assets), device)
        with (output_dir / "screening.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(screens[0])))
            writer.writeheader()
            writer.writerows(asdict(s) for s in screens)
        rng = np.random.default_rng([int(cfg.seed), 21])
        reviews, strata = select(
            pool, screens, c.screen.vulnerable_per_label, c.screen.random_per_label, rng
        )
        (output_dir / "strata.json").write_text(json.dumps(strata))
    else:
        reviews = load_reviews(c, int(cfg.seed))
    (output_dir / "reviews.json").write_text(json.dumps([asdict(r) for r in reviews], indent=2))
    prepare_time = time.perf_counter() - started
    started = time.perf_counter()
    features, initial, cached = cached_features(reviews, Path(c.assets), device)
    encoder_time = time.perf_counter() - started
    problem = build_problem(reviews, features, c.lam, c.epsilon)
    preparation = {
        "dataset": "Stanford IMDb, fast.ai mirror, labeled test split as observations",
        "encoder": "jongador/bert-imdb-512@a649e72096531e5a5919acb652e1881fda30c160",
        "encoder_config_sha256": model_digest(Path(c.assets) / "bert"),
        "synonyms": "Mivg/robust_transformers IMDB/synonyms_dev.pkl",
        "transformers": version("transformers"),
        "torch_threads": torch.get_num_threads(),
        "n_reviews": problem.num_observations,
        "encoder_rows": int(sum(len(f) for f in features)),
        "preparation_seconds": prepare_time,
        "encoder_seconds": encoder_time,
        "features_from_cache": cached,
        "encoder_device": device,
        "support_sizes": [len(f) for f in features],
    }
    (output_dir / "preparation.json").write_text(json.dumps(preparation, indent=2))
    run_benchmark(cfg, problem, initial, output_dir)


def run_benchmark(
    cfg: DictConfig,
    problem: CachedHeadProblem,
    initial: np.ndarray,
    output_dir: Path,
) -> None:
    """The exact head path, then every method and mode on it; writes ``metrics.csv``.

    A method may override the global ``samples`` (``samples``, e.g. to match budgets) and give
    its stateful sampler more adaptation at the first head (``first_updates``; default
    ``updates``). Fresh starts at later heads get ``updates``, the same as reuse.
    """
    c = cfg.experiment
    if c.samples < 1 or c.heads < 2 or c.head_step < 0:
        raise ValueError("need samples >= 1, heads >= 2 and head_step >= 0")
    heads, theta = [], np.asarray(initial, dtype=np.float64)
    for _ in range(int(c.heads)):
        reference = enumerate_reference(problem, theta)
        targets = [
            conditional_distribution(problem, theta, i).probabilities
            for i in range(problem.num_observations)
        ]
        heads.append((theta, reference.gradients, targets))
        theta = theta - c.head_step * reference.average_gradient
    np.savez_compressed(
        output_dir / "reference.npz",
        heads=[h[0] for h in heads],
        gradients=[h[1] for h in heads],
        probabilities=[np.concatenate(h[2]) for h in heads],
    )
    summary = describe_path(*(list(column) for column in zip(*heads, strict=True)))
    (output_dir / "path.json").write_text(json.dumps(summary, indent=2))
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = None
        for seed in c.seeds:
            for name, method in c.methods.items():
                modes = list(method.get("modes", MODES))
                if int(method.updates) < 0 or not set(modes) <= set(MODES):
                    raise ValueError(f"{name}: need updates >= 0 and modes in {MODES}")
                sampler_cfg = OmegaConf.load(CONFIG_ROOT / "sampler" / f"{method.sampler}.yaml")
                sampler_cfg = OmegaConf.merge(sampler_cfg, method.get("overrides", {}))
                samples_per_review = int(method.get("samples", c.samples))
                first_updates = int(method.get("first_updates", method.updates))
                for mode in modes:
                    tracker = CostTracker()
                    counting = CountingCategoricalProblem(problem, tracker)
                    sampler: Sampler | None = None
                    for t, (theta, exact, targets) in enumerate(heads):
                        if sampler is None or mode == "fresh":
                            stream = [int(cfg.seed), int(seed), *([t] if t else [])]
                            rng = np.random.default_rng(stream)
                            sampler = instantiate(sampler_cfg, problem=counting, rng=rng)
                        assert sampler is not None
                        for _ in range(first_updates if t == 0 else int(method.updates)):
                            sampler.update(theta)
                        samples = sampler.sample(theta, samples_per_review)
                        estimate = estimate_gradients(counting, theta, samples)
                        cost = tracker.snapshot()
                        with tracker.paused():
                            row = {
                                "method": name,
                                "mode": mode,
                                "seed": seed,
                                "head": t,
                                "samples": samples_per_review,
                                **_diagnostics(problem, sampler, samples, estimate, exact, targets),
                                "loss_evaluations": cost.loss_evaluations,
                                "gradient_evaluations": cost.gradient_evaluations,
                                "seconds": cost.seconds,
                            }
                            if writer is None:
                                writer = csv.DictWriter(handle, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            handle.flush()


def describe_path(
    heads: list[np.ndarray], gradients: list[np.ndarray], targets: list[list[np.ndarray]]
) -> dict[str, float]:
    """How far the predictor and the exact targets move between consecutive heads.

    Reuse can only help while consecutive targets are close. Medians over head pairs of: the
    head's relative movement, the cosine between consecutive averaged gradients (near -1 means
    the path oscillates), and the median over reviews of the total variation between consecutive
    targets. ``top_two_gradient_share`` is the share of the squared per-review gradient norm at
    the first head carried by its two largest reviews.
    """
    movement = [np.linalg.norm(b - a) / np.linalg.norm(a) for a, b in pairwise(heads)]
    average = [g.mean(axis=0) for g in gradients]
    cosine = [a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) for a, b in pairwise(average)]
    variation = [
        np.median([0.5 * np.abs(p - q).sum() for p, q in zip(a, b, strict=True)])
        for a, b in pairwise(targets)
    ]
    norms = np.sort(np.sum(gradients[0] ** 2, axis=1))
    return {
        "relative_movement_median": float(np.median(movement)),
        "relative_movement_max": float(np.max(movement)),
        "gradient_cosine_median": float(np.median(cosine)),
        "target_tv_median": float(np.median(variation)),
        "top_two_gradient_share": float(norms[-2:].sum() / norms.sum()),
    }


def _diagnostics(
    problem: CachedHeadProblem,
    sampler: Sampler,
    samples: Samples,
    estimate: np.ndarray,
    exact: np.ndarray,
    targets: list[np.ndarray],
) -> dict[str, float]:
    """Gradient errors, weighted-sample TV and, for learned samplers, exact policy TV."""
    errors = gradient_errors(estimate, exact)
    n, s, d = samples.x.shape
    index = problem.variant_index(np.repeat(np.arange(n), s), samples.x.reshape(-1, d))
    weights = samples.weights
    log_probability = getattr(sampler, "log_probability", None)
    empirical_tv, policy_tv = [], []
    for i, target in enumerate(targets):
        empirical = np.bincount(index[i * s : (i + 1) * s], weights[i], minlength=len(target))
        empirical_tv.append(0.5 * np.abs(empirical - target).sum())
        if log_probability is not None:
            states = problem.perturbations(i)
            policy = np.exp(log_probability(np.full(len(states), i), states))
            policy_tv.append(0.5 * np.abs(policy - target).sum())
    return {
        "averaged_relative_error": errors.averaged,
        "per_review_relative_error": errors.per_observation,
        "absolute_error": float(np.linalg.norm((estimate - exact).mean(axis=0))),
        "reference_norm": float(np.linalg.norm(exact.mean(axis=0))),
        "empirical_tv": float(np.mean(empirical_tv)),
        "policy_tv": float(np.mean(policy_tv)) if policy_tv else float("nan"),
    }


def cached_features(
    reviews: list[Review], assets: Path, device: str = "cpu"
) -> tuple[list[np.ndarray], np.ndarray, bool]:
    """Encode every legal variant once per (review set, checkpoint); later runs load the cache.

    The key hashes the exact reviews, sites and candidate lists together with the checkpoint
    file digests, so any change in selection or model produces a new cache entry.
    """
    key = hashlib.sha256(
        json.dumps(
            [[asdict(r) for r in reviews], model_digest(assets / "bert")], sort_keys=True
        ).encode()
    ).hexdigest()[:20]
    path = assets / "feature-cache" / f"{key}.npz"
    if path.exists():
        with np.load(path) as saved:
            split = np.cumsum(saved["lengths"])[:-1]
            return np.split(saved["features"], split), saved["theta"], True
    features, theta = encode(reviews, assets / "bert", device, 12 if device == "cpu" else 64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, features=np.concatenate(features), lengths=[len(f) for f in features], theta=theta
    )
    return features, theta, False
