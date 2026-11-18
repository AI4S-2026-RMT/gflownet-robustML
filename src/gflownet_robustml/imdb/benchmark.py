"""Paired sampler comparison on a common sequence of exactly evaluated IMDB classifier heads."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from scipy.special import softmax

from gflownet_robustml.metrics import gradient_errors

from .data import load_reviews
from .encoder import encode
from .sampling import HeadProblem, Metropolis, TextFlow, importance

METHODS = ("importance", "metropolis", "gflownet_shared", "gflownet", "gflownet_reweighted")


def run(cfg: DictConfig, output_dir: Path) -> None:
    c = cfg.experiment
    if (
        min(c.samples, c.chains, c.heads, c.gfn_batch, c.sites, c.max_edits, c.reviews_per_label)
        < 1
        or c.alternatives < 2
        or c.samples % c.chains
        or min(c.lam, c.epsilon) <= 0
        or min(c.burn_in, c.gfn_updates) < 0
        or c.head_step < 0
        or not set(c.methods) <= set(METHODS)
        or not set(c.get("modes", ["reuse"])) <= {"reuse", "fresh"}
    ):
        raise ValueError("Invalid IMDB budgets, dimensions or temperature")
    started = time.perf_counter()
    reviews = load_reviews(c, int(cfg.seed))
    (output_dir / "reviews.json").write_text(json.dumps([asdict(r) for r in reviews], indent=2))
    prepare_time = time.perf_counter() - started
    started = time.perf_counter()
    features, initial, cached = _cached_features(reviews, Path(c.assets))
    encoder_time = time.perf_counter() - started
    p = HeadProblem(reviews, features, c.lam, c.epsilon)
    provenance = {
        "dataset": "Stanford IMDB, fast.ai mirror, labeled test split used as pilot observations",
        "encoder": "jongador/bert-imdb-512@a649e72096531e5a5919acb652e1881fda30c160",
        "encoder_config_sha256": _model_digest(Path(c.assets) / "bert"),
        "synonyms": "Mivg/robust_transformers IMDB/synonyms_dev.pkl",
        "transformers": version("transformers"),
        "torch_threads": torch.get_num_threads(),
        "n_reviews": p.n,
        "encoder_rows": len(p.features),
        "preparation_seconds": prepare_time,
        "encoder_seconds": encoder_time,
        "features_from_cache": cached,
        "support_sizes": [len(x) for x in p.states],
        "clean_accuracy": float(((p.clean @ initial > 0) == p.y).mean()),
    }
    (output_dir / "preparation.json").write_text(json.dumps(provenance, indent=2))
    exact = []
    theta = initial.copy()
    for _ in range(c.heads):
        prob, grad = p.reference(theta)
        exact.append((theta, prob, grad))
        theta = theta - c.head_step * grad.mean(axis=0)
    np.savez_compressed(
        output_dir / "reference.npz",
        features=p.features,
        states=np.concatenate(p.states),
        lengths=[len(x) for x in p.states],
        heads=[v[0] for v in exact],
        gradients=[v[2] for v in exact],
        probabilities=[np.concatenate(v[1]) for v in exact],
    )
    obs = np.repeat(np.arange(p.n), c.samples)
    with (output_dir / "metrics.csv").open("w", newline="") as f:
        writer = None
        for seed in c.seeds:
            # The three GFlowNet methods share the seed, so gflownet and gflownet_reweighted train
            # identical policies and draw identical states; only the weighting differs.
            # "fresh" rebuilds a stateful sampler at every head after the first, from a new
            # stream; "reuse" keeps chains or policy. Both get the same per-head budget, and the
            # first head is identical. Importance sampling is stateless, so it runs once.
            arms = [
                (method, mode)
                for method in c.methods
                for mode in c.get("modes", ["reuse"])
                if not (method == "importance" and mode == "fresh")
            ]
            for method, mode in arms:
                p.loss_rows = p.grad_rows = 0
                seconds = 0.0
                chain = flow = None
                rng = np.random.default_rng([int(cfg.seed), int(seed)])
                for t, (theta, probs, grad) in enumerate(exact):
                    started = time.perf_counter()
                    if t > 0 and mode == "fresh":
                        rng = np.random.default_rng([int(cfg.seed), int(seed), t])
                    if t == 0 or mode == "fresh":
                        if method == "metropolis":
                            chain = Metropolis(p, c.chains, rng)
                        elif method.startswith("gflownet"):
                            flow = TextFlow(p, rng, per_site_logits=method != "gflownet_shared")
                    weights = np.full((p.n, c.samples), 1 / c.samples)
                    if flow is not None:
                        flow.adapt(theta, c.gfn_updates, c.gfn_batch, rng)
                        with torch.no_grad():
                            states, logp = flow.paths(obs)
                        if method == "gflownet_reweighted":
                            # Policy as importance proposal: weights R / P_w, self-normalized.
                            logw = p.reward(theta, obs, states) - logp.numpy().astype(np.float64)
                            weights = softmax(logw.reshape(p.n, -1), axis=1)
                    elif chain is not None:
                        states = chain.draw(theta, c.burn_in, c.samples)
                    else:
                        states, logw = importance(p, theta, obs, rng)
                        weights = softmax(logw.reshape(p.n, -1), axis=1)
                    g = p.gradient(theta, obs, states).reshape(p.n, c.samples, -1)
                    estimate = np.einsum("ns,nsk->nk", weights, g)
                    seconds += time.perf_counter() - started
                    errors = gradient_errors(estimate, grad)
                    ids = p.ids(obs, states).reshape(p.n, -1)
                    tv = []
                    policy_tv = []
                    for i, target in enumerate(probs):
                        local = ids[i] - p.ids(np.array([i]), p.states[i][:1])[0]
                        empirical = np.bincount(local, weights[i], minlength=len(target))
                        tv.append(0.5 * np.abs(empirical - target).sum())
                        if flow is not None:
                            with torch.no_grad():
                                _, logp = flow.paths(np.full(len(target), i), fixed=p.states[i])
                            policy = logp.exp().numpy()
                            np.testing.assert_allclose(policy.sum(), 1, atol=1e-5)
                            policy_tv.append(0.5 * np.abs(policy - target).sum())
                    np.savez_compressed(
                        output_dir / f"{method}_{mode}_seed{seed}_head{t}.npz",
                        estimate=estimate,
                        states=states,
                        weights=weights,
                    )
                    row = dict(
                        method=method,
                        mode=mode,
                        seed=seed,
                        head=t,
                        averaged_relative_error=errors.averaged,
                        per_review_relative_error=errors.per_observation,
                        absolute_error=np.linalg.norm((estimate - grad).mean(axis=0)),
                        reference_norm=np.linalg.norm(grad.mean(axis=0)),
                        empirical_tv=np.mean(tv),
                        policy_tv=np.mean(policy_tv) if policy_tv else None,
                        loss_rows=p.loss_rows,
                        grad_rows=p.grad_rows,
                        cumulative_seconds=seconds,
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()


def _cached_features(reviews: list, assets: Path) -> tuple[list[np.ndarray], np.ndarray, bool]:
    """Encode every legal variant once per (review set, checkpoint); later runs load the cache.

    The key hashes the exact reviews, sites and candidate lists together with the checkpoint
    file digests, so any change in selection or model produces a new cache entry.
    """
    import hashlib

    key = hashlib.sha256(
        json.dumps(
            [[asdict(r) for r in reviews], _model_digest(assets / "bert")], sort_keys=True
        ).encode()
    ).hexdigest()[:20]
    path = assets / "feature-cache" / f"{key}.npz"
    if path.exists():
        with np.load(path) as saved:
            split = np.cumsum(saved["lengths"])[:-1]
            return np.split(saved["features"], split), saved["theta"], True
    features, theta = encode(reviews, assets / "bert")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, features=np.concatenate(features), lengths=[len(f) for f in features], theta=theta
    )
    return features, theta, False


def _model_digest(directory: Path) -> dict[str, str]:
    import hashlib

    hashes = {}
    for name in ("model.safetensors", "config.json", "tokenizer.json", "vocab.txt"):
        with (directory / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes
