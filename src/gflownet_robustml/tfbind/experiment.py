"""Train one classifier per sampler. Exact diagnostics never influence a sampled step."""

from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from gflownet_robustml.metrics import CostTracker, gradient_errors

from .data import encode, load_scores, training_split
from .evaluation import HeldOut
from .panel import Exact, Panel
from .sampling import TIERS, Prior, allocate, budget, estimate, make_policy, policy_gradient

LAMBDA = 2.0
EPSILON = 0.125
RADII = (1, 2, 3)
STEPS = 50
RATE = 0.05
# Equal-weight GFN needs fewer loss evaluations. Give it separate matched controls.
METHODS = ("is", "mh", "weighted", "flow", "is_native", "mh_native")


def train(
    panel: Panel, initial, seed, method, tier, reference: Exact, steps=STEPS, *, budgets=TIERS
) -> tuple[np.ndarray, dict]:
    """Return the final head, mean errors over all updates and cumulative training costs."""
    if method not in ("exact", "erm", *METHODS):
        raise ValueError(f"Unknown training method {method}")
    n = panel.num_observations
    theta = initial.copy()
    errors = []
    tracker = CostTracker()
    start = perf_counter()
    prior = policy = state = None
    rng = np.random.default_rng([seed, 31])
    order = np.random.default_rng([seed, 91]).permutation(n)
    if method == "erm":
        queries, draws = 0, n
    elif method == "exact":
        queries = draws = len(reference.unique)
    else:
        updates, samples = budgets[tier]
        queries = budget(updates, samples, n, native=method in ("flow", "is_native", "mh_native"))
        if method in ("weighted", "flow"):
            draws = n * samples
            policy = make_policy(panel, tracker, [seed, 47, 0], updates, method == "weighted")
        else:
            prior = Prior(panel)
            if method.startswith("mh"):
                state = np.repeat(panel.start[:, None], 2, axis=1)
            draws = queries - (2 * n if state is not None else 0)
    elapsed = perf_counter() - start + (0 if method == "erm" else panel.setup)
    for step in range(steps):
        start = perf_counter()
        if method == "erm":
            grad = panel.gradients(theta, panel.start)
        elif method == "exact":
            grad = reference.gradient(theta)
        elif policy is not None:
            grad = policy_gradient(policy, theta, draws // n)
        else:
            assert prior is not None
            counts = allocate(n, draws, order, step)
            grad, state = estimate(prior, theta, rng, counts, state)
        previous = theta
        theta = theta - RATE * grad.mean(0)
        elapsed += perf_counter() - start

        # Measure each estimator at its own pre-update parameters, outside the timer.
        if method != "erm":
            exact = grad if method == "exact" else reference.gradient(previous)
            stacked = gradient_errors(grad, exact).per_observation
            update_error = np.linalg.norm(grad.mean(0) - exact.mean(0))
            errors.append((stacked, update_error))

    if policy is not None:
        costs = tracker.snapshot()
        assert (costs.loss_evaluations, costs.gradient_evaluations) == (
            steps * queries,
            steps * draws,
        )
    stacked_error, absolute = np.mean(errors, axis=0) if errors else (None, None)
    return theta, dict(
        method=method,
        tier=tier,
        stacked=stacked_error,
        update_error=absolute,
        loss_queries=steps * queries,
        gradient_rows=steps * draws,
        seconds=elapsed,
    )


def compare(panel, head, seed, radius, tiers, features, held_out):
    """Score each independently trained head on the same held-out sequences."""
    setup = perf_counter()
    reference = Exact(panel)
    setup = perf_counter() - setup
    arms = [("base", "exact"), ("base", "erm")]
    arms.extend((tier, method) for tier in tiers for method in METHODS)
    exact_logits = None
    reference_metrics = {}
    for tier, method in arms:
        theta, row = train(panel, head, seed, method, tier, reference)
        logits = features @ theta
        metrics = held_out.metrics(logits)
        if method == "exact":
            # Keep the evaluation radius fixed when comparing different training radii.
            reference_metrics = {
                f"exact_test_r{k}": metrics[f"risk_{k}"] for k in range(1, held_out.radius + 1)
            }
            exact_logits = logits
            row["seconds"] += setup
        assert exact_logits is not None
        yield dict(
            seed=seed,
            radius=radius,
            **row,
            robust_loss=metrics[f"risk_{radius}"],
            balanced=metrics["balanced"],
            preserved=metrics[f"preserved_{radius}"],
            changed=metrics[f"changed_{radius}"],
            strict=metrics[f"strict_{radius}"],
            disagreement=np.mean((logits >= 0) != (exact_logits >= 0)),
            probability_mae=np.mean(np.abs(expit(logits) - expit(exact_logits))),
            mean_neighbors=panel.counts.mean() - 1,
            isolated=np.mean(panel.counts == 1),
            **reference_metrics,
        )


def run_split(data, seed, quick, length, *, radii=RADII):
    torch.set_num_threads(1)
    values = load_scores(data, length)
    train, y, anchors, model, head, test, cutoff = training_split(values, seed, length)
    x = encode(model, train)
    features = encode(model, test)
    labels = np.where(values[test] > cutoff, 1, -1)
    radii = (2,) if quick else radii
    tiers = ("low",) if quick else tuple(TIERS)
    held_out = HeldOut(
        train, y, test, labels, lam=LAMBDA, eps=EPSILON, radius=2 if quick else 3, length=length
    )
    rows = []
    for radius in radii:
        panel = Panel(train, y, x, anchors, radius, lam=LAMBDA, epsilon=EPSILON, length=length)
        for row in compare(panel, head, seed, radius, tiers, features, held_out):
            rows.append(row)
            print(
                f"split {seed}  r={radius}  {row['tier']:6}  {row['method']:10}  "
                f"robust loss {row['robust_loss']:.6f}",
                flush=True,
            )
    return rows
