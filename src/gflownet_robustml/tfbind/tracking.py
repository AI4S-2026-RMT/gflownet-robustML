"""Compare sampler reuse and sharing at three speeds and matched budgets."""

from time import perf_counter

import numpy as np

from gflownet_robustml.metrics import CostTracker, gradient_errors

from .experiment import RATE
from .panel import Exact, Panel
from .sampling import BATCH, Prior, allocate, estimate, make_policy, policy_gradient

RATES = {"stationary": 0.0, "slow": RATE, "fast": 5 * RATE}
# One number sets both the shared policy batches and final draws per example.
BUDGETS = {"low": 8, "medium": 32, "high": 128}
MODES = ("shared fresh", "shared reuse", "separate reuse", "equal weight", "Metropolis", "IS")


def exact_path(panel, initial, rate=RATE, steps=6):
    """All samplers see the same sequence of (head, exact gradient) pairs."""
    ref = Exact(panel)
    theta = initial.copy()
    path = []
    for _ in range(steps):
        grad = ref.gradient(theta)
        path.append((theta, grad))
        theta = theta - rate * grad.mean(0)
    return path


def track(panel, path, seed, updates=32, draws=32):
    """Match the query cap at every head, including training or rescoring costs."""
    n = panel.num_observations
    if updates % n or updates < n:
        raise ValueError("Choose a positive multiple of the panel size for updates")
    if draws < 1 or (n * draws) % BATCH:
        raise ValueError("Final draws must fill whole batches for the equal-weight control")
    quota = n * (1 + draws) + updates * BATCH
    rows = []
    for mode in MODES:
        # Spend the loss calls saved by skipping reweighting on extra training batches.
        reweight = mode != "equal weight"
        batches = updates if reweight else updates + n * draws // BATCH
        start = perf_counter()
        tracker = CostTracker()
        groups = [panel]
        if mode == "separate reuse":
            groups = [
                Panel(
                    panel.ids,
                    panel.y,
                    panel.x,
                    a,
                    panel.radius,
                    panel.lam,
                    panel.epsilon,
                    panel.num_choices,
                )
                for a in np.split(panel.anchors, n)
            ]
        prior = Prior(panel) if mode in ("Metropolis", "IS") else None
        rng = np.random.default_rng([seed, 31])
        # Carry both chains across heads. Rescore their states at each new head.
        state = np.repeat(panel.start[:, None], 2, axis=1) if mode == "Metropolis" else None
        policies = []
        proposals = quota if state is None else quota - 2 * n
        seconds = panel.setup + perf_counter() - start
        queries = 0
        for step, (theta, truth) in enumerate(path):
            queries += quota
            start = perf_counter()
            if prior is None:
                if not policies or mode == "shared fresh":
                    policies = [
                        make_policy(
                            g, tracker, [seed, 47, step, j], batches // len(groups), reweight
                        )
                        for j, g in enumerate(groups)
                    ]
                grad = np.vstack([policy_gradient(p, theta, draws) for p in policies])
                # Retained policies cache one score per anchor while the head is unchanged.
                if step and mode != "shared fresh" and np.array_equal(theta, path[step - 1][0]):
                    queries -= n
                assert tracker.snapshot().loss_evaluations == queries
            else:
                counts = allocate(n, proposals, np.arange(n), step)
                grad, state = estimate(prior, theta, rng, counts, state)
            seconds += perf_counter() - start
            rows.append(
                dict(
                    seed=seed,
                    mode=mode,
                    step=step,
                    loss_queries=queries,
                    gradient_rows=(step + 1) * (n * draws if prior is None else proposals),
                    seconds=seconds,
                    stacked=gradient_errors(grad, truth).per_observation,
                    update_error=np.linalg.norm((grad - truth).mean(0)),
                )
            )
    return rows


def run_tracking(panel, initial, seeds, quick=False):
    """Pair the same six heads across methods, seeds and budgets within each speed."""
    reference = Exact(panel)
    rows = []
    for speed in ["slow"] if quick else RATES:
        path = exact_path(panel, initial, rate=RATES[speed])
        # Measure how much the target actually moved, outside each sampler's timer.
        probs = np.stack([reference.probabilities(theta) for theta, _ in path])
        tv = np.abs(np.diff(probs, axis=0)).sum(axis=1) / (2 * panel.num_observations)
        drift = np.r_[0.0, tv]
        for tier in ["medium"] if quick else BUDGETS:
            size = BUDGETS[tier]
            for seed in seeds:
                for row in track(panel, path, seed, updates=size, draws=size):
                    rows.append(
                        dict(
                            speed=speed,
                            tier=tier,
                            rate=RATES[speed],
                            target_tv=drift[row["step"]],
                            exact_per_head=len(reference.unique),
                            **row,
                        )
                    )
    return rows
