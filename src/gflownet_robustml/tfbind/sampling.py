"""Gradient samplers for a fixed budget of loss evaluations."""

import numpy as np

from gflownet_robustml.metrics import CountingCategoricalProblem
from gflownet_robustml.samplers import CategoricalGFlowNetSampler

from .panel import Panel, Prefix

# Each tier fixes policy updates and final draws per training example.
TIERS = {"low": (100, 4), "medium": (300, 16), "high": (1000, 64)}
BATCH = 64


def budget(updates, draws, n, native=False):
    """Loss queries per step. Only the reweighted policy scores the final draws."""
    return n + BATCH * updates + (0 if native else n * draws)


class Prior:
    """Transport-prior IS or independence Metropolis with persistent state."""

    def __init__(self, p: Panel):
        self.p = p
        weights = np.exp(p.prior)
        self.cdf = np.cumsum(weights)
        ends = self.cdf[p.bounds[1:] - 1]
        self.left = np.r_[0.0, ends[:-1]]
        self.width = ends - self.left


def allocate(n, quota, order, step):
    """Spread leftover draws across observations in a rotating seeded permutation."""
    base, extra = divmod(quota, n)
    counts = np.full(n, base)
    counts[order[(step * extra + np.arange(extra)) % n]] += 1
    return counts


def proposal(prior, rng, counts):
    """Generate exactly counts[i] proposals at observation i. Return flat ragged rows."""
    rows = np.repeat(np.arange(len(counts)), counts)
    u = prior.left[rows] + prior.width[rows] * rng.random(len(rows))
    offsets = np.minimum(np.searchsorted(prior.cdf, u, side="right"), prior.p.bounds[1:][rows] - 1)
    return prior.p.targets[offsets], rows, np.r_[0, counts.cumsum()[:-1]]


def estimate(prior, theta, rng, counts, state=None):
    """Self-normalized IS or two persistent independence MH chains, including rejections."""
    p = prior.p
    scale = p.lam * p.epsilon
    ids, rows, start = proposal(prior, rng, counts)
    tilt = p.losses(theta, ids) / scale
    if state is None:
        z = np.exp(tilt - np.maximum.reduceat(tilt, start)[rows])
        z /= np.add.reduceat(z, start)[rows]
        g = np.add.reduceat(z[:, None] * p.gradients(theta, ids), start, axis=0)
        return g, None
    old = p.losses(theta, state) / scale
    visits = np.empty_like(ids)
    for j in range(0, int(counts.max()), 2):
        # The last transition may update a single chain on a subset of observations.
        if j + 2 <= counts.min():
            pos = start[:, None] + np.arange(j, j + 2)
            v = tilt[pos]
            accept = np.log(rng.random(v.shape)) < v - old
            state = np.where(accept, ids[pos], state)
            old = np.where(accept, v, old)
            visits[pos] = state
        else:
            obs, chain = np.nonzero(counts[:, None] > j + np.arange(2))
            pos = start[obs] + j + chain
            accept = np.log(rng.random(len(pos))) < tilt[pos] - old[obs, chain]
            state[obs, chain] = np.where(accept, ids[pos], state[obs, chain])
            visits[pos] = state[obs, chain]
    odd = counts % 2 == 1
    state[odd] = state[odd, ::-1]
    return np.add.reduceat(p.gradients(theta, visits), start, axis=0) / counts[:, None], state


def make_policy(panel, tracker, seed, updates, reweight=True):
    return CategoricalGFlowNetSampler(
        CountingCategoricalProblem(panel, tracker),
        np.random.default_rng(seed),
        hidden=(64,),
        batch_size=BATCH,
        steps_per_update=updates,
        valid_options=Prefix(panel).options,
        reweight=reweight,
    )


def policy_gradient(policy, theta, draws):
    """Adapt once, then average gradients of the draws using the sampler's weights."""
    policy.update(theta)
    sample = policy.sample(theta, draws)
    n, _, length = sample.x.shape
    obs = np.repeat(np.arange(n), draws)
    g = policy.problem.loss_gradient(theta, obs, sample.x.reshape(-1, length))
    return (sample.weights[:, :, None] * g.reshape(n, draws, -1)).sum(1)
