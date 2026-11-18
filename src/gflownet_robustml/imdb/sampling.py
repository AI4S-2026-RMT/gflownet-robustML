"""Categorical text edits with a shared edit cap and a frozen binary logistic head."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit, softmax
from torch import nn

from .data import Review


class HeadProblem:
    def __init__(self, reviews: list[Review], features: list[np.ndarray], lam: float, eps: float):
        self.arity = np.array([[len(c) for c in r.choices] for r in reviews])
        self.cap = np.array([r.cap for r in reviews])
        self.y = np.array([r.label for r in reviews])
        self.n, self.d = self.arity.shape
        self.k = int(self.arity.max())
        self.lam, self.eps = lam, eps
        self.clean = np.stack([f[0] for f in features])
        self.features = np.concatenate(features)
        self.states = [r.states() for r in reviews]
        self.lookup = np.full((self.n,) + (self.k,) * self.d, -1, dtype=int)
        offset = 0
        for i, states in enumerate(self.states):
            self.lookup[(i, *states.T)] = offset + np.arange(len(states))
            offset += len(states)
        self.loss_rows = self.grad_rows = 0

    def ids(self, obs: np.ndarray, states: np.ndarray) -> np.ndarray:
        ids = self.lookup[(obs, *states.T)]
        if np.any(ids < 0):
            raise ValueError("Illegal edit combination")
        return ids

    def reward(self, theta: np.ndarray, obs: np.ndarray, states: np.ndarray) -> np.ndarray:
        self.loss_rows += len(obs)
        logits = self.features[self.ids(obs, states)] @ theta
        loss = np.logaddexp(0, (1 - 2 * self.y[obs]) * logits)
        return (loss - self.lam * np.count_nonzero(states, axis=1)) / (self.lam * self.eps)

    def gradient(self, theta: np.ndarray, obs: np.ndarray, states: np.ndarray) -> np.ndarray:
        self.grad_rows += len(obs)
        phi = self.features[self.ids(obs, states)]
        return (expit(phi @ theta) - self.y[obs])[:, None] * phi

    def reference(self, theta: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        # No oracle counters or sampler RNG are touched by the independent reference.
        probs, grads = [], []
        for i, states in enumerate(self.states):
            phi = self.features[self.ids(np.full(len(states), i), states)]
            logits = phi @ theta
            loss = np.logaddexp(0, logits) - self.y[i] * logits
            p = softmax((loss / self.lam - np.count_nonzero(states, axis=1)) / self.eps)
            probs.append(p)
            grads.append((p * (expit(logits) - self.y[i])) @ phi)
        return probs, np.stack(grads)


def importance(p: HeadProblem, theta: np.ndarray, obs: np.ndarray, rng: np.random.Generator):
    # Rejection from a uniform product proposal is uniform on the legal support per review.
    x = np.zeros((len(obs), p.d), dtype=int)
    pending = np.arange(len(obs))
    while len(pending):
        proposed = rng.integers(p.arity[obs[pending]])
        ok = np.count_nonzero(proposed, axis=1) <= p.cap[obs[pending]]
        x[pending[ok]] = proposed[ok]
        pending = pending[~ok]
    return x, p.reward(theta, obs, x)


class Metropolis:
    def __init__(self, p: HeadProblem, chains: int, rng: np.random.Generator):
        self.p, self.rng = p, rng
        self.obs = np.repeat(np.arange(p.n), chains)
        self.state = np.zeros((len(self.obs), p.d), dtype=int)
        self.chains = chains

    def draw(self, theta: np.ndarray, burn: int, size: int) -> np.ndarray:
        p, obs = self.p, self.obs
        rows = np.arange(len(obs))
        weight = p.reward(theta, obs, self.state)
        draws = []
        for t in range(burn + size // self.chains):
            proposed = self.state.copy()
            site = self.rng.integers(p.d, size=len(obs))
            # Independent uniform value at a uniformly chosen site is a symmetric proposal.
            proposed[rows, site] = self.rng.integers(p.arity[obs, site])
            moved = np.any(proposed != self.state, axis=1) & (
                np.count_nonzero(proposed, axis=1) <= p.cap[obs]
            )
            new = weight.copy()
            new[moved] = p.reward(theta, obs[moved], proposed[moved])
            accept = moved & (np.log(self.rng.random(len(obs))) < new - weight)
            self.state[accept], weight[accept] = proposed[accept], new[accept]
            if t >= burn:
                draws.append(self.state.reshape(p.n, self.chains, p.d).copy())
        return np.concatenate(draws, axis=1).reshape(-1, p.d)


class TextFlow:
    """Shared fixed-order categorical policy; mask unavailable options and exhausted budgets.

    One MLP reads the review condition and the one-hot choices made so far (zeros for undecided
    sites). With ``per_site_logits`` (default) it outputs ``d * k`` logits and site ``j`` reads
    its own block of ``k``; site ``j``'s input never depends on later choices, so the policy stays
    autoregressive. ``per_site_logits=False`` is the original design: one block of ``k`` logits
    shared by all sites, which forces the network to infer the current site from the zero
    pattern. In Section 6.1 the shared design learned far less accurately per update.
    """

    def __init__(self, p: HeadProblem, rng: np.random.Generator, per_site_logits: bool = True):
        self.p = p
        self.per_site_logits = per_site_logits
        seed = int(rng.integers(2**31))
        self.generator = torch.Generator().manual_seed(seed)
        self.arity = torch.as_tensor(p.arity)
        self.cap = torch.as_tensor(p.cap)
        clean = torch.as_tensor(p.clean, dtype=torch.float32)
        self.condition = torch.cat((clean, self.arity.float() / p.k), dim=1)
        width = self.condition.shape[1]
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            outputs = p.d * p.k if per_site_logits else p.k
            self.policy = nn.Sequential(
                nn.Linear(width + p.d * p.k, 64), nn.ReLU(), nn.Linear(64, outputs)
            )
            self.log_z = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1))
        self.optimizer = torch.optim.Adam(
            [*self.policy.parameters(), *self.log_z.parameters()], lr=0.001
        )

    def paths(self, obs: np.ndarray, *, explore: bool = False, fixed: np.ndarray | None = None):
        p = self.p
        cond = self.condition[obs]
        prefix = torch.zeros(len(obs), p.d, p.k)
        used = torch.zeros(len(obs), dtype=torch.long)
        choices = torch.arange(p.k)
        logprob = torch.zeros(len(obs))
        actions = []
        for j in range(p.d):
            output = self.policy(torch.cat((cond, prefix.flatten(1)), dim=1))
            logits = output.view(len(obs), p.d, p.k)[:, j] if self.per_site_logits else output
            legal = (choices < self.arity[obs, j, None]) & (
                (choices == 0) | (used < self.cap[obs])[:, None]
            )
            logp = logits.masked_fill(~legal, -torch.inf).log_softmax(1)
            if fixed is None:
                prob = logp.detach().exp()
                if explore:
                    prob = 0.9 * prob + 0.1 * legal / legal.sum(1, keepdim=True)
                a = torch.multinomial(prob, 1, generator=self.generator).squeeze(1)
            else:
                a = torch.as_tensor(fixed[:, j])
            logprob = logprob + logp.gather(1, a[:, None]).squeeze(1)
            prefix[:, j] = nn.functional.one_hot(a, p.k)
            used += (a != 0).long()
            actions.append(a)
        return torch.stack(actions, dim=1).numpy(), logprob

    def adapt(self, theta: np.ndarray, steps: int, batch: int, rng: np.random.Generator):
        p = self.p
        offset = p.reward(theta, np.arange(p.n), np.zeros((p.n, p.d), dtype=int))
        for _ in range(steps):
            obs = rng.integers(p.n, size=batch)
            x, logprob = self.paths(obs, explore=True)
            reward = torch.as_tensor(p.reward(theta, obs, x) - offset[obs], dtype=torch.float32)
            residual = self.log_z(self.condition[obs]).flatten() + logprob - reward
            self.optimizer.zero_grad()
            residual.square().mean().backward()
            nn.utils.clip_grad_norm_([*self.policy.parameters(), *self.log_z.parameters()], 10.0)
            self.optimizer.step()
