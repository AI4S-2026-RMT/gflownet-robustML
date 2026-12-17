"""Conditional GFlowNet for categorical problems with a change budget.

The categorical counterpart of ``gflownet.py``. Sites are decided in the fixed order
``j = 0 .. d-1``; step ``j`` picks one of site ``j``'s options. Options beyond the site's arity,
and every non-clean option once the change budget is used up, are masked, so every constructed
vector is legal and has exactly one construction path. ``P_w(x | obs)`` is the product of the
masked step probabilities, and the backward probability is one.

Network. One MLP body is shared by all steps and observations. Its input is the observation
features followed by the previous choices, one-hot over ``k = max arity`` options per site
(all zeros for undecided sites). By default (``per_site_logits=True``) it outputs ``d * k``
logits and step ``j`` reads block ``j``. Step ``j``'s input never depends on later choices, so the
policy stays autoregressive. ``per_site_logits=False`` shares one block of ``k`` logits across
sites (the first IMDB design); the network must then infer the current site from the zero
pattern, which learned far less accurately in Section 6.1 and on IMDB. A second MLP maps the
observation features to ``b_w(obs) ~ log Z``.

Training and estimates follow ``gflownet.py``. The squared trajectory-balance loss uses the
clean input's log-weight as a per-observation offset. Exploration mixes the policy with the
uniform distribution over legal options, in training only. ``sample`` draws from the
untempered policy, and with ``reweight=True`` weights the draws by ``R / P_w``: N * S extra loss
evaluations, removing the policy's bias as S grows. One training step costs ``batch_size`` loss
evaluations; each new predictor costs ``N`` more for the offsets. CPU, float32.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from gflownet_robustml.problems.base import Array, CategoricalProblem, IntArray
from gflownet_robustml.samplers.base import Sampler, Samples
from gflownet_robustml.samplers.gflownet import _mlp


class CategoricalGFlowNetSampler(Sampler):
    def __init__(
        self,
        problem: CategoricalProblem,
        rng: np.random.Generator,
        hidden: Sequence[int] = (64, 64),
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        grad_clip: float = 10.0,
        exploration: float = 0.1,
        steps_per_update: int = 1,
        per_site_logits: bool = True,
        reweight: bool = False,
        valid_options: Callable[[IntArray, IntArray, int], NDArray[np.bool_]] | None = None,
    ) -> None:
        hidden = [int(h) for h in hidden]
        if not hidden or min(hidden) < 1:
            raise ValueError("hidden must list at least one positive layer width")
        if learning_rate <= 0 or batch_size < 1 or grad_clip <= 0 or steps_per_update < 0:
            raise ValueError("need learning_rate > 0, batch_size >= 1, grad_clip > 0")
        if not 0.0 <= exploration < 1.0:
            raise ValueError("exploration must lie in [0, 1)")
        super().__init__(problem, rng)
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.exploration = exploration
        self.steps_per_update = steps_per_update
        self.per_site_logits = per_site_logits
        self.reweight = reweight
        # Optional per-observation mask for options with at least one legal completion.
        self.valid_options = valid_options

        self._arity = torch.as_tensor(np.asarray(problem.arity), dtype=torch.long)
        self._budget = torch.as_tensor(np.asarray(problem.max_changes), dtype=torch.long)
        self.k = int(self._arity.max())
        d = problem.num_choices
        cond = torch.as_tensor(problem.observation_features, dtype=torch.float32)
        self._cond = cond
        seed = int(rng.integers(0, 2**31 - 1))
        self._torch_rng = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            out = d * self.k if per_site_logits else self.k
            self._policy = _mlp(cond.shape[1] + d * self.k, hidden, out)
            self._log_z = _mlp(cond.shape[1], hidden)
        self._optimizer = torch.optim.Adam(
            [*self._policy.parameters(), *self._log_z.parameters()], lr=learning_rate
        )
        self._options = torch.arange(self.k)
        self._earlier = torch.tril(torch.ones(d, d), diagonal=-1)  # [j, l] = 1 iff l < j
        self._theta: Array | None = None
        self._offset: Array | None = None
        self.last_loss = float("nan")

    # ------------------------------------------------------------------ sampler interface

    def update(self, theta: Array) -> None:
        self._sync(theta)
        for _ in range(self.steps_per_update):
            self._train_step(theta)

    def sample(self, theta: Array, num_samples: int) -> Samples:
        """Draw from the untempered policy; ``theta`` is used only with ``reweight=True``."""
        n, d = self.problem.num_observations, self.problem.num_choices
        obs = np.repeat(np.arange(n), num_samples)
        with torch.no_grad():
            actions, log_prob = self._construct(torch.as_tensor(obs), exploration=0.0)
        x = actions.numpy().astype(np.int64)
        if not self.reweight:
            return Samples(x=x.reshape(n, num_samples, d))
        log_w = self.problem.log_weight(theta, obs, x) - log_prob.numpy().astype(np.float64)
        return Samples(x=x.reshape(n, num_samples, d), log_weights=log_w.reshape(n, num_samples))

    def log_probability(self, obs: IntArray, x: IntArray) -> Array:
        """``log P_w(x | obs)`` of the current policy; free of loss evaluations."""
        with torch.no_grad():
            lp = self._log_prob(
                torch.as_tensor(np.asarray(obs), dtype=torch.long),
                torch.as_tensor(np.asarray(x), dtype=torch.long),
            )
        return lp.numpy().astype(np.float64)

    # ------------------------------------------------------------------ internals

    def _sync(self, theta: Array) -> None:
        if self._theta is None or not np.array_equal(self._theta, theta):
            n = self.problem.num_observations
            self._offset = self.problem.log_weight(theta, np.arange(n), self.problem.clean_inputs)
            self._theta = np.array(theta, copy=True)

    def _legal(
        self, obs: torch.Tensor, site: int, used: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """``(B, k)`` mask of legal options at ``site`` given ``used`` changes so far."""
        in_range = self._options[None, :] < self._arity[obs, site][:, None]
        budget_left = (used < self._budget[obs])[:, None]
        legal = in_range & ((self._options[None, :] == 0) | budget_left)
        if self.valid_options is not None:
            legal &= torch.as_tensor(
                self.valid_options(obs.numpy(), actions[:, :site].numpy(), site)
            )
        return legal

    def _step_logits(self, output: torch.Tensor, site: int) -> torch.Tensor:
        if self.per_site_logits:
            return output[..., site * self.k : (site + 1) * self.k]
        return output

    def _construct(
        self, obs: torch.Tensor, exploration: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choices ``(B, d)`` and their log-probability under the untempered policy ``(B,)``."""
        b, d = len(obs), self.problem.num_choices
        cond = self._cond[obs]
        prefix = torch.zeros(b, d, self.k)
        used = torch.zeros(b, dtype=torch.long)
        actions = torch.zeros(b, d, dtype=torch.long)
        log_prob = torch.zeros(b)
        for j in range(d):
            output = self._policy(torch.cat([cond, prefix.flatten(1)], dim=1))
            legal = self._legal(obs, j, used, actions)
            logp = self._step_logits(output, j).masked_fill(~legal, -torch.inf).log_softmax(1)
            prob = logp.exp()
            if exploration:
                uniform = legal / legal.sum(1, keepdim=True)
                prob = (1 - exploration) * prob + exploration * uniform
            a = torch.multinomial(prob, 1, generator=self._torch_rng).squeeze(1)
            log_prob = log_prob + logp.gather(1, a[:, None]).squeeze(1)
            actions[:, j] = a
            prefix[:, j] = nn.functional.one_hot(a, self.k).float()
            used = used + (a != 0).long()
        return actions, log_prob

    def _log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Teacher-forced ``log P_w`` of complete choice vectors, ``(B,)``."""
        b, d = actions.shape
        one_hot = nn.functional.one_hot(actions, self.k).float()  # (B, d, k)
        prefix = one_hot[:, None, :, :] * self._earlier[None, :, :, None]  # (B, steps, d, k)
        step_input = torch.cat(
            [self._cond[obs][:, None, :].expand(b, d, -1), prefix.flatten(2)], dim=2
        )
        output = self._policy(step_input)  # (B, steps, out)
        changed = (actions != 0).long()
        used_before = changed.cumsum(1) - changed
        total = torch.zeros(b)
        for j in range(d):
            legal = self._legal(obs, j, used_before[:, j], actions)
            logits = self._step_logits(output[:, j], j).masked_fill(~legal, -torch.inf)
            if self.valid_options is not None:
                # An invalid supplied path can enter a prefix with no valid child.
                logits = torch.where(legal.any(1, keepdim=True), logits, 0.0)
            selected = actions[:, j, None]
            logp = logits.log_softmax(1).gather(1, selected)
            total = total + logp.masked_fill(~legal.gather(1, selected), -torch.inf).squeeze(1)
        return total

    def _train_step(self, theta: Array) -> None:
        assert self._offset is not None
        obs = self.rng.integers(0, self.problem.num_observations, size=self.batch_size)
        obs_t = torch.as_tensor(obs)
        with torch.no_grad():
            actions, _ = self._construct(obs_t, self.exploration)
        x = actions.numpy().astype(np.int64)
        target = torch.as_tensor(
            self.problem.log_weight(theta, obs, x) - self._offset[obs], dtype=torch.float32
        )
        residual = self._log_z(self._cond[obs_t]).squeeze(1) + self._log_prob(obs_t, actions)
        loss = ((residual - target) ** 2).mean()
        self._optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            [*self._policy.parameters(), *self._log_z.parameters()], self.grad_clip
        )
        self._optimizer.step()
        self.last_loss = float(loss.detach())
