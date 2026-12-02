"""Conditional GFlowNet that constructs a perturbation one bit at a time (spec section 4).

Construction. Bits are decided in the fixed order ``j = 0 .. d-1``. Step ``j`` decides whether to
flip bit ``j`` of the clean input, using the observation features (clean input and labels) and
the decisions already made. Each completed perturbation therefore has exactly one construction
path, whose probability is ``P_w(x | x_hat) = prod_j p_j(a_j | x_hat, a_<j)``, and the backward
probability is one.

Network. One MLP body is shared by all steps and all observations. Its input is the observation
features followed by the previous decisions encoded as ``+1`` (flipped), ``-1`` (kept) and ``0``
(not decided yet); the zero pattern tells it which step it is on. A second MLP maps the
observation features to ``b_w(x_hat)``, the estimate of ``log Z``. This is a plain masked-input
MLP rather than MADE, because MADE would give step ``j`` only ``j/d`` of the hidden units.

Output layer. By default (``per_step_logits=True``) the body has ``d`` outputs and step ``j``
reads output ``j`` as the logit of "flip". Step ``j``'s input never depends on decisions
``j..d-1``, so this is still a valid autoregressive policy with one path per perturbation; the
separate output units only let each step specialize. With a single shared output
(``per_step_logits=False``, the original design, kept to reproduce earlier runs) the network has
to infer from the zero pattern which bit it is deciding and route that bit's features to the one
output. Even at ``gamma = 0``, where the exact policy for bit ``j`` depends only on
``x_hat_j`` and ``y_j``, that made training far less accurate per update.

Training. Squared trajectory balance, ``(b + log P_w(x) - log R~(x))**2``, where
``log R~ = log_weight(x) - log_weight(x_hat)``. Subtracting the clean input's log-weight is a
numerical shift that is constant within each observation: it changes neither the target
probabilities nor the gradient, and keeps the numbers small. Training trajectories use a
behaviour policy that, at every step, picks a uniformly random decision with probability
``exploration`` and follows the policy otherwise. Trajectory balance holds on any trajectory
distribution with full support, so this only keeps the policy from missing modes.

Estimates. ``sample`` always draws from the **untempered** policy. With ``reweight=False`` (the
paper's method) the draws are weighted equally: sampling costs no loss evaluations and ignores
``theta``, so any mismatch between the policy and the target becomes bias. With
``reweight=True`` the policy is used as an importance-sampling proposal: each draw gets the
log-weight ``log_weight(theta, x) - log P_w(x)``, where ``log P_w`` is the exact probability of the
construction path. ``estimate_gradients`` self-normalizes these weights, which removes the
policy's bias as the sample size grows (the policy has full support), at the price of ``N * S``
loss evaluations per call. The remaining error depends on how well the policy fits the target.

Cost. One training step costs ``batch_size`` loss evaluations; each new predictor costs
``N`` more for the clean-input offsets. Only valid for binary +-1 choices; CPU, float32.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from gflownet_robustml.problems.base import Array, IntArray, Problem
from gflownet_robustml.samplers.base import Sampler, Samples


def _mlp(in_features: int, hidden: Sequence[int], out_features: int = 1) -> nn.Sequential:
    """ReLU MLP with ``hidden`` hidden layers and a linear output layer."""
    layers: list[nn.Module] = []
    width = in_features
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    layers.append(nn.Linear(width, out_features))
    return nn.Sequential(*layers)


class GFlowNetSampler(Sampler):
    def __init__(
        self,
        problem: Problem,
        rng: np.random.Generator,
        hidden: Sequence[int] = (64, 64),
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        grad_clip: float = 10.0,
        exploration: float = 0.1,
        steps_per_update: int = 1,
        per_step_logits: bool = True,
        reweight: bool = False,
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
        self.per_step_logits = per_step_logits
        self.reweight = reweight

        d = problem.num_choices
        cond = torch.as_tensor(problem.observation_features, dtype=torch.float32)
        self._cond = cond  # (N, F)
        self._clean = problem.clean_inputs
        # Derive all torch randomness from the numpy generator, without touching global state.
        seed = int(rng.integers(0, 2**31 - 1))
        self._torch_rng = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self._policy = _mlp(cond.shape[1] + d, hidden, d if per_step_logits else 1)
            self._log_z = _mlp(cond.shape[1], hidden)
        self._optimizer = torch.optim.Adam(
            [*self._policy.parameters(), *self._log_z.parameters()], lr=learning_rate
        )
        # lower[j, k] = 1 iff decision k is already made when deciding step j
        self._lower = torch.tril(torch.ones(d, d), diagonal=-1)
        self._theta: Array | None = None
        self._offset: Array | None = None  # (N,) log_weight of each clean input at theta
        self.last_loss = float("nan")

    # ------------------------------------------------------------------ sampler interface

    def update(self, theta: Array) -> None:
        self._sync(theta)
        for _ in range(self.steps_per_update):
            self._train_step(theta)

    def sample(self, theta: Array, num_samples: int) -> Samples:
        """Draw from the current (untempered) policy.

        ``theta`` is used only with ``reweight=True``, to weight the draws by ``R / P_w``.
        """
        n = self.problem.num_observations
        obs = np.repeat(np.arange(n), num_samples)
        with torch.no_grad():
            flips, log_prob = self._sample_flips(self._cond[obs], exploration=0.0)
        x = self._to_inputs(obs, flips)
        if not self.reweight:
            return Samples(x=x.reshape(n, num_samples, -1))
        log_weights = self.problem.log_weight(theta, obs, x) - log_prob.numpy().astype(np.float64)
        return Samples(
            x=x.reshape(n, num_samples, -1), log_weights=log_weights.reshape(n, num_samples)
        )

    # ------------------------------------------------------------------ diagnostics

    def log_probability(self, obs: IntArray, x: IntArray) -> Array:
        """``log P_w(x | obs)`` of the current policy for each pair; free of loss evaluations."""
        flips = torch.as_tensor(self._clean[obs] != x, dtype=torch.float32)
        with torch.no_grad():
            return self._log_prob_flips(self._cond[obs], flips).numpy().astype(np.float64)

    # ------------------------------------------------------------------ internals

    def _sync(self, theta: Array) -> None:
        """Evaluate the clean inputs' log-weights (numerical offsets) when theta changes."""
        if self._theta is None or not np.array_equal(self._theta, theta):
            n = self.problem.num_observations
            self._offset = self.problem.log_weight(theta, np.arange(n), self._clean)
            self._theta = np.array(theta, copy=True)

    def _to_inputs(self, obs: IntArray, flips: torch.Tensor) -> IntArray:
        sign = 1 - 2 * flips.numpy().astype(np.int8)
        return (self._clean[obs] * sign).astype(np.int8)

    def _sample_flips(
        self, cond: torch.Tensor, exploration: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct a batch of perturbations.

        Returns the flip decisions ``(B, d)`` and their log-probability ``(B,)`` under the
        untempered policy (which is the sampling distribution only when ``exploration == 0``).
        """
        b, d = cond.shape[0], self.problem.num_choices
        prefix = torch.zeros(b, d)
        flips = torch.zeros(b, d)
        log_prob = torch.zeros(b)
        for j in range(d):
            output = self._policy(torch.cat([cond, prefix], dim=1))
            logit = output[:, j] if self.per_step_logits else output[:, 0]
            p = (1 - exploration) * torch.sigmoid(logit) + exploration * 0.5
            decision = (torch.rand(b, generator=self._torch_rng) < p).float()
            log_prob -= functional.binary_cross_entropy_with_logits(
                logit, decision, reduction="none"
            )
            flips[:, j] = decision
            prefix[:, j] = 2 * decision - 1
        return flips, log_prob

    def _log_prob_flips(self, cond: torch.Tensor, flips: torch.Tensor) -> torch.Tensor:
        """Teacher-forced ``log P_w`` of full decision sequences, shape ``(B,)``."""
        b, d = flips.shape
        prefix = (2 * flips - 1)[:, None, :] * self._lower[None]  # (B, d steps, d)
        step_input = torch.cat([cond[:, None, :].expand(b, d, -1), prefix], dim=2)
        output = self._policy(step_input)  # (B, d steps, d outputs or 1)
        # step j reads its own output j, or the single shared output
        logits = output.diagonal(dim1=1, dim2=2) if self.per_step_logits else output[..., 0]
        return -functional.binary_cross_entropy_with_logits(logits, flips, reduction="none").sum(1)

    def _train_step(self, theta: Array) -> None:
        assert self._offset is not None
        obs = self.rng.integers(0, self.problem.num_observations, size=self.batch_size)
        cond = self._cond[obs]
        with torch.no_grad():
            flips, _ = self._sample_flips(cond, self.exploration)
        x = self._to_inputs(obs, flips)
        log_reward = self.problem.log_weight(theta, obs, x) - self._offset[obs]
        target = torch.as_tensor(log_reward, dtype=torch.float32)
        residual = self._log_z(cond).squeeze(1) + self._log_prob_flips(cond, flips) - target
        loss = (residual**2).mean()
        self._optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            [*self._policy.parameters(), *self._log_z.parameters()], self.grad_clip
        )
        self._optimizer.step()
        self.last_loss = float(loss.detach())
