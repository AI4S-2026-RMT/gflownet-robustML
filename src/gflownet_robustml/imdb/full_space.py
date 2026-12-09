"""A suffix sum enforces the global edit cap without enumerating perturbations."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn

from .data import Review


class EditSpace:
    def __init__(self, review: Review, epsilon: float):
        self.review = review
        self.d = len(review.sites)
        self.cap = min(self.d, review.cap)
        self.alt = np.array([len(opts) - 1 for opts in review.choices], dtype=int)
        self.k = 1 + max(self.alt, default=0)
        self.log_single = -1 / epsilon
        # Z[j,b] sums exp(-edits/epsilon) over suffixes with AT MOST b edits.
        self.z = np.zeros((self.d + 1, self.cap + 1))
        for j in reversed(range(self.d)):
            self.z[j, 1:] = np.logaddexp(
                self.z[j + 1, 1:], np.log(self.alt[j]) + self.log_single + self.z[j + 1, :-1]
            )
        self.tokens = np.zeros((self.d, self.k), dtype=int)
        self.valid = np.arange(self.k)[None, :] <= self.alt[:, None]
        for j, opts in enumerate(review.choices):
            for a, word in enumerate(opts):
                self.tokens[j, a] = (
                    int.from_bytes(
                        hashlib.blake2b(word.lower().encode(), digest_size=4).digest(), "big"
                    )
                    % 2048
                )
        self.clean = np.zeros(self.d, dtype=int)

    def baseline(self, j: int, remaining: np.ndarray):
        keep = self.z[j + 1, remaining]
        edit = self.log_single + self.z[j + 1, np.maximum(remaining - 1, 0)]
        return np.where(remaining > 0, edit - keep, -np.inf)

    def draw(self, rng: np.random.Generator, count: int, bias: np.ndarray | None = None):
        """A path visits sites in order. Each completed review has a unique path."""
        x = np.zeros((count, self.d), dtype=int)
        left = np.full(count, self.cap)
        for j, n in enumerate(self.alt):
            logits = np.zeros((count, n + 1))
            logits[:, 1:] = self.baseline(j, left)[:, None]
            if bias is not None:
                logits += bias[j, : n + 1]
            logits -= logits.max(1, keepdims=True)
            weights = np.exp(logits)
            cumulative = np.cumsum(weights, axis=1)
            x[:, j] = (rng.random((count, 1)) * cumulative[:, -1:] >= cumulative).sum(1)
            left -= x[:, j] != 0
        return x

    def log_prior(self, x):
        return self.log_single * np.count_nonzero(x, axis=1) - self.z[0, self.cap]

    def log_policy(self, x: np.ndarray, bias: torch.Tensor):
        # Score the same masked categorical decisions used by draw in a single tensor.
        left = self.cap - np.cumsum(x != 0, axis=1) + (x != 0)
        idx = np.arange(self.d)[None, :] + 1
        edit = self.log_single + self.z[idx, np.maximum(left - 1, 0)] - self.z[idx, left]
        offset = np.zeros((len(x), self.d, self.k))
        offset[:, :, 1:] = np.where(left > 0, edit, -np.inf)[:, :, None]
        logits = (bias + torch.as_tensor(offset, dtype=bias.dtype)).masked_fill(
            ~torch.as_tensor(self.valid), -torch.inf
        )
        return logits.log_softmax(2).gather(2, torch.as_tensor(x[:, :, None])).sum((1, 2))


class WordFlow(nn.Module):
    """Learn per-option corrections to the transport prior and a per-review log normalizer."""

    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(2048, 12)
        output = nn.Linear(32, 1)
        self.policy = nn.Sequential(nn.Linear(39, 32), nn.Tanh(), output)
        self.normalizer = nn.Sequential(nn.Linear(13, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def forward(self, space: EditSpace):
        words = self.word(torch.as_tensor(space.tokens))
        source = words[:, 0, :]
        mean = source.mean(0) if space.d else self.word.weight.new_zeros(12)
        label = mean.new_tensor([space.review.label])
        context = torch.cat((mean, label))
        pos = mean.new_tensor(space.review.sites) / max(1, len(space.review.words))
        keep = mean.new_zeros((space.d, space.k, 1))
        keep[:, 0] = 1
        shape = (space.d, space.k, -1)
        inputs = torch.cat(
            (
                words,
                source[:, None].expand(shape),
                context.expand(shape),
                pos[:, None, None].expand(space.d, space.k, 1),
                keep,
            ),
            dim=2,
        )
        return self.policy(inputs).squeeze(-1), self.normalizer(context).squeeze()
