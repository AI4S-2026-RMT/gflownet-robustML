"""Read the pinned SIX6 and Pho4 measurements and group reverse complements before splitting."""

from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gflownet_robustml.problems.base import Array, IntArray

FILES = {8: "tfbind8-data/six6_ref_r1.parquet", 10: "tfbind10-data/observations.parquet"}


def load_scores(path: Path, length: int) -> Array:
    """Index the complete measured landscape in lexicographic A, C, G, T order."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See results/tfbind/README.md for setup.")
    if length == 10:
        return pho4(path)
    if length != 8:
        raise ValueError("Choose length 8 or 10")
    expected = "c9539b5807b151cd0f248d9090053323376cdd38db5a6a0c29afd200d34b7977"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected SIX6 release")
    pq = import_module("pyarrow.parquet")
    table = pq.read_table(path, columns=["sequence", "e_score"]).sort_by("sequence")
    return table["e_score"].to_numpy().astype(float)


def pho4(path: Path) -> Array:
    size = 4**10
    pq = import_module("pyarrow.parquet")
    from scipy.special import digamma

    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "4fe5a39d1999e05d9e2969098cbdb4e31a694c3f1ab7d94be638f765963b3006"
    ):
        raise ValueError("Unexpected Pho4 release")
    table = pq.read_table(path, columns=["sequence", "replicate_id", "bound_count", "input_count"])
    codes = np.full(256, -1, dtype=np.int32)
    codes[list(b"ACGT")] = np.arange(4)
    text = table["sequence"].combine_chunks()
    digits = codes[np.frombuffer(text.buffers()[2], dtype=np.uint8)].reshape(-1, 10)
    if digits.min() < 0 or len(digits) != len(text):
        raise ValueError("Invalid Pho4 sequence")
    ids = digits @ (4 ** np.arange(9, -1, -1, dtype=np.int32))
    rep = table["replicate_id"].to_numpy().astype(np.int32) - 1
    index = rep * size + ids
    assert np.bincount(index).max() == 1 and np.bincount(ids, minlength=size).min() >= 1
    bound = np.bincount(ids, weights=table["bound_count"].to_numpy(), minlength=size)
    raw = np.zeros(4 * size, dtype=np.int32)
    raw[index] = table["input_count"].to_numpy()
    inputs = raw.reshape(4, size)
    np.testing.assert_array_equal(inputs[2], inputs[3])
    total = inputs[:3].sum(0)
    # Only the score ordering matters. Library normalization adds a common offset.
    return digamma(bound + 1) - digamma(total + 1)


def split_order(seed: int, length: int) -> tuple[IntArray, int]:
    """Only identities affect the permutation. Reserve its upper half for evaluation."""
    size = 4**length
    ids = np.arange(size, dtype=np.int32)
    rc = np.zeros_like(ids)
    for j in range(length):
        rc = 4 * rc + (3 - ((ids >> (2 * j)) & 3))
    groups = np.minimum(ids, rc)
    order = np.random.default_rng(seed).permutation(np.unique(groups))
    rank = np.empty_like(ids)
    rank[order] = np.arange(len(order))
    return rank[groups], len(order)


def one_hot(ids: IntArray, length: int) -> np.ndarray:
    tokens = (ids[:, None] // (4 ** np.arange(length - 1, -1, -1))) & 3
    return np.eye(4, dtype=np.float32)[tokens].reshape(len(ids), 4 * length)


def balanced(ids: IntArray, labels: IntArray, n: int, rng: np.random.Generator) -> IntArray:
    """Alternate high and low training examples without replacement."""
    # For the assay, orientations have separate measurements. Keep both in the same split.
    if n < 2 or n % 2:
        raise ValueError("Expected a positive even panel size")
    pools = [ids[labels == sign] for sign in (1, -1)]
    if min(map(len, pools)) < n // 2:
        raise ValueError("Insufficient examples of one class")
    return np.column_stack([rng.permutation(p)[: n // 2] for p in pools]).ravel()


def encode(model: nn.Sequential, ids: IntArray) -> Array:
    """Independent orientations. The replicate data need not have identical scores."""
    first = model[0]
    assert isinstance(first, nn.Linear)
    with torch.no_grad():
        h = model[:-1](torch.from_numpy(one_hot(ids, first.in_features // 4))).numpy()
    return np.column_stack([h, np.ones(len(h))])


def pretrain(
    ids: IntArray, labels: IntArray, seed: int, length: int, steps: int = 25, batch: int = 4096
) -> nn.Sequential:
    rng = np.random.default_rng([seed, 17])
    if batch % 2 or batch < 2:
        raise ValueError("Pretraining batch size must be positive and even")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(4 * length, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    groups = [ids[labels == y] for y in (1, -1)]
    y = torch.arange(batch) < batch // 2
    for _ in range(steps):
        subset = np.concatenate([rng.choice(g, batch // 2) for g in groups])
        logits = net(torch.from_numpy(one_hot(subset, length))).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y.float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def training_split(values: Array, seed: int, length: int):
    """Fit the label threshold and the encoder on the measured quarter only."""
    rank, groups = split_order(seed, length)
    train = np.flatnonzero(rank < groups // 4)
    test = np.flatnonzero(rank >= groups // 2)
    cutoff = np.quantile(values[train], 0.90)
    y = np.where(values[train] > cutoff, 1, -1).astype(np.int8)
    anchors = balanced(train, y, 1024, np.random.default_rng([seed, 23]))
    model = pretrain(train, y, seed, length)
    head = nn.utils.parameters_to_vector(model[-1].parameters()).detach().double().numpy()
    return train, y, anchors, model, head, test, cutoff
