import numpy as np
import pytest
from scipy.special import softmax

from gflownet_robustml.samplers import CategoricalGFlowNetSampler
from gflownet_robustml.tfbind.data import split_order
from gflownet_robustml.tfbind.panel import Exact, Panel, Prefix, edits
from gflownet_robustml.tfbind.sampling import Prior, proposal

IDS = np.array([0, 1, 3, 5, 7, 12, 14, 17, 21, 33, 45, 61, 652, 210000, 1048574, 1048575])
Y = np.array([1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1])
X = np.random.default_rng(77).normal(size=(len(IDS), 4))
THETA = np.array([0.1, 0.45, -0.6, 0.3])


def tiny(radius=2, length=10):
    ids = IDS % (4**length)
    return Panel(ids, Y, X, ids[[0, 1, 6, 12, 14]], radius, 2.0, 0.125, length)


@pytest.mark.parametrize("length", [8, 10])
def test_identity_grouping(length):
    rank, count = split_order(1, length)
    assert count == (4**length + 4 ** (length // 2)) // 2
    examples = np.arange(0, 4**length, 97)
    powers = 4 ** np.arange(length - 1, -1, -1)
    tokens = (examples[:, None] // powers) & 3
    rc = (3 - tokens[:, ::-1]) @ powers
    np.testing.assert_array_equal(rank[examples], rank[rc])
    assert np.unique(rank).size == count


@pytest.mark.parametrize(
    "length, radius, count", [(8, 2, 277), (8, 3, 1789), (10, 1, 31), (10, 2, 436), (10, 3, 3676)]
)
def test_masked_sampler_probabilities_and_exact_gradient(length, radius, count):
    assert len(np.unique(edits(radius, length))) == count
    p = tiny(radius, length)
    prefix = Prefix(p)
    policy = CategoricalGFlowNetSampler(p, np.random.default_rng(21), valid_options=prefix.options)
    truth = Exact(p).gradient(THETA)
    counts = np.full(len(p.anchors), 30000)
    ids, _, _ = proposal(Prior(p), np.random.default_rng(22), counts)
    draws = ids.reshape(len(p.anchors), -1)
    for i, anchor in enumerate(p.anchors):
        tokens = (((IDS % 4**length) ^ anchor)[:, None] // p.powers) & 3
        distances = np.count_nonzero(tokens, axis=1)
        allowed = (distances <= radius) & (p.y[p.start[i]] == Y)
        indices = np.flatnonzero(allowed)
        logq = policy.log_probability(np.full(len(indices), i), tokens[allowed])
        assert np.exp(logq).sum() == pytest.approx(1.0, abs=1e-6)
        frequencies = (draws[i, :, None] == indices).mean(0)
        np.testing.assert_allclose(
            frequencies, softmax(-distances[allowed] / (length * 0.125)), atol=0.012
        )
        margin = Y[allowed] * (X[allowed] @ THETA)
        w = softmax(4 * np.logaddexp(0.0, -margin) - distances[allowed] / (length * 0.125))
        expected = (w * (-Y[allowed]) / (1 + np.exp(margin))) @ X[allowed]
        np.testing.assert_allclose(truth[i], expected, atol=1e-12)


def test_unmeasured_and_changed_endpoints_are_rejected():
    p = tiny()
    for candidate in [1, 2, 21]:
        with pytest.raises(ValueError):
            p.endpoints(np.array([0]), ((candidate // p.powers) & 3)[None, :])


def test_invalid_path_has_zero_probability():
    p = tiny()
    policy = CategoricalGFlowNetSampler(
        p, np.random.default_rng(42), valid_options=Prefix(p).options
    )
    invalid = np.full((1, 10), 3)
    assert np.isneginf(policy.log_probability(np.array([0]), invalid)[0])
