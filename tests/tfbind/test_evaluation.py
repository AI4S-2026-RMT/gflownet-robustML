import numpy as np
import pytest

from gflownet_robustml.tfbind import evaluation


def test_shells_match_direct_distances():
    digits = (np.arange(256)[:, None] // (4 ** np.arange(4))) % 4
    distances = (digits[:, None] != digits).sum(axis=2)
    values = np.random.default_rng(1).normal(size=len(digits))
    for k, total in enumerate(evaluation.shells(values, 3), 1):
        np.testing.assert_allclose(total, (distances == k) @ values, atol=1e-12)


@pytest.mark.parametrize("radius", [1, 2, 3])
def test_held_out_against_pairwise_enumeration(radius):
    rng = np.random.default_rng(4)
    ids, test = np.split(rng.permutation(256)[:150], [82])
    y, labels = rng.choice([-1, 1], len(ids)), rng.choice([-1, 1], len(test))
    scores = rng.normal(size=len(test))
    correct = labels * scores > 0
    ev = evaluation.HeldOut(ids, y, test, labels, 2, 0.125, radius, length=4)
    metrics = ev.metrics(scores)
    digits = (np.arange(256)[:, None] // (4 ** np.arange(4))) % 4
    distance = (digits[test, None] != digits).sum(axis=2)
    d = distance[:, test]
    for target, sign in (("p", 1), ("n", -1)):
        select = labels == sign
        same = select[:, None] & select
        for k in range(1, radius + 1):
            for src, s in (("p", 1), ("n", -1)):
                edges = (distance[:, ids] == k) & (y == s) & select[:, None]
                assert metrics[f"edges_{src}{target}_{k}"] == edges.sum()
                assert metrics[f"{src}{target}_{k}"] == pytest.approx(
                    correct[edges.nonzero()[0]].mean()
                )
            allowed = same & (d <= k)
            eligible = allowed.sum(1) > 1
            strict = (correct | ~allowed).all(1)
            assert metrics[f"strict_{target}_{k}"] == pytest.approx(strict[eligible].mean())
        loss = np.logaddexp(0, -scores * labels)
        prior = np.exp(-2.0 * d[select]) * same[select] * (d[select] <= radius)
        risk = 0.25 * np.log((prior @ np.exp(4 * loss)) / prior.sum(1))
        assert metrics[f"risk_{target}_{radius}"] == pytest.approx(risk.mean())
    with pytest.raises(ValueError, match="overlap"):
        evaluation.HeldOut(ids, y, ids, y, 2, 0.125, radius, length=4)
