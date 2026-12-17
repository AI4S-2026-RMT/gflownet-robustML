"""Evaluate held-out pairs and neighborhoods without constructing a dense graph."""

import numpy as np

from gflownet_robustml.problems.base import Array, IntArray


def shells(values: np.ndarray, radius: int = 2) -> tuple[np.ndarray, ...]:
    """Sum a vector at each exact Hamming distance, with four options per site.

    Update distances from largest to smallest so a digit is never changed twice.
    Every neighbor contributes once, independently of substitution order.
    """
    if radius not in (1, 2, 3):
        raise ValueError("Choose one, two or three substitutions")
    totals = [values] + [np.zeros_like(values) for _ in range(radius)]
    stride = 1
    while stride < len(values):
        for k in range(radius, 0, -1):
            x = totals[k - 1].reshape(-1, 4, stride)
            y = totals[k].reshape(-1, 4, stride)
            # Add only the other three entries, avoiding cancellation in loss sums.
            for j in range(4):
                y[:, j] += x[:, j - 1] + x[:, j - 2] + x[:, j - 3]
        stride *= 4
    return tuple(totals[1:])


class HeldOut:
    """Evaluate directed train-to-test pairs and held-out same-class neighborhoods."""

    def __init__(
        self,
        ids: IntArray,
        y: IntArray,
        test: IntArray,
        labels: IntArray,
        lam: float,
        eps: float,
        radius: int,
        length: int,
    ):
        if np.intersect1d(ids, test).size:
            raise ValueError("Training and test overlap")
        self.test, self.labels = test, labels
        self.radius = radius
        self.size = 4**length
        self.scale = lam * eps
        self.decay = np.exp(-1 / (length * eps))
        self.origins = {}
        self.support = {}
        for name, sign in (("p", 1), ("n", -1)):
            indicator = np.zeros(self.size, dtype=np.int32)
            indicator[ids[y == sign]] = 1
            self.origins[name] = tuple(count[test] for count in shells(indicator, radius))
            indicator.fill(0)
            indicator[test[labels == sign]] = 1
            self.support[name] = tuple(
                count[test[labels == sign]] for count in shells(indicator, radius)
            )

    def metrics(self, logits: Array) -> dict:
        result = {}
        correct = (logits >= 0) == (self.labels > 0)
        losses = np.logaddexp(0, -self.labels * logits)
        for target, sign in (("p", 1), ("n", -1)):
            select = self.labels == sign
            ids = self.test[select]
            result["accuracy_" + target] = float(correct[select].mean())
            for source, counts in self.origins.items():
                for k, count in enumerate(counts, 1):
                    key = f"{source}{target}_{k}"
                    w = count[select]
                    result["edges_" + key] = int(w.sum())
                    result[key] = float(np.average(correct[select], weights=w))

            misses = np.zeros(self.size, dtype=np.int32)
            misses[ids] = ~correct[select]
            bad = np.zeros(len(ids), dtype=np.int32)
            count = np.zeros_like(bad)
            for k, errors in enumerate(shells(misses, self.radius), 1):
                bad += errors[ids]
                count += self.support[target][k - 1]
                eligible = count > 0
                strict = correct[select] & (bad == 0)
                result[f"eligible_{target}_{k}"] = int(eligible.sum())
                result[f"strict_{target}_{k}"] = float(strict[eligible].mean())

            # Normalizing the prior removes a model-independent constant.
            mass = np.zeros(self.size)
            mass[ids] = np.exp(losses[select] / self.scale)
            total, normalizer = mass[ids], np.ones(len(ids))
            for k, subtotal in enumerate(shells(mass, self.radius), 1):
                total += self.decay**k * subtotal[ids]
                normalizer += self.decay**k * self.support[target][k - 1]
                risk = self.scale * np.log(total / normalizer)
                result[f"risk_{target}_{k}"] = float(risk.mean())
        for k in range(1, self.radius + 1):
            result[f"risk_{k}"] = (result[f"risk_p_{k}"] + result[f"risk_n_{k}"]) / 2
            for name, left, right in (
                ("preserved", "pp", "nn"),
                ("changed", "pn", "np"),
                ("strict", "strict_p", "strict_n"),
            ):
                result[f"{name}_{k}"] = (result[f"{left}_{k}"] + result[f"{right}_{k}"]) / 2
        result["balanced"] = (result["accuracy_p"] + result["accuracy_n"]) / 2
        return result
