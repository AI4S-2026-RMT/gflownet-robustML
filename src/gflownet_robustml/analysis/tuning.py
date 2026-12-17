"""Apply the selection rule of the tuning sweep (header of ``configs/experiment/tune.yaml``).

    uv run python -m gflownet_robustml.analysis.tuning multirun/tune/<date>/<time>

Method labels are ``<method>__<setting>``, with a trailing ``_s<k>`` for the sampling share.
A missing run raises, so that no configuration wins by having skipped a hard instance.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from gflownet_robustml.analysis.load import Row, load_metrics


def score_configurations(rows: list[Row]) -> dict[str, float]:
    """Per label: median over instances of log10 error, averaged over the checkpoints."""
    errors: dict[str, dict[int, dict[tuple, float]]] = defaultdict(lambda: defaultdict(dict))
    instances = set()
    for row in rows:
        instance = (row["d"], row["gamma"], row["tau"], row["seed"])
        instances.add(instance)
        errors[str(row["method"])][int(row["checkpoint"])][instance] = float(row["error_averaged"])

    checkpoints = {c for by_checkpoint in errors.values() for c in by_checkpoint}
    scores = {}
    for label, by_checkpoint in errors.items():
        if any(set(by_checkpoint.get(c, {})) != instances for c in checkpoints):
            raise ValueError(f"incomplete sweep: {label} lacks some instance or checkpoint")
        scores[label] = float(
            np.mean([np.median(np.log10(list(v.values()))) for v in by_checkpoint.values()])
        )
    return scores


def select(scores: dict[str, float]) -> dict[str, str]:
    """The winning label per method; ``gflownet_reweighted`` inherits ``gflownet``'s network."""

    def best(labels: list[str]) -> str:
        return min(labels, key=scores.__getitem__)

    families: dict[str, list[str]] = defaultdict(list)
    for label in scores:
        families[label.split("__")[0]].append(label)
    winners = {family: best(labels) for family, labels in families.items()}
    if "gflownet_reweighted" in families:
        network = winners["gflownet"].split("__")[1].rsplit("_", 1)[0]
        winners["gflownet_reweighted"] = best(
            [x for x in families["gflownet_reweighted"] if f"__{network}_s" in x]
        )
    return winners


def main() -> None:
    scores = score_configurations(load_metrics(Path(sys.argv[1])))
    for family, label in sorted(select(scores).items()):
        print(f"{family:22s} {label:40s} median log10 error {scores[label]:.3f}")


if __name__ == "__main__":
    main()
