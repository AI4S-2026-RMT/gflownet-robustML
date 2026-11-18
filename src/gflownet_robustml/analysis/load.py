"""Read every `metrics.csv` below a directory (e.g. a hydra `multirun/` folder)."""

from __future__ import annotations

import csv
from pathlib import Path

Row = dict[str, str | float]

_TEXT = {"method"}


def load_metrics(root: Path) -> list[Row]:
    """All rows of all `metrics.csv` files under ``root``; numeric columns become floats.

    Files are read in sorted path order so the result does not depend on the file system.
    Raises if nothing is found, since an empty analysis is almost always a wrong path.
    """
    paths = sorted(root.rglob("metrics.csv"))
    if not paths:
        raise FileNotFoundError(f"no metrics.csv found under {root}")
    rows: list[Row] = []
    for path in paths:
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                rows.append({k: v if k in _TEXT else float(v) for k, v in raw.items()})
    return rows
