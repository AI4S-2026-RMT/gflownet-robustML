"""Load original train/test reviews with the complete published per-position candidate lists."""

from __future__ import annotations

import hashlib
import math
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from .data import Review, _ReadCache, _signature


def sample_split(assets: Path, split: str, per_label: int, seed: int, exclude: set[str]):
    """Sample balanced reviews without using the predictor or filtering by length or editability."""
    if split not in {"train", "test"} or per_label < 1:
        raise ValueError("Expected train/test and a positive sample size")
    cache = assets / "filtered.zip"
    with cache.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != (
            "07421988ef91c7f49d95d8c86e8f7abb4a28206bba96e0dcc0ef537e261a4b78"
        ):
            raise ValueError("Unexpected synonym archive")
    member = "train" if split == "train" else "dev"
    with zipfile.ZipFile(cache) as z, z.open(f"IMDB/synonyms_{member}.pkl") as f:
        cached = _ReadCache(f).load()
    lookup = {_signature(t): i for i, t in cached._idx_to_sent_dict.items()}
    pool = []
    with tarfile.open(assets / "imdb.tgz", "r:gz") as archive:
        for record in archive:
            m = re.fullmatch(rf"imdb/{split}/(pos|neg)/\d+_\d+\.txt", record.name)
            if m:
                f = archive.extractfile(record)
                assert f is not None
                sig = _signature(f.read().decode())
                if sig in lookup and sig not in exclude:
                    pool.append((record.name, int(m[1] == "pos"), lookup[sig]))
    pool.sort()
    result = []
    counts = [0, 0]
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(pool)):
        name, y, idx = pool[i]
        text = cached._idx_to_sent_dict[idx]
        sig = _signature(text)
        if counts[y] >= per_label or sig in exclude:
            continue
        words = text.split()
        sites, choices = [], []
        for j, options in sorted(cached._idx_to_syns_dict[idx].items()):
            distinct = list(dict.fromkeys([words[j], *options]))
            if len(distinct) > 1:
                sites.append(j)
                choices.append(distinct)
        result.append(Review(name, y, words, sites, choices, math.ceil(len(words) / 10)))
        counts[y] += 1
        exclude.add(sig)
        if min(counts) == per_label:
            return result
    raise ValueError(f"{split}: only {counts} reviews available with aligned candidate lists")
