"""Restricted IMDb supports from Ivgi and Berant's published, context-filtered cache."""

from __future__ import annotations

import hashlib
import itertools
import math
import pickle
import re
import tarfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

# An extra conservative restriction on the published lists. Each group has the same
# grammatical form. The original per-position filter still decides which pairs exist.
_GROUPS = (
    "film movie picture flick",
    "films movies pictures flicks",
    "cinema film",
    "great excellent superb outstanding terrific wonderful fantastic splendid",
    "awful terrible horrible dreadful atrocious abysmal appalling",
    "bad poor",
    "good fine",
    "enjoyable entertaining fun",
    "boring dull tedious",
    "story tale narrative",
    "stories tales narratives",
    "plot storyline",
    "funny amusing humorous hilarious",
    "beautiful gorgeous lovely",
    "really truly genuinely",
    "very extremely particularly",
    "quite fairly rather",
    "also additionally",
    "however nevertheless nonetheless",
    "although though",
    "perhaps maybe",
    "probably likely",
    "certainly definitely surely",
    "actually really",
    "almost nearly",
    "entirely completely totally wholly",
    "simply merely just",
    "especially particularly",
    "many numerous",
    "liked enjoyed",
    "like enjoy",
    "watch see",
    "watching viewing",
    "strange weird odd unusual",
    "interesting intriguing fascinating",
    "best finest",
    "worst poorest",
    "excellent superb",
    "hard difficult",
    "easy simple",
    "big large",
    "small little",
    "performances portrayals",
    "character protagonist",
    "actor performer",
    "actors performers",
    "ending conclusion",
    "scary frightening terrifying",
    "sad unhappy",
    "original innovative inventive",
    "acting performing",
    "beautifully wonderfully",
)
_ALLOWED: dict[str, set[str]] = {}
for group in _GROUPS:
    for original in group.split():
        _ALLOWED.setdefault(original, set()).update(group.split())


class _Cached:
    _idx_to_sent_dict: dict[int, str]
    _idx_to_syns_dict: dict[int, dict[int, list[str]]]


class _ReadCache(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        return {
            ("attacks.synonyms_utils", "CachedSynonyms"): _Cached,
            ("collections", "defaultdict"): defaultdict,
            ("builtins", "list"): list,
        }[module, name]


def _signature(text: str) -> str:
    return "".join(text.lower().split())


@dataclass
class Review:
    file: str
    label: int
    words: list[str]
    sites: list[int]
    choices: list[list[str]]
    cap: int

    def states(self) -> np.ndarray:
        choices = itertools.product(*(range(len(c)) for c in self.choices))
        return np.array([x for x in choices if np.count_nonzero(x) <= self.cap])

    def render(self, state: np.ndarray) -> str:
        words = self.words.copy()
        for site, choices, action in zip(self.sites, self.choices, state, strict=True):
            words[site] = choices[action]
        return " ".join(words)


def load_reviews(cfg: DictConfig, seed: int) -> list[Review]:
    cached, pool = _matched_test_reviews(cfg)
    rng = np.random.default_rng(seed)
    selected = []
    counts = [0, 0]
    seen = set()
    for i in rng.permutation(len(pool)):
        name, label, idx = pool[i]
        if counts[label] >= cfg.reviews_per_label or idx in seen:
            continue
        review = _restricted(cfg, cached, name, label, idx, rng)
        if review is None:
            continue
        selected.append(review)
        seen.add(idx)
        counts[label] += 1
        if min(counts) == cfg.reviews_per_label:
            return selected
    raise ValueError(f"Insufficient matched reviews: {counts}")


def load_review_pool(cfg: DictConfig, seed: int) -> list[Review]:
    """Every eligible review of the test split, restricted as in :func:`load_reviews`.

    Used to screen reviews before selecting them (:mod:`.screening`). The pool is visited in a
    seeded random order and each review's sites are drawn in that order, so the pool is
    reproducible, but its reviews' sites differ from :func:`load_reviews` with the same seed.
    """
    cached, pool = _matched_test_reviews(cfg)
    rng = np.random.default_rng(seed)
    result, seen = [], set()
    for i in rng.permutation(len(pool)):
        name, label, idx = pool[i]
        if idx in seen:
            continue
        review = _restricted(cfg, cached, name, label, idx, rng)
        if review is not None:
            result.append(review)
            seen.add(idx)
    return result


def _matched_test_reviews(cfg: DictConfig) -> tuple[_Cached, list[tuple[str, int, int]]]:
    """The published cache and the test reviews of eligible length that it covers."""
    assets = Path(cfg.assets)
    cache = assets / "filtered.zip"
    with cache.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != "07421988ef91c7f49d95d8c86e8f7abb4a28206bba96e0dcc0ef537e261a4b78":
        raise ValueError("Expected the published Ivgi-Berant cache archive")
    with zipfile.ZipFile(cache) as z, z.open("IMDB/synonyms_dev.pkl") as f:
        cached: _Cached = _ReadCache(f).load()
    by_text = {_signature(s): i for i, s in cached._idx_to_sent_dict.items()}
    pool: list[tuple[str, int, int]] = []
    with tarfile.open(assets / "imdb.tgz", "r:gz") as archive:
        for member in archive:
            match = re.fullmatch(r"imdb/test/(neg|pos)/\d+_\d+\.txt", member.name)
            if not match:
                continue
            f = archive.extractfile(member)
            assert f is not None
            raw = f.read().decode()
            if cfg.min_words <= len(raw.split()) <= cfg.max_words:
                idx = by_text.get(_signature(raw))
                if idx is not None:
                    pool.append((member.name, int(match[1] == "pos"), idx))
    pool.sort()
    return cached, pool


def _restricted(
    cfg: DictConfig, cached: _Cached, name: str, label: int, idx: int, rng: np.random.Generator
) -> Review | None:
    """The review with ``cfg.sites`` random sites of the lexical subset, or ``None``."""
    words = cached._idx_to_sent_dict[idx].split()
    # Restrict to a conservative lexical subset at distinct word positions.
    choices = {}
    for j, options in sorted(cached._idx_to_syns_dict[idx].items()):
        if not words[j].isalpha():
            continue
        alternatives = sorted(
            {
                w
                for w in options
                if w.lower() in _ALLOWED.get(words[j].lower(), ()) and w.lower() != words[j].lower()
            }
        )
        if alternatives:
            choices[j] = [words[j], *alternatives[: cfg.alternatives]]
    if len(choices) < cfg.sites:
        return None
    sites = sorted(rng.choice(list(choices), cfg.sites, replace=False).tolist())
    candidates = [choices[j] for j in sites]
    if all(len(c) < 3 for c in candidates):
        return None
    cap = min(cfg.max_edits, math.ceil(0.1 * len(words)))
    return Review(name, label, words, sites, candidates, cap)
