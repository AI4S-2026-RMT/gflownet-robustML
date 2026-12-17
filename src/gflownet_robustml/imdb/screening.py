"""Select benchmark reviews that the substitutions can actually affect.

In a random sample of 64 reviews (``experiment=imdb_random``), two carry about 98% of the squared
robust-gradient norm, so a comparison there would rest on two reviews. Screening
scores, with the frozen checkpoint, the clean review and every *single* substitution of every
review in the pool (about 30 forward passes per review), and ranks reviews by their most
damaging single substitution. Per label, the ``vulnerable_per_label`` highest-ranked reviews are
kept, plus ``random_per_label`` reviews drawn uniformly from the rest, so results can be reported
on both strata.

Single substitutions are only a proxy: combinations can flip a review that no single change
flips. Screening uses the starting head only; later heads on the benchmark path differ.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import Review
from .device import resolve_device
from .encoder import model_digest


@dataclass(frozen=True)
class Screen:
    file: str
    label: int
    clean_loss: float
    max_single_loss: float  # most damaging single substitution
    flips: bool  # some single substitution is misclassified (loss above log 2)


def single_substitution_states(review: Review) -> np.ndarray:
    """The clean review followed by every single substitution, ``(1 + sum(alternatives), d)``."""
    rows = [np.zeros(len(review.sites), dtype=int)]
    for site, options in enumerate(review.choices):
        for option in range(1, len(options)):
            x = np.zeros(len(review.sites), dtype=int)
            x[site] = option
            rows.append(x)
    return np.array(rows)


def within_token_limit(reviews: list[Review], bert: Path, limit: int) -> list[Review]:
    """The reviews whose longest possible variant has at most ``limit`` WordPiece tokens.

    The longest variant puts the alternative with the most tokens at every site, ignoring the
    edit cap, so the bound is conservative. Needed for pools of longer reviews: BERT cannot
    score a variant beyond its position limit, and truncating would change the scored text.
    """
    transformers = import_module("transformers")
    tokenizer = transformers.BertTokenizerFast.from_pretrained(str(bert), local_files_only=True)
    kept = []
    for review in reviews:
        words = list(review.words)
        for site, options in zip(review.sites, review.choices, strict=True):
            words[site] = max(options, key=lambda w: len(tokenizer.tokenize(w)))
        if len(tokenizer(" ".join(words)).input_ids) <= limit:
            kept.append(review)
    return kept


def screen(reviews: list[Review], bert: Path, device: str, batch: int = 32) -> list[Screen]:
    """Score the clean review and its single substitutions with the frozen checkpoint."""
    transformers = import_module("transformers")
    device = resolve_device(device)
    tokenizer = transformers.BertTokenizerFast.from_pretrained(str(bert), local_files_only=True)
    model = (
        transformers.BertForSequenceClassification.from_pretrained(
            str(bert), local_files_only=True, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    result = []
    with torch.inference_mode():
        for review in reviews:
            texts = [review.render(x) for x in single_substitution_states(review)]
            losses = []
            for start in range(0, len(texts), batch):
                tokens = tokenizer(texts[start : start + batch], padding=True, return_tensors="pt")
                logits = model(**tokens.to(device)).logits
                labels = torch.full((len(logits),), review.label, device=device)
                losses.append(F.cross_entropy(logits, labels, reduction="none").float().cpu())
            loss = torch.cat(losses).numpy().astype(float)
            single = float(loss[1:].max()) if len(loss) > 1 else -math.inf
            result.append(
                Screen(review.file, review.label, float(loss[0]), single, single > math.log(2))
            )
    return result


def cached_screen(reviews: list[Review], assets: Path, device: str) -> list[Screen]:
    """:func:`screen`, cached under ``feature-cache/`` and keyed by the reviews and checkpoint."""
    key = hashlib.sha256(
        json.dumps([[asdict(r) for r in reviews], model_digest(assets / "bert")]).encode()
    ).hexdigest()[:20]
    path = assets / "feature-cache" / f"screen-{key}.json"
    if path.exists():
        return [Screen(**row) for row in json.loads(path.read_text())]
    result = screen(reviews, assets / "bert", device)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(s) for s in result]))
    return result


def select(
    reviews: list[Review],
    screens: list[Screen],
    vulnerable_per_label: int,
    random_per_label: int,
    rng: np.random.Generator,
) -> tuple[list[Review], list[str]]:
    """Per label, the most vulnerable reviews plus a uniform sample of the rest.

    Returns the selected reviews (vulnerable first, then random, labels interleaved in pool
    order) and the stratum of each (``"vulnerable"`` or ``"random"``).
    """
    chosen: dict[int, str] = {}
    for label in (0, 1):
        members = [i for i, r in enumerate(reviews) if r.label == label]
        ranked = sorted(members, key=lambda i: -screens[i].max_single_loss)
        if len(ranked) < vulnerable_per_label + random_per_label:
            raise ValueError(f"label {label}: only {len(ranked)} reviews in the pool")
        for i in ranked[:vulnerable_per_label]:
            chosen[i] = "vulnerable"
        rest = ranked[vulnerable_per_label:]
        for i in rng.choice(rest, size=random_per_label, replace=False):
            chosen[int(i)] = "random"
    order = [i for i in range(len(reviews)) if chosen.get(i) == "vulnerable"]
    order += [i for i in range(len(reviews)) if chosen.get(i) == "random"]
    return [reviews[i] for i in order], [chosen[i] for i in order]
