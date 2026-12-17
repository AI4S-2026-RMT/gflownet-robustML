"""One shared frozen-encoder pass per legal review variant; retain the exact two-logit head."""

from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from .data import Review
from .device import resolve_device


def encode(
    reviews: list[Review], directory: Path, device: str = "cpu", batch_size: int = 12
) -> tuple[list[np.ndarray], np.ndarray]:
    """Pooled features (plus an intercept column) of every legal variant, and the head ``theta``.

    ``device="auto"`` uses CUDA, then Apple's MPS, when available. The check that
    ``phi @ theta`` equals the checkpoint's logit difference is loosened on accelerators, whose
    float32 kernels differ.
    """
    device = resolve_device(device)
    tolerance = 1e-5 if device == "cpu" else 2e-4
    transformers = import_module("transformers")  # the `imdb` dependency group is optional
    tokenizer = transformers.BertTokenizerFast.from_pretrained(
        str(directory), local_files_only=True
    )
    model = transformers.BertForSequenceClassification.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True
    ).eval()
    weights = model.classifier.weight.detach().numpy()
    bias = model.classifier.bias.detach().numpy()
    theta = np.r_[weights[1] - weights[0], bias[1] - bias[0]].astype(np.float64)
    limit = int(model.config.max_position_embeddings)
    model = model.to(device)
    bert, head = model.bert, model.classifier
    features = []
    with torch.inference_mode():
        for review in reviews:
            texts = [review.render(x) for x in review.states()]
            batches = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                tokens = tokenizer(batch, padding=True, return_tensors="pt")
                # Refuse rather than truncate: a truncated variant would not be the scored text.
                if tokens.input_ids.shape[1] > limit:
                    raise ValueError(f"Review exceeds BERT's {limit}-token limit")
                pooled = bert(**tokens.to(device)).pooler_output
                logits = head(pooled).cpu().numpy()
                pooled = pooled.cpu().numpy()
                phi = np.column_stack([pooled, np.ones(len(pooled))])
                np.testing.assert_allclose(phi @ theta, logits[:, 1] - logits[:, 0], atol=tolerance)
                batches.append(phi)
            features.append(np.concatenate(batches))
    return features, theta


def model_digest(directory: Path) -> dict[str, str]:
    """SHA-256 of the checkpoint files, to key the caches and record the model."""
    hashes = {}
    for name in ("model.safetensors", "config.json", "tokenizer.json", "vocab.txt"):
        with (directory / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes
