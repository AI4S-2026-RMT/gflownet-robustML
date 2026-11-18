"""One shared frozen-encoder pass per legal review variant; retain the exact two-logit head."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import Review


def encode(reviews: list[Review], directory: Path) -> tuple[list[np.ndarray], np.ndarray]:
    # The IMDB dependency group is optional for the ordinary benchmark and CI.
    from importlib import import_module

    transformers = import_module("transformers")

    tokenizer = transformers.BertTokenizerFast.from_pretrained(
        str(directory), local_files_only=True
    )
    model = transformers.BertForSequenceClassification.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True
    ).eval()
    weights = model.classifier.weight.detach().numpy()
    bias = model.classifier.bias.detach().numpy()
    theta = np.r_[weights[1] - weights[0], bias[1] - bias[0]].astype(np.float64)
    features = []
    with torch.inference_mode():
        for review in reviews:
            texts = [review.render(x) for x in review.states()]
            batches = []
            for start in range(0, len(texts), 12):
                tokens = tokenizer(texts[start : start + 12], padding=True, return_tensors="pt")
                if tokens.input_ids.shape[1] > 480:
                    raise ValueError("Review exceeds the pilot token limit")
                pooled = model.bert(**tokens).pooler_output
                phi = np.column_stack([pooled.numpy(), np.ones(len(pooled))])
                logits = model.classifier(pooled).numpy()
                np.testing.assert_allclose(phi @ theta, logits[:, 1] - logits[:, 0], atol=1e-5)
                batches.append(phi)
            features.append(np.concatenate(batches))
    return features, theta
