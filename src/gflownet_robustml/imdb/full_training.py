"""End-to-end BERT robust training on the full published IMDB substitution supports."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from scipy.special import softmax
from torch.nn import functional as F

from .full_data import sample_split
from .full_space import EditSpace, WordFlow


class Predictor:
    def __init__(self, cfg: DictConfig):
        transformers = import_module("transformers")
        directory = str(Path(cfg.assets) / "bert")
        self.device = cfg.device
        if self.device == "auto":
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.limit = cfg.max_tokens
        self.tokenizer = transformers.BertTokenizerFast.from_pretrained(
            directory, local_files_only=True
        )
        # Disable dropout in the predictor: sampler scores and gradients refer to the same loss.
        self.net = (
            transformers.BertForSequenceClassification.from_pretrained(
                directory, local_files_only=True, use_safetensors=True
            )
            .eval()
            .to(self.device)
        )
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=cfg.learning_rate)
        self.forward_rows = self.backward_rows = 0

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()

    def logits(self, texts: list[str]):
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.limit, return_tensors="pt"
        ).to(self.device)
        return self.net(**inputs).logits

    def losses(self, space, x):
        with torch.no_grad():
            logits = self.logits([space.review.render(s) for s in x])
            labels = torch.full((len(x),), space.review.label, device=self.device)
            loss = F.cross_entropy(logits, labels, reduction="none")
        self.forward_rows += len(x)
        return loss.cpu().numpy().astype(float)

    def update(self, examples):
        self.optimizer.zero_grad()
        for space, xs, weights in examples:
            logits = self.logits([space.review.render(x) for x in xs])
            y = torch.full((len(xs),), space.review.label, device=self.device)
            loss = F.cross_entropy(logits, y, reduction="none")
            w = torch.as_tensor(weights, dtype=loss.dtype, device=self.device)
            ((w * loss).sum() / len(examples)).backward()
            self.forward_rows += len(xs)
            self.backward_rows += len(xs)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optimizer.step()


def evaluate(predictor, test, panel):
    # Identical random variants and originals at every checkpoint, including for baseline.
    per_review = []
    with torch.inference_mode():
        for space, x in zip(test, panel, strict=True):
            texts = [space.review.render(s) for s in x]
            logits = torch.cat(
                [predictor.logits(texts[i : i + 4]).cpu() for i in range(0, len(x), 4)]
            )
            loss = F.cross_entropy(
                logits, torch.full((len(x),), space.review.label), reduction="none"
            )
            correct = logits.argmax(1) == space.review.label
            per_review.append(
                (correct[0].item(), correct.all().item(), loss[0].item(), loss.max().item())
            )
    return np.asarray(per_review, dtype=float)


def run(cfg: DictConfig, output_dir: Path):
    c = cfg.experiment
    if (
        min(c.lam, c.epsilon, c.samples, c.epochs, c.batch_reviews, c.eval_draws, c.sampler_updates)
        <= 0
    ):
        raise ValueError("Budgets, transport strength and temperature must be positive")
    if (output_dir / "checkpoints.csv").exists():
        raise FileExistsError("Select a new run directory to preserve existing results")
    seen: set[str] = set()
    # Select held-out observations first so varying training size never changes evaluation.
    sets = {}
    for split, n in (("test", c.test_per_label), ("train", c.train_per_label)):
        reviews = sample_split(Path(c.assets), split, n, int(c.seed) + (split == "test"), seen)
        (output_dir / f"{split}.json").write_text(json.dumps([asdict(r) for r in reviews]))
        sets[split] = [EditSpace(r, c.epsilon) for r in reviews]
    train, test = sets["train"], sets["test"]
    eval_rng = np.random.default_rng([c.seed, 11])
    panel = [np.vstack((s.clean, s.draw(eval_rng, c.eval_draws))) for s in test]
    np.savez_compressed(output_dir / "evaluation_panel.npz", *panel)
    order_rng = np.random.default_rng([c.seed, 12])
    orders = [order_rng.permutation(len(train)) for _ in range(c.epochs)]
    methods = ["importance", "metropolis", "gflownet"]
    with (output_dir / "checkpoints.csv").open("w", newline="") as handle:
        writer = None
        for method in methods:
            start = time.perf_counter()
            model = Predictor(c)
            rng = np.random.default_rng([c.seed, 13])
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(c.seed))
                flow = WordFlow() if method == "gflownet" else None
            flow_opt = (
                torch.optim.Adam(flow.parameters(), lr=c.flow_learning_rate) if flow else None
            )
            states = {}
            model.sync()
            elapsed = time.perf_counter() - start
            for epoch in range(c.epochs + 1):
                if epoch == 0 and method != methods[0]:
                    result = np.load(output_dir / "initial_eval.npy")
                else:
                    result = evaluate(model, test, panel)
                    if epoch == 0:
                        np.save(output_dir / "initial_eval.npy", result)
                np.save(output_dir / f"{method}_epoch{epoch}_eval.npy", result)
                row = dict(
                    method=method,
                    epoch=epoch,
                    device=model.device,
                    train_reviews=epoch * len(train),
                    clean_accuracy=result[:, 0].mean(),
                    panel_accuracy=result[:, 1].mean(),
                    clean_loss=result[:, 2].mean(),
                    panel_max_loss=result[:, 3].mean(),
                    forward_rows=model.forward_rows,
                    backward_rows=model.backward_rows,
                    train_seconds=elapsed,
                )
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                print(row, flush=True)
                if epoch == c.epochs:
                    break
                start = time.perf_counter()
                for k in range(0, len(train), c.batch_reviews):
                    batch = []
                    for idx in orders[epoch][k : k + c.batch_reviews]:
                        s = train[idx]
                        w = np.full(c.samples, 1 / c.samples)
                        scale = c.lam * c.epsilon
                        if method == "importance":
                            x = s.draw(rng, c.samples)
                            w = softmax(model.losses(s, x) / scale)
                        elif method == "metropolis":
                            # Independence MH with transport prior proposals; prior cancels.
                            x = states[idx] if idx in states else s.draw(rng, c.samples)
                            loss = model.losses(s, x)
                            for _ in range(c.sampler_updates):
                                prop = s.draw(rng, c.samples)
                                new = model.losses(s, prop)
                                accept = np.log(rng.random(c.samples)) < (new - loss) / scale
                                x = np.where(accept[:, None], prop, x)
                                loss = np.where(accept, new, loss)
                            states[idx] = x
                        else:
                            assert flow is not None and flow_opt is not None
                            for _ in range(c.sampler_updates):
                                bias, normalizer = flow(s)
                                x = s.draw(rng, c.samples, bias.detach().numpy())
                                score = model.losses(s, x) / scale + s.log_prior(x)
                                target = torch.as_tensor(score, dtype=bias.dtype)
                                residual = normalizer + s.log_policy(x, bias) - target
                                flow_opt.zero_grad()
                                residual.square().mean().backward()
                                torch.nn.utils.clip_grad_norm_(flow.parameters(), 10.0)
                                flow_opt.step()
                            with torch.no_grad():
                                bias, _ = flow(s)
                                x = s.draw(rng, c.samples, bias.numpy())
                        batch.append((s, x, w))
                    model.update(batch)
                model.sync()
                elapsed += time.perf_counter() - start
            model.net.save_pretrained(output_dir / method, safe_serialization=True)
            if flow is not None:
                torch.save(flow.state_dict(), output_dir / "wordflow.pt")
            del model
