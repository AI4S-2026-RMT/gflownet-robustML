# Medium IMDB gradient benchmark

This benchmark keeps the exact reference of the [pilot](imdb_restricted.md) but enlarges
each review's substitution space roughly twentyfold. The question is whether the
samplers separate once draws no longer nearly enumerate each review's variants.

## Setup

Data selection, the frozen IMDB-trained BERT, the logistic head and the target follow the
pilot. Each of 24 test-split reviews (12 per label, 89–154 words) has 8 editable sites
with up to 3 approved alternatives, and at most 4 replacements. That gives 227–1,135
legal variants per review (median 313; 10,505 in total). BERT encoded every variant once,
which took 395 s on CPU. The features are cached, so all runs below share them.
lambda = 0.25. Each run evaluates six successive heads, with exact robust-gradient steps
of 0.1, and three sampler seeds. The averaged exact gradient's norm falls from 0.80
to 0.22 along this path, so relative errors at later heads are larger.

Methods: uniform importance sampling over the legal support; single-site Metropolis
(8 chains per review, 32 burn-in transitions per head); and three GFlowNets with 64
trajectories per update (shared output block, per-site output blocks, and per-site
reweighted by R / P_w). Stateful samplers run in two modes. "Reuse" keeps chains or
policy across heads. "Fresh" rebuilds them at each head with the same budget.

## Results

The table gives the mean relative error of the averaged gradient over heads 1–5, as the
median over three seeds. Pairs are reuse / fresh.

| eps | Draws S | GFlowNet updates per head | Uniform IS | Metropolis | GFlowNet, shared | GFlowNet, per site | Per site, reweighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 64 | 100 | 1.78% | 4.25 / 5.46% | 3.98 / 4.97% | 1.54 / 2.90% | 1.50 / 1.67% |
| 2 | 64 | 300 | 1.78% | 4.25 / 5.46% | 3.36 / 3.31% | 1.73 / 1.76% | 1.92 / 1.74% |
| 2 | 256 | 100 | 0.79% | 2.87 / 2.79% | 5.08 / 4.22% | 2.06 / 2.19% | 1.22 / 0.82% |
| 2 | 256 | 300 | 0.79% | 2.87 / 2.79% | 4.37 / 4.18% | 1.01 / 1.96% | 0.78 / 0.84% |
| 1 | 64 | 300 | 1.96% | 3.62 / 3.37% | 5.67 / 6.79% | 2.40 / 1.60% | 1.94 / 1.32% |
| 0.5 | 64 | 300 | 3.23% | 2.86 / 2.68% | 9.26 / 9.54% | 1.67 / 1.58% | 1.32 / 1.41% |

Cumulative head-loss queries after six heads:

| Method | Queries |
|---|---|
| Uniform IS | 9,216 at S=64; 36,864 at S=256 |
| Metropolis | 23,000–26,000 at S=64; about 36,000 at S=256 |
| GFlowNets, 100 updates per head | 38,544 |
| GFlowNets, 300 updates per head | 115,344 |
| Reweighting, added on top | 6 × 24 × S |
| Exact enumeration | 63,030 |

**One output block per site is clearly better than a shared block.** The shared design is
2–6x less accurate, and the gap widens as the target sharpens (eps=0.5: 9.3% against
1.7%). The policy's total-variation distance to the exact distribution confirms this.
At the last head with reuse and 300 updates, it is 0.026–0.033 per site against
0.047–0.058 shared.

**Sharper targets hurt uniform IS, not the GFlowNet.** At eps=0.5, uniform IS rises to
3.2%, and its weighted sample's total variation is 0.85. The per-site GFlowNet stays
near 1.6%, or 1.3–1.4% reweighted.

**Reuse improves the policy, not yet the gradient.** At equal per-head budgets, reuse
lowers the per-site policy's total-variation distance at the last head in 14–15 of
15 paired comparisons in every configuration (11–15 of 15 for the shared design). With
300 updates the distance is 1.4–4.7x lower: 0.026–0.033 against 0.046–0.121. The gradient errors do not show a consistent
reuse benefit, because with 64–256 draws per review sampling noise dominates once the
policy is this close. Metropolis reuse also gives no consistent gain.

**No compute advantage yet.** Per head-loss query, uniform IS remains competitive at
eps >= 1, and the GFlowNets spend 1–13x more queries than IS for similar accuracy. The
GFlowNets with 300 updates per head even exceed the cost of exact enumeration
(63,030 queries). A learned sampler can only pay off when supports are far larger than
the training budget, as in the full substitution space, which has no exact reference.
It also needs the target to be sharp enough that simple proposals fail.

## Interpretation

On real text with exact gradients, the results reproduce the Section 6.1 findings about
the GFlowNet's output design. They also confirm that a retained policy tracks a moving
predictor better than a fresh one at equal cost. They do not yet show that a GFlowNet
estimates the robust gradient more cheaply than simple baselines. Testing that needs
supports beyond enumeration, sharper targets, and a trustworthy reference or a
downstream measure such as robust accuracy after training. Head-loss queries here are
cheap cached evaluations, standing in for BERT forward passes. Times are not reported
because they do not reflect uncached BERT costs.

## Reproduce

Download the assets as in [the pilot](imdb_restricted.md#reproduce), then:

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --group imdb gflownet-robustml -m +experiment=imdb_medium \
  experiment.samples=64,256 experiment.gfn_updates=100,300 \
  hydra.sweep.dir=outputs/imdb-medium/sweep \
  'hydra.sweep.subdir=S${experiment.samples}_u${experiment.gfn_updates}'
uv run --group imdb gflownet-robustml -m +experiment=imdb_medium \
  experiment.samples=64 experiment.gfn_updates=300 experiment.epsilon=0.5,1.0 \
  hydra.sweep.dir=outputs/imdb-medium/sharp \
  'hydra.sweep.subdir=S${experiment.samples}_u${experiment.gfn_updates}_eps${experiment.epsilon}'
```

The first run encodes and caches the features under `outputs/imdb-assets/feature-cache/`.
Each run directory holds the selected reviews, exact probabilities and gradients for all
heads, every estimate and weighted sample, and `metrics.csv`.
