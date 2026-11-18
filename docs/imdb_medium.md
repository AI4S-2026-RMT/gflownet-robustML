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
$\lambda=0.25$. Each run evaluates six successive heads, with exact robust-gradient steps
of 0.1, and three sampler seeds. The averaged exact gradient's norm falls from 0.80
to 0.22 along this path, so relative errors at later heads are larger.

All methods are the shared categorical samplers (`samplers/categorical.py`,
`samplers/categorical_gflownet.py`) on a `CachedHeadProblem`:
- importance sampling with the exact uniform proposal over each review's legal edits;
- single-site Metropolis with 8 chains per review, starting at the clean review, with 32
  transitions per head; each proposal sets a site that has alternatives to a different
  option;
- three GFlowNets with one hidden layer of 64 units and 64 trajectories per update: a
  shared output block, per-site output blocks, and per-site reweighted by $R/P_\omega$.

Stateful samplers run in two modes. "Reuse" keeps chains or policy across heads. "Fresh"
rebuilds them at each head with the same budget. Costs are counted by the shared
`CostTracker`.

## Results

The table gives the mean relative error of the averaged gradient over heads 1–5, as the
median over three seeds. Pairs are reuse / fresh.

| $\varepsilon$ | Draws $S$ | GFlowNet updates per head | Uniform IS | Metropolis | GFlowNet, shared | GFlowNet, per site | Per site, reweighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 64 | 100 | 1.63% | 3.12 / 3.05% | 3.69 / 5.41% | 2.01 / 2.38% | 2.09 / 1.68% |
| 2 | 64 | 300 | 1.63% | 3.12 / 3.05% | 3.89 / 5.39% | 1.95 / 2.33% | 1.85 / 1.57% |
| 2 | 256 | 100 | 1.04% | 2.58 / 2.64% | 4.09 / 3.89% | 0.82 / 2.17% | 0.92 / 0.67% |
| 2 | 256 | 300 | 1.04% | 2.58 / 2.64% | 3.90 / 4.08% | 0.93 / 1.43% | 0.64 / 1.16% |
| 1 | 64 | 300 | 2.05% | 3.30 / 3.73% | 5.98 / 8.00% | 1.90 / 2.39% | 1.66 / 1.84% |
| 0.5 | 64 | 300 | 4.60% | 2.92 / 3.66% | 9.29 / 10.34% | 1.73 / 2.31% | 1.64 / 1.45% |

Cumulative head-loss queries after six heads:

| Method | Queries |
|---|---|
| Uniform IS | 9,216 at $S=64$; 36,864 at $S=256$ |
| Metropolis | 40,000–47,000 at $S=64$; about 63,000 at $S=256$ |
| GFlowNets, 100 updates per head | 38,544 |
| GFlowNets, 300 updates per head | 115,344 |
| Reweighting, added on top | $6\times 24\times S$ |
| Exact enumeration | 63,030 |

**One output block per site is clearly better than a shared block.** With reuse, the
shared design is 2–5$\times$ less accurate, and the gap widens as the target sharpens
($\varepsilon=0.5$: 9.3% against 1.7%). The policy's total-variation distance to the exact
distribution confirms this. At the last head with reuse and 300 updates, it is
0.025–0.050 per site against 0.045–0.060 shared.

**Sharper targets hurt uniform IS more than the GFlowNet.** At $\varepsilon=0.5$, uniform IS rises
to 4.6%, and its weighted sample's total variation is 0.81. The per-site GFlowNet stays
near 1.7%, or 1.5–1.6% reweighted. Metropolis gives 2.9–3.7%.

**Reuse improves the policy, and the unweighted GFlowNet's gradients.** At equal per-head
budgets, reuse lowers the per-site policy's total-variation distance at the last head in
13–15 of 15 paired comparisons in every configuration (10–15 of 15 for the shared design).
With 300 updates the distance is 1.6–4$\times$ lower: 0.025–0.050 against 0.040–0.104. For the
unweighted per-site GFlowNet, reuse also lowers the path-mean gradient error in all six
configurations, by 1.2–2.6$\times$. For the reweighted variant the effect is mixed: reweighting
already corrects most of a fresh policy's bias, and sampling noise dominates. Metropolis
reuse gives no consistent gain.

**No compute advantage yet.** Per head-loss query, uniform IS remains competitive at
$\varepsilon\geq 1$, and the GFlowNets spend 1–13$\times$ more queries than IS for similar accuracy. The
GFlowNets with 300 updates per head even exceed the cost of exact enumeration
(63,030 queries). A learned sampler can only pay off when supports are far larger than
the training budget, as in the full substitution space, which has no exact reference.
It also needs the target to be sharp enough that simple proposals fail.

## Interpretation

On real text with exact gradients, the results reproduce the Section 6.1 findings about
the GFlowNet's output design. They also confirm that a retained policy tracks a moving
predictor better than a fresh one at equal cost. Results from the first,
IMDB-specific implementation (`outputs/imdb-medium/sweep`, `sharp`) agree within
sampling noise. They do not yet show that a GFlowNet
estimates the robust gradient more cheaply than simple baselines. Testing that needs
supports beyond enumeration, sharper targets, and a trustworthy reference or a
downstream measure such as robust accuracy after training. The
[large benchmark](imdb_large.md) takes the first two steps while keeping exact gradients.
Head-loss queries here are
cheap cached evaluations, standing in for BERT forward passes. Times are not reported
because they do not reflect uncached BERT costs.

## Reproduce

Download the assets as in [the pilot](imdb_restricted.md#reproduce), then:

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --group imdb gflownet-robustml -m +experiment=imdb_medium \
  experiment.samples=64,256 experiment.gfn_updates=100,300 \
  hydra.sweep.dir=outputs/imdb-medium/sweep-v2 \
  'hydra.sweep.subdir=S${experiment.samples}_u${experiment.gfn_updates}'
uv run --group imdb gflownet-robustml -m +experiment=imdb_medium \
  experiment.samples=64 experiment.gfn_updates=300 experiment.epsilon=0.5,1.0 \
  hydra.sweep.dir=outputs/imdb-medium/sharp-v2 \
  'hydra.sweep.subdir=S${experiment.samples}_u${experiment.gfn_updates}_eps${experiment.epsilon}'
```

The first run encodes and caches the features under `outputs/imdb-assets/feature-cache/`.
Each run directory holds the selected reviews, exact probabilities and gradients for all
heads, every estimate and weighted sample, and `metrics.csv`.
