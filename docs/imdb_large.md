# Large IMDB gradient benchmark

The [medium benchmark](imdb_medium.md) showed no compute advantage for a learned sampler:
supports of a few hundred variants were too small and the target too flat. This benchmark
enlarges supports about tenfold, uses sharper targets, and compares methods at matched
budgets. Exact head gradients remain available.

## Setup

64 test-split reviews (32 per label, 40–200 words). Each has 10 editable sites with up to 3
approved alternatives and at most 4 replacements: 99,294 legal variants in total, median
1,134 per review and up to 7,075. A frozen IMDB-trained BERT encoded every variant once on
the Apple M4 GPU, taking 2,557 s. The cached features make all runs below share one
encoding. The target is the paper's Gibbs distribution over each review's variants with
$\lambda=0.25$, at $\varepsilon=1$ and the sharper $\varepsilon=0.5$. Each run follows six classifier heads
along an exact robust-gradient path (step 0.1), with three sampler seeds.

Methods are the shared categorical samplers (see [the medium benchmark](imdb_medium.md#setup)):
- uniform importance sampling (IS);
- single-site Metropolis with 8 chains per review and 32 transitions per head;
- the GFlowNet with per-site outputs, as specified in the paper (equally weighted draws);
- the same GFlowNet reweighted by $R/P_\omega$ (our extension).

Stateful methods run with **reuse** (kept across heads) and **fresh** (rebuilt at every head
with the same budget). Budget tiers:

| Tier | Draws per review $S$ | GFlowNet updates per head |
|---|---:|---:|
| Low | 64 | 100 |
| Medium | 256 | 300 |
| High | 1,024 | 1,000 |

A separate "matched" run gives IS and Metropolis $S=2{,}048$, matching the reweighted
GFlowNet's high-tier cost.

**Error measure.** Along this path the exact averaged gradient over the 64 reviews is only
about 3% of the root-mean-square per-review gradient norm. The reviews' gradients largely
cancel, so relative errors of the *averaged* gradient are about 4$\times$ the per-review ones and
exceed 100% for the weaker methods. We therefore report the relative error of the **stacked
per-review gradients** (Frobenius norm), averaged over heads 1–5 and taken as the median over
three seeds. `metrics.csv` keeps both measures; the averaged error gives the same ranking
(at the high and matched budgets with $\varepsilon=0.5$: 5% for the reweighted GFlowNet with reuse,
21–23% for matched IS and Metropolis).

**Two reviews dominate the gradient.** The checkpoint classifies all 64 clean reviews
correctly. For two of them, however, the substitutions can flip the prediction, and the target
puts 85–96% of its mass on flipping variants. These two reviews carry about 98% of the
squared robust-gradient norm; the other 62 contribute almost nothing. Both error measures
therefore mostly measure how well a method finds and weights the flipping variants of those
two reviews.

## Results

Per-review gradient error. Pairs are reuse / fresh; IS has no state. Cumulative head-loss
queries after six heads are in parentheses.

| Tier | $\varepsilon$ | Uniform IS | Metropolis | GFlowNet (paper) | GFlowNet, reweighted |
|---|---|---:|---:|---:|---:|
| Low | 1 | 29.3% (25k) | 19.0 / 35.9% (~108k) | 52.0 / 56.7% (39k) | 26.5 / 31.9% (63k) |
| Low | 0.5 | 30.8% (25k) | 19.3 / 48.7% (~123k) | 60.9 / 68.5% (39k) | 42.5 / 38.3% (63k) |
| Medium | 1 | 12.7% (98k) | 16.4 / 28.3% (~168k) | 47.6 / 51.4% (116k) | 15.8 / 15.3% (214k) |
| Medium | 0.5 | 12.3% (98k) | 12.5 / 42.7% (~194k) | 57.9 / 60.7% (116k) | 22.4 / 30.1% (214k) |
| High | 1 | 8.5% (393k) | 9.5 / 10.2% (~410k) | 31.5 / 48.0% (384k) | **4.7** / 6.3% (778k) |
| High | 0.5 | 7.3% (393k) | 7.4 / 28.1% (~478k) | 27.5 / 59.4% (384k) | **1.3** / 17.6% (778k) |
| Matched | 1 | 5.0% (786k) | 9.7 / 6.4% (~732k) | | |
| Matched | 0.5 | 5.5% (786k) | 5.4 / 16.7% (~855k) | | |

Exact enumeration costs 99,294 head-loss queries per head, 595,764 for six heads.

**At matched high budgets, the reweighted GFlowNet with reuse is the most accurate method on
the sharper target.** At about 780k queries and $\varepsilon=0.5$, its per-review error is 1.2–2.4%
on the three seeds, against 3.7–6.3% for IS and 3.5–6.5% for Metropolis with reuse. That is
about four times smaller. At $\varepsilon=1$ it ties IS (4.5–5.2% against 3.9–6.1%) and beats
Metropolis (7.3–12.5%).

**Reuse is what produces this advantage.** At the first head, where nothing is reused yet,
the reweighted GFlowNet's median error at $\varepsilon=0.5$ is 7.2%, worse than IS (4.6% at the high
tier, 3.5% matched). From the
second head on it stays at 1.1–1.6%, because the policy keeps improving across heads while
the target moves only slightly. With fresh starts at the same cost, its error is 17.6%. The
unweighted GFlowNet improves with reuse too (27.5% against 59.4% at the high tier). At low and
medium budgets, reuse does not consistently help the GFlowNets. Metropolis benefits strongly
from reuse at $\varepsilon=0.5$, since fresh chains restart at the clean review, far from the high-loss
variants that dominate the target.

**The paper's unweighted GFlowNet is the least accurate method at every budget.** Its policy
is close to the target in total variation (0.04–0.07 at the last head with reuse), yet its
gradients are 27–69% off. The robust gradient is dominated by the few high-loss variants: for
correctly classified variants, the factor $\sigma-y$ in each gradient is small. A small
error in the probability of those rare variants therefore moves the gradient a lot.
Reweighting corrects exactly those probabilities, which explains the gap between the two
GFlowNet columns.

**Small budgets favour the simple methods.** At the low and medium tiers, IS and Metropolis
match or beat both GFlowNets at lower cost. The policy needs several thousand updates before
it is a useful proposal. The reweighted GFlowNet improves fastest with budget: 26.5%, 15.8%,
4.7% at $\varepsilon=1$ and 42.5%, 22.4%, 1.3% at $\varepsilon=0.5$.

**Exact enumeration is still cheaper here.** The high-tier GFlowNets use 384k–778k queries,
comparable to or more than enumerating every variant (596k). This benchmark is a controlled
test with a known answer. A learned sampler is only needed where enumeration is impossible,
as in the full substitution space. These results suggest that a reused, reweighted GFlowNet
becomes worthwhile there when the target is sharp and the sampler adapts over many
predictor updates.

**Wall-clock.** With cached features each head-loss query is a dot product, so the
GFlowNets' network computation dominates: about 19 s against 1–2 s for IS and Metropolis at
the high tier. With BERT in the loop, queries rather than network time would dominate.

## Limitations

Three seeds, one review sample and one predictor path. Because two reviews dominate the
gradient, the matched-budget advantage rests on those reviews' flipping variants; a larger
sample with more flippable reviews would make it more robust. The step size and path length are
fixed, so how the reuse benefit depends on how far the predictor moves is untested.
Hyperparameters were not tuned per method. The GFlowNet architecture follows the medium
benchmark; a larger network or more updates might help at the first head. The matched-budget
comparison has a single budget point (about 780k queries).

## Reproduce

Download the assets as in [the pilot](imdb_restricted.md#reproduce), then run the three
tiers at both temperatures. The first run encodes and caches the features, taking about 43
minutes on an M4 GPU. The last command is the matched run.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for tier in "64 100 low" "256 300 medium" "1024 1000 high"; do
  set -- ${=tier}  # zsh; in bash use: set -- $tier
  uv run --group imdb gflownet-robustml -m +experiment=imdb_large \
    experiment.samples=$1 experiment.gfn_updates=$2 experiment.epsilon=1.0,0.5 \
    hydra.sweep.dir=outputs/imdb-large/$3 'hydra.sweep.subdir=eps${experiment.epsilon}'
done
uv run --group imdb gflownet-robustml -m +experiment=imdb_large \
  '~experiment.methods.gflownet' '~experiment.methods.gflownet_reweighted' \
  experiment.samples=2048 experiment.epsilon=1.0,0.5 \
  hydra.sweep.dir=outputs/imdb-large/matched 'hydra.sweep.subdir=eps${experiment.epsilon}'
```

Raw outputs, including every estimate and weighted sample, are in
`outputs/imdb-large/`.
