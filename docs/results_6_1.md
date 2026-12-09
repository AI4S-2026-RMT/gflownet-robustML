# Section 6.1: measured results, 18 November 2026

With one output logit per construction step, the GFlowNet's errors are 7-15$\times$
lower than in the first study (17 November). As specified in the paper (equally
weighted draws), it is still 3-4$\times$ less accurate than Metropolis MCMC at matched
loss budgets. Used as an importance-sampling proposal ("reweighted", our
extension), it is about as accurate as well-configured MCMC per loss evaluation:
slightly better at $\tau\geq 0.5$, clearly worse on sharp, coupled targets ($\tau=0.1$,
$\gamma\geq 1$). It is about 10$\times$ slower per second on this cheap analytic loss. Reusing
the sampler across predictor updates helps substantially. On these small convex training problems, every
sampler now produces essentially the exact-gradient predictor, so the training
study does not separate the samplers.

These results are about these implementations, budgets and instances, with
three seeds on one CPU. The comparisons are paired: all methods see the same data,
graphs, predictors and seeds.

## What changed since the first study

The first study used a policy network with a single output logit shared by all
steps. The network had to infer which bit it was deciding from the pattern of
undecided inputs. The policy now has one output per step, and step $j$ reads output
$j$. This is still a valid autoregressive policy with one construction path per
perturbation. Its old results in `outputs/section61/` are the shared-logit arm of
the same paired design. All IS, MCMC and exact-method rows are identical between
the two studies, apart from timings, which confirms the runs are deterministic.

The reweighted GFlowNet (`gflownet_reweighted`) is our extension, not part of the
paper. It trains identically, then weights each draw by $R/P_\omega$. $P_\omega$ is the
exact probability of the draw's construction path. Self-normalization removes the
policy's bias, at $NS$ additional loss evaluations per estimate.

## Scope and provenance

Runs used commit `a6ad6fb` plus the uncommitted GFlowNet changes. Each run's
source/config archive preserves the exact code. Outputs are in `outputs/section61-v2/`,
and `run_all.py` there records the stages and commands.

- Fixed predictor: all 36 combinations of $d=8,12,16$, $\gamma=0,0.5,1,2$ and
  $\tau=0.1,0.5,1$; $\lambda=1$, $N=64$; three paired seeds. There are 567 method runs and
  7,938 checkpoint estimates.
- Predictor sequences: 12 exact-gradient paths with six targets each; 312 sampler
  trajectories and 1,872 estimates.
- Robust training: 126 trajectories on $d=8,12$, $\gamma=0,1$, $\tau=0.5$, three seeds.
- Scaling control: 36 method runs on $d=32,64$, $\gamma=0$, $\tau=0.5$, three seeds.
- Capacity diagnostic: $d=8$, $\gamma=1$, $\tau=0.5$, seed 0; three network sizes, both
  GFlowNet variants, at 10,000 and 30,000 updates.

No job failed. A first attempt was aborted after nine minutes because another
CPU-heavy job was running; it is kept in `outputs/section61-v2-aborted/` and not
used. The machine hibernated during one scaling run (seed 0, $d=64$, single-bit
MCMC); its errors and counts are unaffected, its time (6.5 s versus 4.1-4.2 s for the
other seeds) is not. Scaling GFlowNet timings after that wake-up vary more than
usual, so median times are reported.

## Fixed-predictor accuracy and cost

The median relative error of the averaged gradient, over 36 problem/seed cases
at each dimension, at the largest declared checkpoint:

| $d$ | Uniform IS | Single-bit MCMC | Joint MCMC | GFlowNet | Reweighted GFlowNet | Old GFlowNet |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 0.37% | 0.90% | 0.60% | 0.82% | **0.28%** | 5.72% |
| 12 | 1.33% | 0.96% | 1.04% | 1.18% | **0.31%** | 14.48% |
| 16 | 3.91% | 1.05% | 1.17% | 1.71% | **0.33%** | 25.08% |

These endpoints have different costs and are not an equal-budget ranking:

| Method | Endpoint | Loss evaluations | Median time, $d=16$ |
|---|---|---:|---:|
| Uniform IS | 8,192 draws | 524,288 | 0.39 s |
| MCMC | 2,048 transitions + 2,048 draws | 1,180,160 | 0.75 s |
| GFlowNet | 10,000 updates + 2,048 draws | 1,280,064 | 13.4 s |
| Reweighted GFlowNet | same + reweighting | 1,411,136 | 13.6 s |

All methods except IS use 131,072 gradient evaluations at these endpoints.

The new GFlowNet improves on the old one in all 108 paired cases. The median
error ratio is 0.15 at $d=8$ and 0.07 at $d=16$.

Paired with single-bit MCMC at the grid endpoints, the reweighted GFlowNet has the
smaller averaged error in 91 of 108 cases. That comparison uses the grid's declared
MCMC sample sizes; the matched-budget check below gives MCMC more draws and mostly
closes the gap. It wins all 36 cases at $\tau=1$, 33 of
36 at $\tau=0.5$ and 22 of 36 at $\tau=0.1$. The plain GFlowNet wins 38 of 108 on the
averaged error, but 77 of 108 on the stacked per-observation error. MCMC's
averaged gradient benefits more from errors cancelling across observations.

**Where MCMC still wins.** Sharp, coupled targets favour MCMC. At $d=16$ and $\tau=0.1$,
median endpoint errors are:

| $\gamma$ | Single-bit MCMC | GFlowNet | Reweighted GFlowNet |
|---|---:|---:|---:|
| 0 | 0.46% | 0.78% | **0.11%** |
| 0.5 | 0.56% | 1.19% | **0.23%** |
| 1 | **1.21%** | 4.35% | 3.91% |
| 2 | **2.48%** | 6.15% | 5.88% |

Here the policy has not fitted the target after 10,000 updates, and reweighting
cannot repair a proposal that misses much of the target mass. A partly trained
policy can be a worse proposal than an untrained one. At $\gamma=2$, $\tau=0.1$, the
reweighted error rises from 13% at 0 updates to about 50% at 300 updates, then
falls ([figure](../outputs/section61-v2/analysis/d16_g2.0_t0.1_averaged_error.png)).

**Matched budgets.** Median averaged errors at approximately matched loss
evaluations ($S=2048$ draws unless noted):

| Budget | d | IS | Single-bit MCMC | GFlowNet | Reweighted GFlowNet |
|---|---|---:|---:|---:|---:|
| ~130k | 8 | **0.77%** | 2.38% | 5.25% | 0.58%* |
| ~130k | 16 | 8.10% | **5.34%** | 12.22% | 7.71%* |
| ~260k | 8 | | 0.86% | | **0.59%** |
| ~260k | 16 | | 1.20% | | 1.39% |
| ~520k | 8 | **0.37%** ($S=8192$) | 0.93% (656k) | 1.66% (384k) | 0.40% |
| ~520k | 12 | 1.33% ($S=8192$) | 1.03% (656k) | 2.57% (384k) | **0.37%** |
| ~520k | 16 | 3.91% ($S=8192$) | 1.19% (656k) | 3.23% (384k) | **0.45%** |

\* At this budget the reweighted GFlowNet has no training: it is IS with a random
network as proposal. Reweighted GFlowNet rows above 130k use 1,000 and 3,000
updates. MCMC rows use 0, 256 (263k) and 1,024 (656k) adaptation transitions.

At the smallest budgets the classical methods win. At $d=8$, uniform IS is about as
accurate as the reweighted GFlowNet at every matched budget. Within the grid's
declared sample sizes, the reweighted GFlowNet is the most accurate method at $d=12$
and 16 from about 520k loss evaluations.

**Matched-budget check with more MCMC draws.** After about 64 adaptation
transitions, MCMC's error is limited by its number of draws rather than by burn-in.
At $d=16$, its median averaged error is 3.7%, 2.4% and 1.3% at $S=128$, 512 and 2,048
(64 transitions), and still 1.2% after 1,024 transitions. A separate run
(`configs/experiment/mcmc_budget.yaml`, $d=12$ and 16, all $\gamma$, $\tau$ and seeds)
therefore lets MCMC and IS spend matched budgets on more draws. MCMC uses 64
adaptation transitions with $S=8{,}192$ (557,568 evaluations) or $S=21{,}504$ (1,409,536).
The GFlowNets are the grid checkpoints at 3,000 and 10,000 updates ($S=2{,}048$).
Median averaged errors:

| $d$ | Budget | Reweighted GFlowNet | GFlowNet | Single-bit MCMC | Joint MCMC | Uniform IS |
|---|---|---:|---:|---:|---:|---:|
| 12 | ~0.52M | **0.37%** | 2.57% | 0.56% | 0.54% | 1.33% |
| 12 | ~1.4M | **0.31%** | 1.18% | 0.36% | 0.37% | 0.70% |
| 16 | ~0.52M | **0.45%** | 3.23% | 0.71% | 0.59% | 3.91% |
| 16 | ~1.4M | **0.33%** | 1.71% | 0.46% | 0.35% | 1.87% |
| 16, $\tau=0.1$, $\gamma\geq 1$ | ~1.4M | 4.71% | 5.30% | **1.79%** | 2.00% | 6.35% |

The plain GFlowNet's budgets are 384,064 and 1,280,064, and the IS budgets 524,288
and 1,376,256. Paired against single-bit MCMC with more draws, the reweighted
GFlowNet has the smaller error in 20-25 of 36 cases per row. It wins most cases
at $\tau=1$ (9-12 of 12) and few at $\tau=0.1$ (3-7 of 12). On sharp, coupled targets
($\tau=0.1$, $\gamma\geq 1$), MCMC is 1.7-5$\times$ more accurate across the four rows. At these budgets MCMC takes 0.5-1.4 s, and the
GFlowNets 4-14 s.

So, per loss evaluation, the reweighted GFlowNet is roughly on par with
well-configured MCMC, better on smoother targets and worse on sharp coupled ones.
The paper's equally weighted GFlowNet is 3-4$\times$ less accurate than MCMC at matched
budgets. The reweighted GFlowNet's draws are nearly independent (median effective
sample size 86% of $S$ at $d=16$), while MCMC compensates with many cheap correlated
draws.

**Wall-clock.** Both GFlowNet variants take 9-14 s at their endpoints, versus
under 1 s for MCMC and IS. On wall-clock, MCMC is better or comparable in every
tested setting. The loss here is a cheap analytic formula, so network compute
dominates. Loss-evaluation counts are the relevant measure when the predictor is
expensive, as with neural networks. Analytic toy gradients do not represent neural
predictor backpropagation costs.

## Fresh starts and reuse

Every method receives the same projected exact-gradient predictor path. Fresh and
reuse receive the same adaptation budget per target, so their costs agree. All
156 first-target pairs agree exactly.

For the plain GFlowNet, reuse reduced the final-target absolute error in 35 of
36 paired comparisons. Median reuse/fresh error ratios are:

| Updates per target | $d=8$, step 0.5 | $d=8$, step 5 | $d=16$, step 0.5 | $d=16$, step 5 |
|---|---:|---:|---:|---:|
| 100 | 0.30 | 0.47 | 0.38 | 0.50 |
| 500 | 0.11 | 0.15 | 0.11 | 0.17 |
| 2,000 | 0.28 | 0.62 | 0.37 | 0.65 |

The benefit is largest at 500 updates per target. At 2,000 updates, a fresh policy
already learns the target well. Reuse at 500 matches or beats fresh starts at
2,000 in 7 of 12 paths, with four times fewer loss evaluations (384,384 versus
1,536,384). With the old network this happened in 10 of 12 paths, because its fresh
starts were much worse.

The reweighted GFlowNet benefits less from reuse, because reweighting already
corrects much of a fresh policy's error. With step size 0.5, reuse helps in all 18
pairs across the three budgets (median ratios 0.19-0.89). With step size 5, results are
mixed (ratios 0.75-1.15). Those paths approach stationarity quickly, and all
errors there are close to the sampling noise floor.

Compared with MCMC on the same paths at $d=16$ and step size 0.5, reweighted reuse
with 500 updates per target has median final absolute error $1.7\times 10^{-3}$ at 581k
cumulative loss evaluations. Single-bit MCMC with 128 transitions per target has
$4.6\times 10^{-3}$ at 593k. MCMC errors on these paths change little with its budget, because
every method draws $S=512$ per target here. The fixed-predictor check shows MCMC
gains substantially from more draws at equal cost, so this path comparison
understates MCMC. It is reliable for fresh versus reuse within a method, not
between methods.

This study does not ablate sharing one policy across observations against one
policy per observation. The paper's second research question asks for that
comparison.

## Resulting robust predictors

All methods start from the same snapshot and take 30 projected steps of size 2.
The exact-gradient run is a finite-iteration control, not a certified optimum.
The following are paired median differences in test $F_\varepsilon$ from that control
across 12 instances; lower is better:

| Method | Test-objective difference | Loss evaluations | CPU seconds |
|---|---:|---:|---:|
| IS, $S=512$ | +0.000034 | 983,040 | 0.40 |
| IS, $S=8192$ | -0.000008 | 15,728,640 | 6.55 |
| Single-bit MCMC | +0.000002 | 1,301,504 | 0.68 |
| Joint MCMC | +0.000020 | 1,301,504 | 0.68 |
| GFlowNet, 100 updates per step | +0.000000 | 757,120 | 7.05 |
| GFlowNet, 500 updates per step | +0.000006 | 2,241,920 | 17.90 |
| Reweighted GFlowNet, 100 | +0.000005 | 1,740,160 | 7.16 |
| Reweighted GFlowNet, 500 | +0.000001 | 3,224,960 | 17.71 |
| Old GFlowNet, 100 | +0.001615 | 757,120 | 7.04 |
| Old GFlowNet, 500 | +0.000230 | 2,241,920 | 18.03 |

Every current method's median difference is within 0.00004 of the control. The old GFlowNet's
gap came from its inaccurate policy and has disappeared. These problems are
convex and small, and the gradient errors of all current methods are too small
to change the resulting predictor measurably. This configuration therefore
cannot answer whether better sampling gives better robust predictors. Sharper
or larger instances, or the application in Section 6.2, are needed for that.

Clean loss and robustness still favour different predictors. With $\gamma=1$, clean
ERM has median clean test loss 0.538 versus 0.619 for exact robust training, but
median robust test objective 0.404 versus 0.029. With $\gamma=0$ the values are 0.595
versus 0.629 and 0.091 versus 0.033. The robust metric is the paper's
entropy-regularized objective, including its uniform reference constant. It is not a
hard worst-case loss or a robust-accuracy certificate.

## Larger-dimension control

At $\gamma=0$, exact two-point sums per coordinate give an enumeration-free
reference. Median endpoint averaged-gradient errors across three seeds:

| $d$ | Exact independent | Uniform IS | Single-bit MCMC | GFlowNet | Reweighted GFlowNet | Old GFlowNet |
|---|---:|---:|---:|---:|---:|---:|
| 32 | **0.11%** | 11.54% | 1.24% | 0.86% | 0.24% | 29.47% |
| 64 | **0.09%** | 21.57% | 1.80% | 1.46% | 0.25% | 43.13% |

The reweighted GFlowNet's error does not grow from $d=32$ to $d=64$. Its effective
sample size is 98% and 92% of $S$, so the policy is close to exact. Uniform IS has
about two effective samples per observation at $d=64$. The exact independent
sampler remains the most accurate and cheapest: 0.8 s at $d=64$, against 4.1 s
for MCMC and 65-83 s for the GFlowNets. Coupled problems at this size still
lack a validated reference.

## Network capacity

Separate diagnostic on one instance ($d=8$, $\gamma=1$, $\tau=0.5$, seed 0):

| Hidden layers | GFlowNet, 10k | GFlowNet, 30k | Reweighted, 10k | Reweighted, 30k |
|---|---:|---:|---:|---:|
| (64,) | 2.29% | 1.21% | 0.43% | 0.21% |
| (64,64) | 0.87% | 0.54% | 0.28% | 0.21% |
| (128,128) | 0.75% | 0.66% | 0.14% | 0.22% |

The old network needed (128,128) and 30,000 updates to reach 0.59%. The
default (64,64) now reaches 0.87% at 10,000 updates. One instance cannot select
an architecture; the 30k reweighted values are within seed noise of each other.

## Answers to the research questions, for Section 6.1

1. **Accuracy per unit of computation.** As specified in the paper, the GFlowNet
   does not beat well-configured MCMC: it is 3-4$\times$ less accurate at matched loss
   budgets. Reweighted by its exact path probabilities (our extension), it is on par
   with MCMC per loss evaluation, slightly better at $\tau\geq 0.5$ and 1.7-5$\times$ worse on
   sharp, coupled targets. Small budgets favour IS and MCMC, and uniform IS is as
   good at $d=8$. Per second of CPU time on this cheap loss, the GFlowNet never
   wins. A learned sampler could pay off when each loss evaluation is expensive
   and the target is smooth enough for the policy to fit.
2. **Reuse.** Retaining the policy across predictor updates reduces the plain
   GFlowNet's final-target error 1.5-9$\times$ at equal cost, most at moderate update budgets. Sharing one
   policy across observations was not separately tested.
3. **Better sampling and robust predictors.** Not answerable on these instances:
   all current methods produce the same predictor within 0.00004 in the objective.
   The only difference observed was the old inaccurate GFlowNet. That supports
   "bad enough sampling hurts", not "better sampling helps".

## Limitations and next work

- The matched-budget MCMC check covers fixed predictors only. On predictor paths,
  all methods used $S=512$ per target, which understates MCMC.
- MCMC joint moves flip three random bits and are rarely accepted at small $\tau$.
  Graph-neighbourhood moves and chains started at the clean input could strengthen
  the baseline.
- The robust-training study needs harder instances ($\tau=0.1$, $\gamma=2$, $d=16$) to
  separate samplers.
- Sharing one policy across observations was not ablated against one policy per
  observation.
- Three seeds and one machine support descriptive conclusions, not significance
  claims. Wall times are local observations.
- The GFlowNet output design was changed after the first study showed poor results.
  The new results are reported on the same predeclared grid and checkpoints, but the
  change was not chosen on held-out instances.

## Reading the artifacts

In `outputs/section61-v2/`:

- `analysis/endpoints_by_dimension.csv`: endpoint summary behind the first table.
- `analysis/summary.csv`: every checkpoint, with medians and observed seed ranges.
- `analysis/near_130k_loss_evaluations.csv`: the smallest matched budget.
- `analysis/sequence_paired_final.csv`: paired fresh/reuse errors and costs.
- `analysis/training_paired_final.csv`: differences from the exact-gradient control.
- `scaling-analysis/`, `capacity-gflownet/`, `capacity-gflownet_reweighted/`.
- `mcmc-budget/`: the matched-budget MCMC and IS runs (references copied from the grid).
- `fixed-grid/ledger.jsonl`, `scaling/ledger.jsonl`, `journal.jsonl`: completion
  records and stage times.

The first study remains in `outputs/section61/`. Figures show observed seed
ranges, not confidence intervals.

Representative figures:
[moderate target](../outputs/section61-v2/analysis/d16_g1.0_t0.5_averaged_error.png),
[sharp coupled target](../outputs/section61-v2/analysis/d16_g2.0_t0.1_averaged_error.png),
[reuse with absolute errors](../outputs/section61-v2/analysis/sequence_d16_eta0.5_absolute.png),
[robust versus clean training](../outputs/section61-v2/analysis/training_d12_g1_t0.5.png).

## Verification

The full test suite passed immediately before the runs. The IS, MCMC and exact
rows reproduce the first study exactly, apart from timings. The new GFlowNet tests
check that per-step logits learn a separable $d=12$ target that a shared logit
does not; that reweighting weights match independently computed path
probabilities; and that reweighting removes an untrained policy's bias. Two
representative figures were inspected visually. `docs/overleaf/` was not changed.
