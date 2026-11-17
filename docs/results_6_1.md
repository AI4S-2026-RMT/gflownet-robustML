# Section 6.1: measured results, 17 November 2026

The current GFlowNet does not beat the classical samplers in the fixed-predictor
study at the tested budgets. Retaining its parameters across predictor updates
helps substantially. More adaptation also improves its robust predictors, but
the tested IS and MCMC methods reach closer to the exact-gradient control with
less CPU time. This is a result about these implementations and configurations,
not a general impossibility result for GFlowNets.

## Scope and provenance

The implementation started from commit `83e4f76` on `main`. Nothing was committed
or pushed. Source/config archives preserve the uncommitted code used for each run.
The paper in `docs/overleaf/` was read and left unchanged.

- Fixed predictor: all 36 prescribed combinations of d=8,12,16,
  gamma=0,0.5,1,2 and tau=0.1,0.5,1; lambda=1, N=64; three paired seeds.
  There are 459 completed method runs and 6,318 checkpoint estimates.
- Predictor sequences: 12 exact-gradient paths, six targets each; 240 sampler
  trajectories and 1,440 estimates covering fresh/reuse and adaptation budgets.
- Robust training: 102 trajectories on d=8,12, gamma=0,1, tau=0.5, three seeds;
  30 projected predictor steps, exact evaluation on 512 independent test observations.
- Scaling control: 30 method runs on d=32,64, gamma=0, tau=0.5, three seeds.
- Capacity diagnostic: one d=8, gamma=1, tau=0.5, seed=0 instance, three network
  sizes, at 10,000 and 30,000 updates. This is separate from the main grid.

No experimental job failed. A completion-counter mistake initially described
the fixed grid as 468 runs; the correct total is 432 general-method runs plus
27 exact-independent controls. The correction is recorded in the journal.

The full [protocol](experiments_6_1.md) specifies the choices the paper leaves open,
commands, cost accounting and review boundaries. Raw results, resolved configs,
source archives, exact references, estimates, predictors, logs and figures are in
`outputs/section61/`. `journal.jsonl` and `queue.log` record execution decisions and phases.

## Fixed-predictor accuracy and cost

The following are median relative errors of the **averaged gradient** across the
36 problem/seed cases at each dimension, at the largest declared checkpoint.
They are not confidence intervals or an equal-budget ranking.

| d | Uniform IS | Single-bit MCMC | Joint MCMC | GFlowNet |
|---|---:|---:|---:|---:|
| 8 | 0.37% | 0.90% | 0.60% | 5.72% |
| 12 | 1.33% | 0.96% | 1.04% | 14.48% |
| 16 | 3.91% | 1.05% | 1.17% | 25.08% |

IS uses 8,192 draws per observation: 524,288 loss and gradient evaluations.
MCMC uses 2,048 adaptation transitions, then 2,048 draws per observation:
1,180,160 loss and 131,072 gradient evaluations. The GFlowNet uses 10,000 training
updates, then 2,048 draws: 1,280,064 loss and 131,072 gradient evaluations.
Setup, rejected proposals and sampler training are included.

Thus the MCMC/GFlowNet endpoints have similar loss-query budgets and identical
gradient-evaluation counts. Single-bit MCMC has smaller averaged error, fewer
loss queries and less wall time in **all 108 paired cases**. GFlowNet beats IS's
endpoint error in only one case, a gamma=0 instance with a cheaper exact sampler.
Median GFlowNet times are 8.91, 11.09 and 13.59 seconds at d=8,12,16, versus
0.39, 0.61 and 0.77 seconds for single-bit MCMC.

The result also holds at approximately matched smaller budgets. Near 130,000
loss evaluations, with 2,048 gradient samples for every method, median errors are:

| d | IS, 131,072 queries | MCMC, 131,584 queries | GFlowNet, 128,064 queries |
|---|---:|---:|---:|
| 8 | 0.77% | 2.38% | 53.39% |
| 12 | 2.83% | 3.68% | 55.06% |
| 16 | 8.10% | 5.34% | 60.33% |

Here MCMC has no extra adaptation prefix, so its returned chain trajectory also
contains its initial transient. These are declared checkpoints, not a
reference-selected stopping rule.

Errors can cancel across observations. At d=16, endpoint median stacked-gradient
Frobenius errors are 17.2% for IS, 7.3% for single-bit MCMC and 37.1% for GFlowNet,
larger than their averaged-gradient errors. Low MCMC averaged error therefore
does not establish accurate conditional sampling for every observation.

At fixed GFlowNet training budget, increasing samples from 128 to 2,048 changes
little in many cases. This points to policy approximation error as a major
limitation. Additional training and capacity help in the separate diagnostic:

| Hidden layers | Averaged error at 10k | Averaged error at 30k | Time at 30k |
|---|---:|---:|---:|
| (64,) | 45.28% | 18.11% | 18.4 s |
| (64,64) | 6.00% | 1.09% | 24.0 s |
| (128,128) | 1.59% | 0.59% | 38.9 s |

The 30k checkpoints require 3,840,064 loss evaluations. One instance is insufficient
to select a generally optimal architecture, and the improved accuracy comes at
substantial additional computation. These diagnostic runs do not replace the
main-grid results.

## Fresh starts and reuse

Every method receives the same projected exact-gradient predictor path; fresh
and reuse receive the same per-target adaptation budget. All 120 first-target
pairs agree exactly, checking the experimental control.

GFlowNet reuse improves final-target absolute error in **35 of 36** paired
comparisons across its three budgets. At 2,000 updates per target, median
reuse/fresh error ratios are 0.26 and 0.21 at d=8 for the two paths, and 0.48 and
0.61 at d=16. The total loss-query costs agree between modes.

Reuse with 500 updates per target matches or improves on fresh starts with
2,000 updates in **10 of 12 paths**, using about four times fewer loss queries
(384,384 versus 1,536,384), including initial learning.

MCMC with sufficient adaptation already has much smaller absolute errors than
the GFlowNet in these comparisons; its additional reuse benefit at large budgets
is mixed. A reuse benefit within the neural sampler does not establish superiority
over the classical methods. Sharing across observations is built into the policy;
this study does not separately ablate one shared policy versus one network per observation.

The step-size-5 paths approach stationarity rapidly, making relative averaged
errors unstable because their denominators become small. The analysis therefore
also reports absolute errors and exact average-gradient norms. The path is not a
constant-displacement experiment; actual predictor displacements are logged.

## Resulting robust predictors

All methods start from the same snapshot and take 30 projected steps of size 2.
The exact-gradient method is a finite-iteration control, not a certified optimum.
The following are paired median differences in test F_epsilon from that control,
across the 12 selected training instances; lower is better.

| Method | Test-objective difference | Loss queries | CPU seconds |
|---|---:|---:|---:|
| IS, S=512 | +0.000034 | 983,040 | 0.40 |
| IS, S=8192 | -0.000008 | 15,728,640 | 6.64 |
| Single-bit MCMC | +0.0000024 | 1,301,504 | 0.67 |
| Joint MCMC | +0.000020 | 1,301,504 | 0.70 |
| GFlowNet, 100 adaptation updates | +0.001615 | 757,120 | 7.04 |
| GFlowNet, 500 adaptation updates | +0.000230 | 2,241,920 | 18.03 |

These are small absolute differences in loss units, not relative percentages.
Test differences can be negative because the control is optimized on training
data and is not the test optimum. Test/reference evaluation is excluded from cost.

More GFlowNet adaptation reduces its median test-objective difference about
sevenfold, which supports the usefulness of more accurate sampling for the
resulting robust predictor in these runs. IS and MCMC already track the control
closely. GFlowNet-100 uses fewer loss queries than these particular MCMC settings,
but has a larger objective gap and more CPU time; training conclusions depend on
the desired accuracy and resource measure.

Clean loss and robustness favor different predictors. In the coupled cases,
clean ERM has median clean test loss 0.538 versus 0.619 for exact robust training,
but median robust test objective 0.404 versus 0.029. The GFlowNet's somewhat lower
clean loss than the exact robust control accompanies a worse robust objective;
it should not be read as an overall improvement.

The reported robust metric is the entropy-regularized objective from the paper,
including its uniform reference constant. It is not hard worst-case loss or a
robust accuracy certificate.

## Larger-dimension control

At gamma=0, exact two-point sums per coordinate give an enumeration-free reference.
Median endpoint averaged-gradient errors across three seeds are:

| d | Exact independent | Uniform IS | Single-bit MCMC | GFlowNet |
|---|---:|---:|---:|---:|
| 32 | 0.106% | 11.54% | 1.24% | 29.47% |
| 64 | 0.091% | 21.57% | 1.80% | 43.14% |

At d=64, IS has about two effective samples per observation despite drawing 8,192.
GFlowNet takes about 69 seconds at its endpoint, versus 3.8 seconds for single-bit
MCMC and 0.9 seconds for exact independent sampling. Dimension alone does not
create a learned-sampler advantage when exact factorization is available.
These results do not cover large interacting systems.

## Interpretation and next work

For the tested Section 6.1 configurations, use the separable sampler as the gamma=0
control, and retain strong IS/MCMC baselines. The current GFlowNet needs better
accuracy per unit training computation before making an efficiency claim. Its
reuse behavior is promising relative to retraining it from scratch.

The experiment does not tune every proposal, architecture or optimizer. The pilot
used seed 0 to choose the 10k budget before the full grid; that seed also appears
in the grid, so this is not a strictly held-out tuning design. Three seeds and
one CPU machine support descriptive conclusions, not formal significance claims.
Local wall times include warm-process effects and some background checks during
the main grid; loss/gradient counts are deterministic. A separate sequential
timing/reproducibility control is retained alongside the main outputs.

Useful follow-ups are structured policies that encode coordinate identity more
efficiently, broader capacity/training sweeps on separate tuning instances,
stronger IS proposals, and a validated reference for large coupled instances.
Those are follow-up studies, rather than changes made after seeing these results.

## Reading the artifacts

- `analysis/endpoints_by_dimension.csv`: endpoint summary behind the first table.
- `analysis/near_130k_loss_evaluations.csv`: smaller, near-matched query budgets.
- `analysis/summary.csv`: every checkpoint with median and observed seed range.
- `analysis/sequence_paired_final.csv`: paired relative/absolute errors and costs.
- `analysis/training_paired_final.csv`: exact-control differences for every predictor.
- `scaling-analysis/`: larger-dimension summaries and figures.
- `capacity/`: resolved architecture configs and the separate diagnostic results.
- `fixed-grid/ledger.jsonl`, `scaling/ledger.jsonl`, `journal.jsonl`, `queue.log`:
  completion records, decisions and commands. Raw estimates and predictors remain
  available for independent reanalysis.

Figures show observed seed ranges, not confidence intervals. All outputs remain
gitignored; only reusable code and this curated written report are proposed for review.

Representative figures: [fixed-predictor stress case](../outputs/section61/analysis/d16_g2.0_t0.1_averaged_error.png),
[reuse with absolute errors](../outputs/section61/analysis/sequence_d16_eta0.5_absolute.png),
and [robust versus clean training losses](../outputs/section61/analysis/training_d12_g1_t0.5.png).

## Verification

All 112 tests pass, as do formatting, lint, typing and the complete pre-push hooks,
including tracked and untracked project files. Coverage and finite-metric checks
are recorded in `outputs/section61/quality.json`. An independent sequential repeat
of eight method runs reproduced all 114 saved checkpoint estimates bit for bit,
and confirmed the timing comparison. Representative figures were visually inspected.
No source under `docs/overleaf/` was changed.
