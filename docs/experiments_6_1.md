# Running Section 6.1

The authoritative experiment is Section 6.1 of `docs/overleaf/neurips_2026.tex`.
`docs/spec_6_1.md` records its mathematical translation. Choices below resolve
points the paper leaves open; they are not additional paper requirements.

## Reproducible commands

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/gflownet-mpl
# Optional when the default uv cache is unavailable in the sandbox:
export UV_CACHE_DIR=/private/tmp/gflownet-uv-cache

uv run gflownet-robustml experiment=fixed_smoke
uv run gflownet-robustml experiment=grid hydra.run.dir=outputs/section61-v2/fixed-grid
uv run gflownet-robustml experiment=sequence hydra.run.dir=outputs/section61-v2/sequence
uv run gflownet-robustml experiment=training hydra.run.dir=outputs/section61-v2/training
uv run gflownet-robustml experiment=scaling hydra.run.dir=outputs/section61-v2/scaling
uv run gflownet-robustml experiment=analyze hydra.run.dir=outputs/section61-v2/analysis
```

The current report was produced by `outputs/section61-v2/run_all.py`, which runs these
stages in order, plus the capacity diagnostic for both GFlowNet variants and a separate
analysis of the scaling runs. The first study (shared-logit GFlowNet) is in `outputs/section61/`.

Single methods and Hydra sweeps also work:

```sh
uv run gflownet-robustml experiment=fixed_study sampler=gflownet \
  'experiment.updates=[0,300,1000,3000,10000]' 'experiment.samples=[128,512,2048]'
uv run gflownet-robustml -m experiment=fixed_study sampler=importance \
  problem.d=8,12,16 problem.gamma=0,0.5,1,2 problem.tau=0.1,0.5,1 seed=0,1,2
```

## Fixed predictor

The grid has 36 settings and three paired seeds (0, 1, 2). The untrained classifier
snapshot is uniform on $[-1.5,1.5]^d$, independent of problem and sampler streams.
There are 567 method runs: 108 each for IS, the two MCMC variants, the GFlowNet and
the reweighted GFlowNet; 27 for exact independent sampling at $\gamma=0$.

The GFlowNet policy has one output logit per construction step (`per_step_logits`).
The reweighted GFlowNet (`sampler=gflownet_reweighted`) trains identically but
weights its draws by $R/P_\omega$; its estimate costs $NS$ additional loss evaluations.
Results produced before this change used one shared output logit and no reweighting.

All checkpoints are declared in the configuration. The final GFlowNet checkpoint
is 10,000 updates, following a separate seed-0 pilot that improved substantially
between 3,000 and 10,000. Pilot runs are not pooled into grid summaries. No
reference-error threshold controls training.

A checkpoint measures a training/setup prefix plus ONE gradient estimate.
Estimates use copies, preserving persistent chains and training RNG states.
Earlier diagnostic estimates do not enter later checkpoint costs. Sample sizes
are alternative estimates. Copying, references, saving and plotting are excluded.

Figures show prescribed checkpoints, not the best point selected using the
reference. Stateful methods use $S=2048$ in figures; CSVs retain all sample sizes.
Endpoint tables select the largest declared update count and sample size. These
endpoints have DIFFERENT costs and are not an equal-budget leaderboard.

## Predictor sequence

Use six predictors from projected exact-gradient descent, with step sizes 0.5 and
5. Generate each common path outside sampler costs. Test $d=8$ and 16, $\gamma=1$,
$\tau=0.5$, and three seeds. Log actual predictor displacements.

Fresh and reuse receive identical per-target adaptation budgets, with several
budgets per stateful method. Fresh constructs a new sampler at each target; reuse
retains it. First-target randomness agrees. Later fresh starts use reproducible
new streams. Costs accumulate across all targets, including each estimate.

## Robust training

Use 30 projected gradient steps of size 2 from the common snapshot, $d=8$ and 12,
$\gamma=0$ and 1, $\tau=0.5$, and three seeds. Projection enforces $[-2,2]^d$. Samplers
persist. Both GFlowNet variants receive 3,000 initial updates, then 100 or 500 per predictor
step. The configuration records all IS sample and MCMC adaptation budgets.

At steps 0, 10, 20 and 30 report exact train/test entropy-regularized objectives,
clean test loss, adversarial expected test loss and projected-gradient norm.
Reference/test work is excluded from training cost. Enumeration training charges
only the weights and gradients it needs. Its finite-iteration trajectory is a
control, not a certified optimum. The test set has 512 observations.
Clean ERM uses the same initialization, step size and iteration count as an
additional control for the clean-loss versus robustness tradeoff.

The robust objective includes the uniform reference on all $4^d$ examples and can
be negative. Compare it within matching $d$, $\lambda$ and $\tau$. Neither this objective
nor adversarial expected loss is a hard worst-case robustness certificate.

## Scaling and interpretation limits

Use $d=32$ and 64 at $\gamma=0$, $\tau=0.5$ and three seeds. Direct two-point sums per
coordinate give an EXACT enumeration-free reference, checked against enumeration
at small $d$. This isolates dimension scaling in the factorized control. Large-$d$
performance with interactions still needs a validated approximate reference.

Methods run sequentially with one numerical thread. Wall times are local-machine
observations, not isolated hardware benchmarks. Checks and editing occurred while
the fixed grid ran. First-use imports and optimizer setup are charged when incurred;
subsequent runs share a warm Python process. Loss and gradient counts are separate;
analytic toy gradients do not represent neural predictor backprop costs. Three-seed
ranges describe observed variability, not confidence intervals.

## Outputs and review

Use a fresh output directory when changing configurations or code. Grid resumption
checks completed runs against their saved configuration and Python source before
skipping them. A different experiment must not silently reuse an old completion marker.

Raw outputs stay gitignored. Metadata includes dependency versions, thread
environment and a source/config archive, including uncommitted implementation.
The fixed grid saves a completion/failure ledger, run logs, exact references and
gradient estimates. Sequence runs save paths and estimates; training runs save
predictor trajectories. Analysis writes CSV summaries and standalone PNG figures.

The human commits. Suggested review boundaries:

1. `feat(experiments): Add fixed-predictor benchmark and reproducible grid runner`
2. `feat(experiments): Compare sampler reuse on common predictor paths`
3. `feat(experiments): Add robust predictor training comparisons`
4. `feat(reference): Add exact separable reference for dimension scaling`
5. `feat(analysis): Summarize Section 6.1 studies and document measured results`

Run ruff, pyright and relevant tests for each boundary, then the complete pre-push
checks. Do not commit generated outputs or modify `docs/overleaf/`.
