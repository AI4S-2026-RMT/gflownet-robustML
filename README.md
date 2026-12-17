# gflownet-robustML

Learning discrete adversarial distributions with GFlowNets for entropy-regularized
Wasserstein DRO (EPFL AI4Science course project). Section numbers below are those of the project
brief: 6.1 is the controlled classification task with binary measurements, 6.2 the applications.

The repository contains:

- a shared core: problems, exact enumeration references, cost accounting and samplers
  (exact coordinatewise, importance sampling, Metropolis MCMC, a conditional GFlowNet trained
  with trajectory balance, optionally reweighted), plus categorical versions of the samplers;
- the Section 6.1 experiment runners and their analysis;
- the IMDb word-substitution and TFBind applications (Section 6.2).

## Setup

Requires [uv](https://docs.astral.sh/uv/). The virtual environment is created in `./.venv`:

```sh
uv sync
uv run pre-commit install --install-hooks   # one-time: enable git hooks
```

Optional dependency groups, not needed for Section 6.1 or CI:

```sh
uv sync --group imdb       # transformers, for the IMDb application
uv sync --group notebook   # jupyter, ipywidgets, pandas, for notebooks/
```

## Everyday commands

| Task | Command |
| --- | --- |
| Format | `uv run ruff format .` |
| Lint | `uv run ruff check .` (add `--fix` to auto-fix) |
| Type check | `uv run pyright` |
| Tests | `uv run pytest` |
| All commit hooks on all files | `uv run pre-commit run --all-files` |
| Pre-push hooks (adds pytest) | `uv run pre-commit run --all-files --hook-stage pre-push` |

## Running experiments

Runs are configured with [hydra](https://hydra.cc) (configs in [configs/](configs/)); pick a
profile with `experiment=<name>`.

Every job writes to `outputs/<name>/<date>/<time>/` (sweeps: `multirun/...`; both gitignored),
including hydra's `.hydra/` snapshot and a `metadata.json` (resolved config, seed, git commit and
dirty flag, environment).

## Section 6.1

### Part A: gradient error vs. cost at a fixed predictor

The default experiment. Gradient-estimation error against total cost, at one fixed predictor,
for every sampler on the same problem instance.

```sh
uv run gflownet-robustml                        # smoke profile, one tiny instance (seconds)
uv run gflownet-robustml -m                     # smoke sweep over gamma in {0, 1}
uv run gflownet-robustml -m experiment=study    # E1 grid: d x gamma x tau x seed (360 jobs)
uv run gflownet-robustml -m experiment=scaling  # E2: d = 32, 64 at gamma = 0 (18 jobs)
uv run gflownet-robustml experiment=study problem.d=12 problem.gamma=1 problem.tau=0.1 seed=2
uv run gflownet-robustml --cfg job              # print the resolved config
```

For timing comparisons, limit BLAS threads too (the runner already sets one torch thread):
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run gflownet-robustml ...`
(the last one is for Apple's Accelerate, which NumPy uses on macOS).

**Configuration groups**

| Group | Contents |
| --- | --- |
| `problem/` | the binary-classification instance: `d`, `gamma`, `lam`, `tau`, `n`, `n_test` |
| `predictor/` | how the fixed predictor snapshot is drawn |
| `sampler/` | one yaml per method: `exact_independent`, `importance`, `mcmc_individual`, `mcmc_joint`, `gflownet`, `gflownet_reweighted`, and `categorical_*`, `per_review_*` for IMDb |
| `schedule/{smoke,study,scaling}/` | per-method budget: protocol (`fresh` or `continuing`) and checkpoints `(updates, num_samples)` |
| `experiment/` | profiles that combine the above and set the sweep grid |

Adding a method: write the sampler class, add `configs/sampler/<name>.yaml` (its `_target_`) and
a schedule per profile, and list it in the experiment profiles.

**GFlowNet variants.** `gflownet` weights its draws equally (the paper's estimator), so sampling
costs no loss evaluations and any policy error becomes bias. `gflownet_reweighted` trains
identically, then uses the policy as an importance-sampling proposal, weighting each draw by
`R / P_w` with the exact path probability; this removes the policy's bias at `N * S` extra loss
evaluations per estimate. Sampler settings (learning rate, network width, proposal, chain
start) are those chosen by the tuning sweep, `experiment=tune`.

**Outputs.**

- `metrics.csv`: one row per method and checkpoint, with the problem parameters, cumulative cost
  (loss evaluations, gradient evaluations, wall-clock seconds) and the two gradient errors, plus
  diagnostics where they apply (importance-sampling ESS fraction, MCMC acceptance rate, GFlowNet
  training loss).
- `reference.yaml`, `reference.npz`: exact objective and gradients, and the predictor snapshot.

**How cost is measured.** Methods receive a wrapper that counts every loss evaluation, so nothing
is self-reported: a loss evaluation is one row passed to `loss`/`log_weight`; gradient evaluations
are counted separately. A checkpoint's cost is the setup/training prefix plus one gradient estimate,
including any loss evaluations the sampler makes while sampling (the reweighted GFlowNet's
log-weights). Under the `continuing` protocol that estimate is charged to its own checkpoint only,
never carried into later ones. The exact reference and error computations are never charged.
Gradients here are analytic for a toy model, so wall-clock times do not represent neural-network
backpropagation costs.

### Part B: tracking a predictor sequence (fresh start vs. reuse)

```sh
uv run gflownet-robustml experiment=sequence_smoke        # a few seconds
uv run gflownet-robustml -m experiment=sequence_study     # proposed grid, 72 jobs
uv run gflownet-robustml experiment=sequence_study sequence.step_length=1.0 problem.d=12
```

The sequence is normalized gradient descent on the exact `F_eps` (so every method sees the same
predictors): `sequence.steps` updates of Euclidean length `sequence.step_length`, clipped to the
parameter box. Each method in `methods` is a sampler plus an `arm`: `fresh` rebuilds the sampler at
every predictor; `reuse` keeps it (MCMC chain states, GFlowNet weights) and runs `updates` per later
predictor, `initial_updates` at the first. Stateless samplers (importance, exact) only have a fresh
arm. Output `sequence.csv` has one row per arm and predictor with the cost of that step, the
cumulative cost, the gradient errors against the exact reference at that predictor, and the
objective and realised step length of the sequence; `path.npz` holds the predictors and exact
gradients. Every step is charged for its own gradient estimate, as a training loop would need it.
This sequence uses the exact gradient, not the samplers' own.

### Part C: robust training with estimated gradients

```sh
uv run gflownet-robustml experiment=robust_smoke          # a few seconds
uv run gflownet-robustml -m experiment=robust_study       # proposed grid, 12 jobs
```

Every method takes projected gradient steps from the same predictor using its own estimate, next
to two controls: `erm` (clean loss) and `exact` (enumerated robust gradient, charged nothing).
`training.csv` has one row per method and checkpoint with the cost of reaching that predictor, the
gradient errors there and the exact train and test objectives; `training.npz` holds the predictor
trajectories. The report command turns them into `training_gap.csv` and `training_gap_d<d>.png`: the
share of the ERM-to-exact test gap each budget leaves open, against total cost.

### Analysing results

```sh
uv run gflownet-robustml-report multirun/study/<date>/<time> reports/study
# optional: --error error_per_observation   --gradient-weight 1
```

Cost is **model evaluations = loss evaluations + 3 x gradient evaluations**: a gradient evaluation
is a forward plus a backward pass, and a backward pass costs about two forward passes (Griewank &
Walther, 2008). Wall-clock seconds are reported as a second cost.

Reads every `metrics.csv` below the first folder and writes, into the second: `curves.csv`
(median over seeds with min/max) and for each dimension `error_vs_model_evaluations_d<d>.png` and
`error_vs_seconds_d<d>.png` (panels: gamma by tau; lines: methods; bands: seed range).
For part B results (folders containing `sequence.csv`, detected automatically) the same command
writes `sequence_curves.csv` (error per predictor step), `arm_summary.csv` (total cost and mean error
over the path per arm), `reuse_vs_fresh.csv` (median over seeds of the per-seed ratios reuse/fresh for
model evaluations, seconds and mean error; below 1 = reuse is cheaper / more accurate), and per
dimension, step length and budget `error_along_path_*.png` (error at each predictor; solid = reuse, dashed =
fresh) and `cost_vs_error_*.png` (total cost against mean error; filled = reuse, hollow = fresh).
Caveats: errors are against the exact enumeration; bands are seed ranges over different problem
instances, not confidence intervals.

### Paper figures

```sh
uv run python -m gflownet_robustml.analysis.paper_figures \
    multirun/study/<date>/<time> multirun/scaling/<date>/<time> \
    multirun/sequence_study/<date>/<time> multirun/robust_study/<date>/<time> reports/figures
```

Writes the figures of the four final sweeps as PDFs, plus `table_error.tex`. Give the dated sweep
folders: a parent folder would mix in older runs.

The final results (CSVs and run metadata) are committed as `results/6_1.tar.xz`. To rebuild the
figures from them, without rerunning the sweeps:

```sh
R=results/6_1
tar -xJf $R.tar.xz -C results
uv run python -m gflownet_robustml.analysis.paper_figures \
    $R/study/*/* $R/scaling/*/* $R/sequence_study/*/* $R/robust_study/*/* reports/figures
```

## Section 6.2: IMDb word substitutions

Robust training of the 769-parameter head of a frozen, fine-tuned BERT against synonym
substitutions. Every legal variant of a review is encoded once and cached, so exact robust
gradients are available as references and for evaluation.

### Inputs

Public downloads, about 700 MB, into the gitignored `outputs/`:

```sh
uv sync --group imdb
A=outputs/imdb-assets; mkdir -p $A/bert
curl -fL https://s3.amazonaws.com/fast-ai-nlp/imdb.tgz -o $A/imdb.tgz
curl -fL 'https://drive.usercontent.google.com/download?id=1Bp0xGybTLI24JDn4y3I7g6JGSAc7hZP6&export=download&confirm=t' -o $A/filtered.zip
curl -fL 'https://huggingface.co/jongador/bert-imdb-512/resolve/a649e72096531e5a5919acb652e1881fda30c160/{model.safetensors,config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json,vocab.txt}' -o "$A/bert/#1"
```

These are the IMDb reviews, the context-filtered synonyms of Ivgi and Berant (2021; the loader
checks the archive's digest) and the BERT checkpoint.

### Experiments

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
O=outputs/imdb
# Gradient accuracy along exact predictor paths, one job per learning rate
uv run --group imdb gflownet-robustml -m experiment=imdb_cohort1 hydra.sweep.dir=$O/cohort1
uv run --group imdb gflownet-robustml -m experiment=imdb_cohort2 hydra.sweep.dir=$O/cohort2
# Robust training: each sampler's gradients train its own head
uv run gflownet-robustml experiment=imdb_training hydra.run.dir=$O/training/linear
uv run gflownet-robustml experiment=imdb_training_mlp hydra.run.dir=$O/training/mlp
uv run gflownet-robustml experiment=imdb_training experiment.budget_divisor=10 hydra.run.dir=$O/training/budget10
uv run gflownet-robustml experiment=imdb_training experiment.budget_divisor=100 hydra.run.dir=$O/training/budget100
uv run gflownet-robustml experiment=imdb_training_cohort2 hydra.run.dir=$O/training/cohort2
# Gradient concentration in 64 random reviews, the reason for screening the cohorts
uv run --group imdb gflownet-robustml experiment=imdb_random hydra.run.dir=$O/random
```

| Profile | Contents |
| --- | --- |
| `imdb_cohort1` | 192 reviews of 40-200 words, enriched in vulnerable ones; 30 heads at learning rates 0.002, 0.01, 0.1 and 0.3; every sampler, five seeds |
| `imdb_cohort2` | the same on 192 reviews of 201-320 words, at 0.002 and 0.01 |
| `imdb_training` | 30 training steps per sampler on one half of cohort 1, exact evaluation on the other half, then swapped |
| `imdb_training_mlp` | the same for a two-layer head |
| `imdb_training_cohort2` | the heads of `imdb_training`, evaluated on cohort 2 |
| `imdb_random` | 64 unscreened reviews, no sampler |

The first run of a cohort screens the pool and encodes about 250k variants, which needs a GPU (CUDA
or Apple MPS) to be practical; later runs load the cache. Run the profiles in this order: training
reads the cohort's selection and cached features. In the loss-evaluation counts, an evaluation is
one dot product with cached features, so wall-clock times are not BERT timings.

### Report figure and tables

Open [IMDb results](notebooks/imdb_results.ipynb) to read them without running anything. To rebuild the
files used in the report:

```sh
tar -xJf results/imdb.tar.xz -C results
uv run python -m gflownet_robustml.imdb.paper_figures results/imdb reports/figures
```

This rebuilds the path figure, the three tables and the numbers quoted in the text
(`imdb_numbers.json`) from the committed results (CSVs and run metadata); give `outputs/imdb`
instead to use new runs. In the archive, the prior-IS runs of cohort 1 are in their own
`lr*-prior` folders, because that method was added later on the same exact paths.

## TFBind

Open [TFBind results](notebooks/tfbind_results.ipynb) to explore the fixed classifier,
sampler reuse and independent training on both datasets. The notebook reads saved CSVs.

```sh
uv run --locked --group notebook jupyter lab notebooks/tfbind_results.ipynb
```

The [TFBind8](notebooks/tfbind8.ipynb) and [TFBind10](notebooks/tfbind10.ipynb) notebooks
explain the data and label choices. See the [run guide](docs/tfbind.md) for
data setup, the Hydra profile `experiment=tfbind` and the main findings.

## Checks

- **Git hooks** (pre-commit): whitespace/yaml/toml hygiene, `uv.lock` freshness, ruff
  format + lint, pyright on every commit; pytest on every push. Hooks call `uv run`, so
  they use the versions pinned in `uv.lock`.
- **CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)): on pushes to `main` and on
  pull requests, runs `uv sync --locked`, `ruff format --check`, `ruff check`, `pyright`
  and `pytest`.

## Layout

```
src/gflownet_robustml/   library code: cli.py (hydra entry point), problems/, reference/,
                         metrics/, samplers/, experiments/, analysis/, imdb/, tfbind/
configs/                 hydra configs
tests/                   pytest suite (mirrors src/)
results/                 archived results of the report (CSVs and run metadata)
docs/overleaf/           project description and its LaTeX source
notebooks/               IMDb and TFBind result notebooks (optional `notebook` group)
```
