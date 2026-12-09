# gflownet-robustML

Learning discrete adversarial distributions with GFlowNets for entropy-regularized
Wasserstein DRO (EPFL AI4Science course project). The paper source lives in
[docs/overleaf/](docs/overleaf/); [docs/spec_6_1.md](docs/spec_6_1.md) translates its
Section 6.1 (controlled classification with binary measurements) into what the code implements.

The repository contains:

- a shared core: problems, exact enumeration references, cost accounting and samplers
  (exact coordinatewise, importance sampling, Metropolis MCMC, a conditional GFlowNet trained
  with trajectory balance, optionally reweighted), plus categorical versions of the samplers;
- two sets of Section 6.1 experiment runners (see [Two runner sets](#two-runner-sets));
- the IMDB word-substitution application (Section 6.2).

## Setup

Requires [uv](https://docs.astral.sh/uv/). The virtual environment is created in `./.venv`:

```sh
uv sync
uv run pre-commit install --install-hooks   # one-time: enable git hooks
```

Optional dependency groups, not needed for Section 6.1 or CI:

```sh
uv sync --group imdb       # transformers, for the IMDB application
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

## Two runner sets

Runs are configured with [hydra](https://hydra.cc) (configs in [configs/](configs/)); pick a
profile with `experiment=<name>`. Section 6.1 was implemented twice in parallel, and both
versions are kept for now:

| | Final-study runners | First-study runners |
| --- | --- | --- |
| Purpose | the study reported in the paper | reproduce [docs/results_6_1.md](docs/results_6_1.md) |
| Profiles | `smoke`, `study` (part A), `sequence_smoke`, `sequence_study` (part B) | `fixed_smoke`, `fixed_study`, `grid`, `mcmc_budget`, `sequence`, `training`, `scaling`, `analyze` |
| Code | `experiments/fixed_classifier.py`, `experiments/predictor_sequence.py`, `analysis/` | `experiments/{fixed,grid,sequence,training,analysis}.py` |
| Entry point | profile sets `runner:` | profile sets `experiment._target_` |
| Documented in | this README | [docs/experiments_6_1.md](docs/experiments_6_1.md) |

Both use the same problems, samplers and cost-accounting rules. Their predictor snapshots are
drawn differently, though, so individual instances differ between the two sets. New work goes into the final-study runners. The first-study runners will be
removed once the final study covers what `docs/results_6_1.md` reports (robust training and the
scaling control are not yet ported).

Every job writes to `outputs/<name>/<date>/<time>/` (sweeps: `multirun/...`; both gitignored),
including hydra's `.hydra/` snapshot and a `metadata.json` (resolved config, seed, git commit and
dirty flag, environment).

## Section 6.1: final-study runners

### Part A: gradient error vs. cost at a fixed predictor

The default experiment. Gradient-estimation error against total cost, at one fixed predictor,
for every sampler on the same problem instance.

```sh
uv run gflownet-robustml                        # smoke profile, one tiny instance (seconds)
uv run gflownet-robustml -m                     # smoke sweep over gamma in {0, 1}
uv run gflownet-robustml -m experiment=study    # the proposed grid: d x gamma x tau x seed (108 jobs)
uv run gflownet-robustml experiment=study problem.d=12 problem.gamma=1 problem.tau=0.1 seed=2
uv run gflownet-robustml --cfg job              # print the resolved config
```

For timing comparisons, limit BLAS threads too (the runner already sets one torch thread):
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run gflownet-robustml ...`.

**Configuration groups**

| Group | Contents |
| --- | --- |
| `problem/` | the binary-classification instance: `d`, `gamma`, `lam`, `tau`, `n`, `n_test` |
| `predictor/` | how the fixed predictor snapshot is drawn (`classifier/` is the first-study equivalent) |
| `sampler/` | one yaml per method: `exact_independent`, `importance`, `mcmc_individual`, `mcmc_joint`, `gflownet`, `gflownet_reweighted`, and `categorical_*` for IMDB |
| `schedule/{smoke,study}/` | per-method budget: protocol (`fresh` or `continuing`) and checkpoints `(updates, num_samples)` |
| `reference/` | the separable reference used by the first-study scaling control |
| `experiment/` | profiles that combine the above and set the sweep grid |

Adding a method: write the sampler class, add `configs/sampler/<name>.yaml` (its `_target_`) and
a schedule per profile, and list it in the experiment profiles.

**GFlowNet variants.** `gflownet` weights its draws equally (the paper's estimator), so sampling
costs no loss evaluations and any policy error becomes bias. `gflownet_reweighted` trains
identically, then uses the policy as an importance-sampling proposal, weighting each draw by
`R / P_w` with the exact path probability; this removes the policy's bias at `N * S` extra loss
evaluations per estimate. Both use learning rate 1e-3 until the tuning sweep.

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
This sequence uses the exact gradient; robust training with the samplers' own gradients (part C)
currently exists only in the first-study `training` profile.

### Analysing results

```sh
uv run gflownet-robustml-report multirun/study/<date>/<time> reports/study
# optional: --error error_per_observation   --target 0.1 --target 0.03
```

Reads every `metrics.csv` below the first folder and writes, into the second: `curves.csv`
(median over seeds with min/max), `cost_to_target.csv` (cheapest checkpoint reaching a given
relative error), and for each dimension `error_vs_loss_evaluations_d<d>.png` and
`error_vs_seconds_d<d>.png` (panels: gamma by tau; lines: methods; bands: seed range).
For part B results (folders containing `sequence.csv`, detected automatically) the same command
writes `sequence_curves.csv` (error per predictor step), `arm_summary.csv` (total cost and mean error
over the path per arm), `reuse_vs_fresh.csv` (median over seeds of the per-seed ratios reuse/fresh for
loss evaluations, seconds and mean error; below 1 = reuse is cheaper / more accurate), and per
dimension and step length `error_along_path_*.png` (error at each predictor; solid = reuse, dashed =
fresh) and `cost_vs_error_*.png` (total cost against mean error; filled = reuse, hollow = fresh).
Caveats: errors are against the exact enumeration; bands are seed ranges over different problem
instances, not confidence intervals; "cost to target" uses the true error, so it is an oracle
diagnostic, not a stopping rule. The exact coordinatewise sampler's cost does not depend on the
sample count, so its curve is vertical in the loss-evaluation plots.

## Section 6.1: first-study runners

The first completed study covers fixed predictors, a matched-budget MCMC check, predictor
sequences, robust training, a separable scaling control at d = 32, 64 and a network-capacity
diagnostic. [docs/experiments_6_1.md](docs/experiments_6_1.md) has the commands, cost rules and
interpretation limits, and [docs/results_6_1.md](docs/results_6_1.md) the results. For example:

```sh
uv run gflownet-robustml experiment=fixed_smoke
uv run gflownet-robustml experiment=grid hydra.run.dir=outputs/section61-v2/fixed-grid
```

The [results notebook](notebooks/results.ipynb) plots that study and the large IMDB benchmark
from saved outputs (`uv run --group notebook jupyter lab notebooks/results.ipynb`); see
[notebooks/README.md](notebooks/README.md). The older
[interactive explorer](notebooks/section61_explorer.ipynb) reads the study before the GFlowNet fix
and can run small new experiments.

## Section 6.2: IMDB word substitutions

Needs `uv sync --group imdb`. The application has an
[enumerable gradient benchmark](docs/imdb_restricted.md),
a [larger exact benchmark](docs/imdb_medium.md) with hundreds of variants per review,
a [large exact benchmark](docs/imdb_large.md) with about 99k variants and matched budgets,
and an [end-to-end BERT training-size grid](docs/imdb_full.md) using the full substitution space
(profiles `imdb_restricted`, `imdb_medium`, `imdb_large`, `imdb_full`).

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
                         metrics/, samplers/, experiments/, analysis/, imdb/
configs/                 hydra configs
tests/                   pytest suite (mirrors src/)
notebooks/               result notebooks (optional `notebook` group)
docs/                    spec_6_1.md (experiment spec), experiments_6_1.md and results_6_1.md
                         (first study), imdb_*.md (Section 6.2); docs/overleaf holds the paper
docs/tex/                LaTeX versions of docs/*.md and main.tex (generated)
```

The Markdown docs are the source. After editing one, regenerate the LaTeX with
`python docs/tex/build.py` (standard library only); a test fails while they differ.
Compile with `pdflatex main.tex` twice inside `docs/tex/`, or upload that folder to Overleaf.
