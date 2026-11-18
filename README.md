# gflownet-robustML

Learning discrete adversarial distributions with GFlowNets for entropy-regularized
Wasserstein DRO (AI4Science course project). The paper source lives in
[docs/overleaf/](docs/overleaf/).

## Setup

Requires [uv](https://docs.astral.sh/uv/). The virtual environment is created in `./.venv`:

```sh
uv sync
uv run pre-commit install --install-hooks   # one-time: enable git hooks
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

## Running

Runs are configured with [hydra](https://hydra.cc) (configs in [configs/](configs/)):

```sh
uv run gflownet-robustml                    # default config
uv run gflownet-robustml seed=3 name=foo    # override values
uv run gflownet-robustml -m seed=0,1,2      # sweep over seeds
uv run gflownet-robustml --cfg job          # print the resolved config
```

Each run writes to `outputs/<name>/<date>/<time>/` (sweeps: `multirun/...`), including hydra's
`.hydra/` snapshot of the config and a `metadata.json` (resolved config, seed, git commit and
dirty flag, Python/platform). Both directories are gitignored.

The Section 6.1 runners support fixed-predictor comparisons, common predictor
sequences with fresh starts versus reuse, robust training, and a separable scaling
control. Start with `uv run gflownet-robustml +experiment=smoke`.
See [the experimental protocol](docs/experiments_6_1.md) for full commands,
cost-accounting rules, configurations and interpretation limits.
The first completed study is described in [the results report](docs/results_6_1.md).

Plot the current Section 6.1 results and the large IMDB benchmark in the
[results notebook](notebooks/results.ipynb):

```sh
uv run --group notebook jupyter lab notebooks/results.ipynb
```

The older [interactive explorer](notebooks/section61_explorer.ipynb) also runs small new
experiments. Its saved-result panels read the first study (`outputs/section61/`), from
before the GFlowNet fix. New experiments start only when you press its Run button and
are saved under `outputs/section61/notebook/live/`.
Notebook dependencies are optional; the ordinary environment and CI use the default groups.

The IMDB application has an [enumerable gradient benchmark](docs/imdb_restricted.md)
a [larger exact benchmark](docs/imdb_medium.md) with hundreds of variants per review,
a [large exact benchmark](docs/imdb_large.md) with about 99k variants and matched budgets,
and an [end-to-end BERT training-size grid](docs/imdb_full.md) using the full substitution space.

## Checks

- **Git hooks** (pre-commit): whitespace/yaml/toml hygiene, `uv.lock` freshness, ruff
  format + lint, pyright on every commit; pytest on every push. Hooks call `uv run`, so
  they use the versions pinned in `uv.lock`.
- **CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)): on pushes to `main` and on
  pull requests, runs `uv sync --locked`, `ruff format --check`, `ruff check`, `pyright`
  and `pytest`.

## Layout

```
src/gflownet_robustml/   library code (cli.py = hydra entry point)
configs/                 hydra configs
tests/                   pytest suite (mirrors src/)
docs/                    documentation; docs/spec_6_1.md is the experiment spec,
                         docs/overleaf holds the paper source
docs/tex/                LaTeX versions of docs/*.md and main.tex (generated)
```

The Markdown docs are the source. After editing one, regenerate the LaTeX with
`python docs/tex/build.py` (standard library only); a test fails while they differ.
Compile with `pdflatex main.tex` twice inside `docs/tex/`, or upload that folder to Overleaf.
