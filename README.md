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

## Checks

- **Git hooks** (pre-commit): whitespace/yaml/toml hygiene, `uv.lock` freshness, ruff
  format + lint, pyright on every commit; pytest on every push. Hooks call `uv run`, so
  they use the versions pinned in `uv.lock`.
- **CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)): on pushes to `main` and on
  pull requests, runs `uv sync --locked`, `ruff format --check`, `ruff check`, `pyright`
  and `pytest`.

## Layout

```
src/gflownet_robustml/   library code
tests/                   pytest suite (mirrors src/)
docs/                    documentation; docs/overleaf holds the paper source
```
