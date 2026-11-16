# gflownet-robustML

Learning discrete adversarial distributions with GFlowNets for entropy-regularized
Wasserstein DRO (AI4Science course project). The paper source lives in
[docs/overleaf/](docs/overleaf/).

## Setup

Requires [uv](https://docs.astral.sh/uv/). The virtual environment is created in `./.venv`:

```sh
uv sync
uv run pre-commit install   # one-time: enable git hooks
```

## Everyday commands

| Task | Command |
| --- | --- |
| Format | `uv run ruff format .` |
| Lint | `uv run ruff check .` (add `--fix` to auto-fix) |
| Type check | `uv run pyright` |
| Tests | `uv run pytest` |
| All hooks on all files | `uv run pre-commit run --all-files` |

## Layout

```
src/gflownet_robustml/   library code
tests/                   pytest suite (mirrors src/)
docs/                    documentation; docs/overleaf holds the paper source
```
