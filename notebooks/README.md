# Notebooks

## Results (`results.ipynb`)

```sh
uv sync --group notebook
uv run --group notebook jupyter lab notebooks/results.ipynb
```

Run all cells. Part I plots the Section 6.1 rerun (`outputs/section61-v2/`); Part II plots
the large IMDB benchmark (`outputs/imdb-large/`). The figures cover:
- where each method wins;
- accuracy against loss evaluations and seconds;
- matched budgets, larger d, and reuse along a predictor path;
- trained predictors;
- the IMDB gradient concentration, accuracy against cost, reuse across heads, and policy TV
  against gradient error.

Dropdowns redraw saved results only. Nothing is retrained. The plotting code is in
`results_plots.py`. Text numbers match `docs/results_6_1.md` and `docs/imdb_large.md`.

## Section 6.1 explorer (`section61_explorer.ipynb`)

Its saved-result panels still read the first study (`outputs/section61/`), from before the
GFlowNet fix; use `results.ipynb` for the current results.

From the repository root:

```sh
uv sync --group notebook
uv run --group notebook jupyter lab notebooks/section61_explorer.ipynb
```

Select the project Python kernel and run all cells. The first three panels browse
the saved fixed-predictor, reuse and training studies. The fixed-predictor selector
also includes the d=32,64 separable scaling controls. Those controls filter measured
results; they do not interpolate or run new training.

The final panel runs new, bounded experiments through the same Hydra runner.
Change d, gamma, tau, seed, observations, samples, proposal flip probability,
classifier-snapshot bound, adaptation budget and GFlowNet capacity. Press the
button explicitly to run. New configs, code snapshots, references, estimates,
logs and comparison figures go to `outputs/section61/notebook/live/<timestamp>/`.
They never enter the reported study's summaries.

`section61_widgets.py` contains the controls and plotting code. The notebook itself
stays free of generated outputs. The locally executed copy is
`outputs/section61/notebook/section61_explorer.executed.ipynb`.

The notebook expects the study outputs already present in this workspace.
[Reproduction commands](../docs/experiments_6_1.md) recreate missing datasets.
Three-seed shading shows observed ranges, not confidence intervals; objective
differences are reported in loss units. Near a stationary point, inspect absolute
gradient errors alongside relative errors.

Validation executes every notebook cell, changes all panel types, checks the
large-d restrictions and method-specific budgets, and runs all five samplers on
a small problem twice. It verifies independent evaluation counts, master-seed
propagation and bitwise-identical gradient estimates. Local validation artifacts
are retained in `outputs/section61/notebook/`.

Review: `uv run --group notebook ruff check notebooks`, `uv run pyright`,
`uv run pytest`, and the repository pre-push hooks. Suggested commit:
`feat(notebooks): Add interactive Section 6.1 results explorer and sampler playground`.
