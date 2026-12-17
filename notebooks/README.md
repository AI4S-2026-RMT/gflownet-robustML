# Notebooks

## Results (`results.ipynb`)

```sh
uv sync --group notebook
uv run --group notebook jupyter lab notebooks/results.ipynb
```

Run all cells. It plots the large IMDB benchmark (`outputs/imdb-large/`): gradient
concentration, accuracy against cost, reuse across heads, and policy TV against gradient error.

Dropdowns redraw saved results only. Nothing is retrained. The plotting code is in
`results_plots.py`. This is an earlier study than the one in the report, and its saved outputs are
not in the repository, so rerunning the cells needs a local copy of them.

## TFBind

Open [TFBind results](tfbind_results.ipynb) to compare TFBind8 and TFBind10 side by side.
All plots are saved. Run All rebuilds them from the six CSVs in
[`results/tfbind/`](../results/tfbind/). See the [run guide](../docs/tfbind.md) for setup. The [TFBind8](tfbind8.ipynb) and
[TFBind10](tfbind10.ipynb) dataset notebooks need the raw files only for reruns.

```sh
uv run --locked --group notebook jupyter lab notebooks/tfbind_results.ipynb
```
