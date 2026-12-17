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
