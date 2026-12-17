# Notebooks

## Results (`results.ipynb`)

```sh
uv sync --group notebook
uv run --group notebook jupyter lab notebooks/results.ipynb
```

Run all cells. It plots the large IMDB benchmark (`outputs/imdb-large/`): gradient
concentration, accuracy against cost, reuse across heads, and policy TV against gradient error.

Dropdowns redraw saved results only. Nothing is retrained. The plotting code is in
`results_plots.py`. Text numbers match `docs/imdb_large.md`.
