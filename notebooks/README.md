# Notebooks

## IMDb

Open [IMDb results](imdb_results.ipynb) for the report's IMDb figure and tables. All outputs are saved.
Run All rebuilds them from [`results/imdb.tar.xz`](../results/imdb.tar.xz), with the code that makes
the report's figure and tables.

```sh
uv run --locked --group notebook jupyter lab notebooks/imdb_results.ipynb
```

## TFBind

Open [TFBind results](tfbind_results.ipynb) to compare TFBind8 and TFBind10 side by side.
All plots are saved. Run All rebuilds them from the six CSVs in
[`results/tfbind/`](../results/tfbind/). See the [run guide](../docs/tfbind.md) for setup. The [TFBind8](tfbind8.ipynb) and
[TFBind10](tfbind10.ipynb) dataset notebooks need the raw files only for reruns.

```sh
uv run --locked --group notebook jupyter lab notebooks/tfbind_results.ipynb
```
