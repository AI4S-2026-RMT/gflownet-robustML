# TFBind · Three experiments on two datasets

## Explore the results

Open [TFBind results](../notebooks/tfbind_results.ipynb) to read the complete notebook without running any cells. Each figure shows TFBind8 on the left and TFBind10 on the right. Part C shows all three radii. The appendix includes tracking curves at every speed and budget and the stricter error targets.

To rebuild the plots from the six CSVs, run this command from the repository root with Python 3.12 and uv, then choose **Run All**. The [plotting helper](../notebooks/tfbind_plots.py) uses no raw data.

```sh
uv run --locked --group notebook jupyter lab notebooks/tfbind_results.ipynb
```

| Part | Question | TFBind8 | TFBind10 |
|---|---|---|---|
| A · Fixed | Which gradient estimator is most accurate for the cost? | [48 estimates](../results/tfbind/tfbind8_fixed.csv) | [48 estimates](../results/tfbind/tfbind10_fixed.csv) |
| B · Tracking | How much do sharing and reuse help at equal cost? | [972 estimates](../results/tfbind/tfbind8_tracking.csv) | [972 estimates](../results/tfbind/tfbind10_tracking.csv) |
| C · Training | Does a better estimate improve prediction? | [300 runs](../results/tfbind/tfbind8.csv) | [300 runs](../results/tfbind/tfbind10.csv) |

## Prepare the data for reruns

Only the dataset notebooks and experiment jobs need the pinned Parquet files. The loader verifies their checksums. Skip the downloads if these files are already in place.

```sh
mkdir -p outputs/tfbind8-data outputs/tfbind10-data
curl -fL 'https://huggingface.co/datasets/sci-modeling-bench/design-bench/resolve/d8b9ea3c78ed33edf0869a427940a0651eb49f52/data/tfbind8/six6_ref_r1.parquet' \
  -o outputs/tfbind8-data/six6_ref_r1.parquet
curl -fL 'https://huggingface.co/datasets/sci-modeling-bench/design-bench/resolve/51155f061b77c9f56a0ad8cf3b04c4ae481a7274/data/tfbind10_pho4/observations.parquet' \
  -o outputs/tfbind10-data/observations.parquet
```

```sh
uv run --locked --group notebook --with pyarrow==23.0.1 jupyter lab notebooks/tfbind8.ipynb notebooks/tfbind10.ipynb
```

[TFBind8](../notebooks/tfbind8.ipynb) and [TFBind10](../notebooks/tfbind10.ipynb) show the training score distribution, threshold and class preservation by distance on split 0. Neither notebook trains a model.

## Run the experiments

The [Hydra profile](../configs/experiment/tfbind.yaml) uses the project CLI and [TFBind runner](../src/gflownet_robustml/tfbind/study.py). Start with one quick job, then run the complete sweep when needed.

```sh
# Quick check of A on TFBind8
uv run --locked --with pyarrow==23.0.1 gflownet-robustml experiment=tfbind tfbind.quick=true

# Rerun B only on both datasets
uv run --locked --with pyarrow==23.0.1 gflownet-robustml -m experiment=tfbind tfbind.part=tracking

# Train radius 1 alone on both datasets, across all five splits and three budgets
uv run --locked --with pyarrow==23.0.1 gflownet-robustml -m experiment=tfbind tfbind.part=training 'tfbind.training_radii=[1]'

# Full sweep, six jobs covering both datasets and all three parts
uv run --locked --with pyarrow==23.0.1 gflownet-robustml -m experiment=tfbind
```

- Limit the sweep by appending `tfbind.length=10`, `tfbind.part=fixed,tracking` or `tfbind.part=training`. Without `-m`, the defaults select part A on TFBind8.
- To check the pipeline quickly, append `tfbind.quick=true`. A uses the smallest budget and one sampler seed, B uses the slow path at medium budget with one sampler seed and C runs split 0 at radius 2 with the low budget. Quick runs and single-radius runs are partial results. The full notebook reads all three radii.
- C is the expensive part. Append `tfbind.workers=5` to run its five splits in parallel if memory permits. The default is one worker. A and B use split 0 and sampler seeds 0 to 2. C uses seeds 0 to 4 for the splits and the samplers.
- A single job writes under `outputs/tfbind/<date>/<time>/`. A sweep writes under `multirun/tfbind/<date>/<time>/<job-number>/`. Each job saves a CSV, Hydra configuration, metadata and a source snapshot. The training CSVs summarize the runs without storing model weights.
- To inspect a new **complete** sweep, change `folder` in the results notebook to the timestamp directory, for example `root / "multirun" / "tfbind" / "<date>" / "<time>"`, substituting the actual date and time. Run All again. To publish that sweep, copy only the six CSVs from its numbered subdirectories into `results/tfbind/` after review. Hydra leaves the published tables untouched.

For a B-only sweep, set `tracking_folder` to the new sweep's timestamp directory and use `plots.load(folder, tracking_folder=tracking_folder)` in the notebook. It will read A and C from the original folder.

## What to look for

We predict whether a complete input has a score above the training 90th percentile. TFBind8 uses [SIX6 E-scores](https://doi.org/10.1126/science.aad2257). TFBind10 uses [Pho4 replicate counts](https://pmc.ncbi.nlm.nih.gov/articles/PMC5910820/) pooled by the [benchmark convention](https://github.com/xukp20/sci-modeling-bench/blob/main/docs/suites/design-bench/tfbind10-pho4.md). We group reverse complements, train on 25% of groups, test on 50% and leave 25% unused. Only measured training endpoints of the anchor's class are eligible for robust training.

**A · Fixed classifier.** Estimate the gradient at the same starting head on 64 balanced examples at radius 2. We use the same frozen encoder and update only the last linear layer in all three experiments. Compare error against both loss calls and time. At the highest budget, IS had the smallest median per-example error on both panels. Exact enumeration was cheaper in queries at that budget.

**Metropolis** denotes two independent Metropolis-Hastings chains per example. They start at the original example and keep their last states when the classifier changes. Each update pays to rescore both states. Only the GFlowNet has a restart comparison.

**B · Tracking.** Each sampler sees the same six heads on eight balanced examples at radius 2. Exact gradient descent generates the paths. Learning rates 0, 0.05 and 0.25 give stationary, slow and fast paths. The CSV records the average total variation distance between successive exact target distributions in `target_tv`. Step 0 is the common starting head. For each seed we average errors over steps 1 to 5 and charge all six steps. We then take the median across three seeds.

The original comparison is the slow path at medium budget. The first three columns use reweighted GFNs. The equal-weight GFN also retains one shared policy.

| Per-example error | Shared, restarted | Separate, retained | Shared, retained | Equal-weight GFN | IS | Metropolis |
|---|---:|---:|---:|---:|---:|---:|
| TFBind8 | 48.57% | 55.89% | 13.53% | 49.77% | 3.19% | 8.11% |
| TFBind10 | 36.64% | 38.04% | 7.99% | 23.40% | 3.05% | 6.80% |

**Cost to reach a target.** Use the lowest tested tier whose median per-example error meets the threshold. On the slow TFBind8 path, the shared retained GFN reaches 20% with 13,872 queries versus 55,344 for either restarting or keeping separate policies. That saves 41,472 queries (75%) on this grid. At 10% both shared GFNs need the high tier and the separate policies miss the target. On TFBind10 the shared retained GFN still saves 75% at 10% error on the slow path, though IS reaches 10% with just 3,504 queries. The notebook shows each qualifying tier's actual queries and elapsed time. The three tiers give a coarse comparison on one panel per dataset.

**Effect of speed.** At high budget on TFBind8, reuse barely changes per-example error on the slow path (3.67% to 3.61%) and helps on the fast path (10.19% to 4.14%). On TFBind10, reuse helps at high budget on both paths. IS beats the shared retained GFN on per-example error in all 18 dataset, speed and budget combinations. The mean-gradient ranking can differ. For example, the high-budget fast TFBind8 path gives 0.0317 for the shared retained GFN and 0.0359 for IS.

**C1 · Choosing a radius.** Parts A and B hold the training radius at 2. Part C compares maximum distances 1, 2 and 3 using the same splits, anchors, starting heads and budgets. The radius 1 baseline leaves 3.91% of TFBind8 anchors and 10.23% of TFBind10 anchors without a measured same-class neighbor other than themselves. Radius 2 covers every sampled anchor on these splits. Radius 3 increases the size of the sampling problem while keeping the same-class filter.

For each dataset, compare training radii **within a test column**. The entries are five-split means for exact DRO after 50 updates. The three test columns use the same held-out inputs with different maximum distances. Neighbors exclude the original.

| Dataset | Train radius | Mean neighbors | Test loss r=1 | Test loss r=2 | Test loss r=3 |
|---|---:|---:|---:|---:|---:|
| TFBind8 | 1 | 4.2 | 0.5070 | 0.8703 | 1.3333 |
| TFBind8 | 2 | 42.3 | **0.4808** | 0.5427 | 0.5977 |
| TFBind8 | 3 | 249.3 | 0.5024 | **0.5326** | **0.5545** |
| TFBind10 | 1 | 4.5 | **0.5213** | 0.6365 | 0.7737 |
| TFBind10 | 2 | 62.7 | 0.5345 | **0.5638** | 0.5888 |
| TFBind10 | 3 | 513.9 | 0.5508 | 0.5673 | **0.5806** |

Training at radius 3 wins on the widest test in every split. The radius 1 test favors smaller training radii on both datasets. Radius 3 serves as a stress test. The experiment makes no assumption that three substitutions usually preserve the binding class or occur together in nature.

**C2 · Independent training.** Start each head at the same parameters. Train for 50 updates at learning rate 0.05 on 1,024 balanced examples. ERM uses the original inputs. Exact DRO enumerates each allowed neighborhood. Every sampled method follows its own gradient. We recompute the exact gradient at that head for diagnostics outside the training timer.

At the highest matched budget, IS gave the lowest per-example gradient error in all 10 radius 1 comparisons across both datasets. The reweighted GFN won all 10 at radius 2 and 8 of 10 at radius 3. **Metropolis came closest to exact test loss** in 16 of 18 combinations of dataset, radius and budget among IS, Metropolis and the reweighted GFN. The reweighted GFN came closest in both high-budget radius 1 cases. The table shows high-budget five-split means. We take the absolute difference from exact within each split before averaging.

| Dataset | Radius | Exact test loss | IS gap | Metropolis gap | Reweighted GFN gap |
|---|---:|---:|---:|---:|---:|
| TFBind8 | 1 | 0.506950 | 0.000197 | 0.000055 | 0.000031 |
| TFBind8 | 2 | 0.542748 | 0.004123 | 0.000112 | 0.002458 |
| TFBind8 | 3 | 0.554516 | 0.002450 | 0.000115 | 0.002261 |
| TFBind10 | 1 | 0.521323 | 0.000099 | 0.000012 | 0.000008 |
| TFBind10 | 2 | 0.563822 | 0.000145 | 0.000029 | 0.000048 |
| TFBind10 | 3 | 0.580643 | 0.000105 | 0.000016 | 0.000050 |

Differences were larger at low budget, especially on TFBind8. With cached features the GFN also took much longer to train. These findings concern 33 trainable head parameters, one sampler seed per split and five overlapping splits. In A and B the samplers share a predictor path. In C they visit different heads, so the gradient errors answer a different question.

## Tracking budgets

| Part B tier | Reweighted policy batches | Draws per example | Query cap per head | Six-head cap |
|---|---:|---:|---:|---:|
| Low | 8 | 8 | 584 | 3,504 |
| Medium | 32 | 32 | 2,312 | 13,872 |
| High | 128 | 128 | 9,224 | 55,344 |

- The cap includes eight original scores, 64 losses per policy batch and eight examples' final draws. Separate GFNs split the batches evenly. The equal-weight GFN spends its unused scoring budget on 1, 4 or 16 extra batches. IS uses all queries for draws. Metropolis spends 16 per head rescoring two chains per example.
- On the stationary path, retained policies cache the original scores after step 0, saving 40 calls over five transitions. The CSV reports actual cumulative `loss_queries`, `gradient_rows` and `seconds`. Timing includes setup and adaptation and excludes computing the exact path and diagnostics.
- Exact enumeration takes only 340 distinct queries per head on TFBind8 and 506 on TFBind10. It costs fewer queries than every sampled tier on these small panels. A stationary exact gradient could also be computed once and reused.

## Training budgets and metrics

| Part C tier | Batches per step | Draws per example | Queries for reweighted GFN, IS and Metropolis | Queries for equal-weight GFN and matched controls |
|---|---:|---:|---:|---:|
| Low | 100 | 4 | 576,000 | 371,200 |
| Medium | 300 | 16 | 1,830,400 | 1,011,200 |
| High | 1,000 | 64 | 6,528,000 | 3,251,200 |

- Each policy batch uses 64 losses. Reweighting scores the final draws. Compare `weighted` to `is` and `mh`, and `flow` to `is_native` and `mh_native`. The CSV keys `mh` and `mh_native` both use persistent Metropolis at different query budgets. Gradient evaluations and seconds are reported separately. Jobs ran concurrently, so timings are indicative.
- `stacked` is relative error across the per-example gradient matrix. `update_error` is the Euclidean error of the mean gradient. Errors can cancel in the average. Both are averaged over updates. ERM optimizes a different objective.
- `mean_neighbors` and `isolated` describe the 1,024 training anchors. The `exact_test_r1`, `exact_test_r2` and `exact_test_r3` columns give the exact reference head's losses on three fixed evaluation neighborhoods. They repeat across methods within a split and training radius. The notebook reads one reference per split and radius.
- `robust_loss` averages $0.25 \log \sum_j q(j) \exp(4 \times \mathrm{loss}(j))$ on same-class test neighborhoods, giving equal weight to both classes. The prior $q$ is proportional to $\exp(-\mathrm{distance}/(0.125 \times \mathrm{length}))$ and normalized within each neighborhood, including the original.
- `balanced` averages class recalls. `preserved` and `changed` score training-to-test pairs exactly at the indicated distance against the test endpoint's own class, balancing directions. `strict` requires a correct original and all same-class test neighbors through the radius, excluding empty neighborhoods. `disagreement` and `probability_mae` compare predictions with exact DRO.
