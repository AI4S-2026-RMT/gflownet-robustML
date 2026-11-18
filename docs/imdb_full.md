# IMDB training with the full word-substitution space

Every sampled review uses the authors’ complete cached list of context-filtered alternatives
at every editable position, with at most $\lceil 0.1\times\text{word count}\rceil$ substitutions. Candidate
lists are deduplicated, and the original word is always available. BERT reads the first
480 WordPiece tokens of each edited review. Edits beyond the model input can consume the
edit budget. Multiple substitutions may change how a human reads a review. The labels used
here are the original IMDB labels.

## Training-size comparison

The grid uses balanced, nested samples of 16, 32, and 64 distinct training reviews. Sampling
is from the official train split with a full-text match in the published synonym cache. We
select the balanced 64-review test set first and exclude matching review texts from training.
One seed is shared across grid sizes. Each cell starts from the same IMDB-fine-tuned uncased
BERT-base. The encoder and classifier are both updated with AdamW for two epochs, using two
samples per review and two reviews per optimizer step. The experiment measures additional
robust fine-tuning of an existing classifier.

For a review variant with loss $L$ and $k$ changed words, the target probability is proportional
to $\exp((L-\lambda k)/(\lambda\varepsilon))$, with $\lambda=0.25$ and $\varepsilon=2$. All three samplers exploit the known edit
penalty. A suffix dynamic program computes the mass of all possible completions under the
transport prior, which gives each legal variant probability proportional to $\exp(-k/\varepsilon)$.
This permits exact draws from the prior without having to list every review variant.

- IS draws from the transport prior and normalizes $\exp(L/(\lambda\varepsilon))$ over each review’s draws.
- Independence Metropolis proposes from the same prior. The acceptance ratio depends only
  on the difference in classifier losses. Two chains per review persist across epochs and
  take two transitions per visit. Current states are rescored at the updated predictor.
- The conditional GFlowNet starts at the transport prior and learns corrections to word-choice
  logits by trajectory balance. It uses hashed word embeddings, position, a pooled review
  representation, and the sentiment label. Choices follow a fixed order with a shared
  edit budget. Two sampler updates of two trajectories each are charged per review visit,
  followed by fresh draws for the BERT update.

The reported cost includes model setup, reward scoring, sampler adaptation, gradient forward
and backward passes, and optimizer steps. Evaluation and model serialization are excluded
from method training seconds. Forward and backward counts are review rows. The methods have
identical predictor update counts at a given size and different forward-scoring budgets.

## Held-out evaluation

Every predictor sees the same original reviews and the same eight random variants per
review drawn once from the transport prior. Panel accuracy counts a review as correct only
when the model classifies its original and all eight variants correctly. Panel maximum
loss averages the largest gold-label cross-entropy per review across that same panel.
This estimates performance under a finite random challenge. A stronger search can find
additional errors. With 64 test reviews, one changed outcome moves accuracy by 1.5625
percentage points. The values across training sizes are paired observations on one test set.

## Measured results

The nine end-to-end fine-tuning runs completed in 21.9 minutes on the Apple M4 GPU,
including data preparation, held-out evaluation and serialization. The initial checkpoint
correctly classified all nine versions of 53/64 held-out reviews (82.8%). Clean accuracy
started at 57/64 (89.1%). Entries below are the final numbers of held-out reviews for which
all nine versions were correctly classified, followed by cumulative training time.

| Distinct training reviews | IS | Metropolis | GFlowNet |
|---:|---:|---:|---:|
| 16 | 47/64 (18 s) | 47/64 (18 s) | 48/64 (28 s) |
| 32 | 49/64 (35 s) | 51/64 (47 s) | 48/64 (43 s) |
| 64 | 52/64 (91 s) | 50/64 (161 s) | 50/64 (140 s) |

IS at 64 training reviews was the strongest final checkpoint by panel accuracy (52/64).
All nine final checkpoints scored below the initial checkpoint on this panel. With one seed
and a small test set, the grid provides no reliable ranking across samplers. At the largest
size, all three methods used 256 backward rows. IS, Metropolis and the GFlowNet used 512,
1,024 and 768 forward rows, respectively. The shared challenge panel is sampled from the
transport prior with a fixed, small budget; stronger evaluation could change the ranking.

A linear extrapolation from the 64-review timings to 25,000 reviews gives about 43 hours
for all three methods at two epochs and one seed on this machine, excluding evaluation and
serialization. This is a throughput estimate only. Corpus-scale execution would also need
candidate coverage and alignment for all intended reviews.

## Reproduction

Follow the asset download instructions in [the restricted experiment](imdb_restricted.md).
Then run the following command, choosing a new output directory for each sweep.

```sh
OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run --group imdb gflownet-robustml -m \
  +experiment=imdb_full experiment.train_per_label=8,16,32 experiment.device=auto \
  hydra.sweep.dir=outputs/imdb-full/size-grid
```

Each size saves the exact reviews, candidate sets, evaluation edits, per-review evaluation
arrays, a CSV of checkpoints, and each final predictor. Use the pinned tokenizer from the
shared BERT asset directory with the saved predictors. The original assets, candidate
filters, and BERT revision are documented in the [pilot protocol](imdb_restricted.md).
