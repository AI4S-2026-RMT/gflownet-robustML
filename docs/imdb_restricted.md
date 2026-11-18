# Restricted IMDB gradient experiment

We compared estimators of the robust **classification-head gradient** on real movie
reviews: importance sampling, Metropolis and three GFlowNet variants. All of them received
the same three successive classifier heads. Each head after
the first came from an exact robust-gradient step of size 0.1. The sampler estimates were
evaluated on this common path. This pilot measures gradient accuracy and distribution
fit on known observations. Held-out robust accuracy after independent training remains open.

## Data and target

The run used 24 short reviews from the Stanford IMDB labeled test split as pilot
observations, 12 per label. A seeded sample selected eligible reviews with 24–96 words.
We matched the reviews to the authors' development cache by whitespace-insensitive,
case-insensitive full text, then used the cached text and its word positions together.
Each of four sites had one or two alternatives. We intersected the authors' filtered
choices with a small lexical list and required at least one site with multiple
alternatives. We allowed at most two replacements and enforced the paper's 10% cap
rounded up. This deliberately selects editable, short reviews. Some approved alternatives
can change nuance, and label preservation of all combinations was not human-validated.
[Ivgi and Berant's code and published filters](https://github.com/Mivg/robust_transformers)

An IMDB-trained uncased BERT-base supplied pooled features. The original paper used cased
BERT. With dropout disabled, subtracting the negative-class logit from the positive-class
logit gives an equivalent 769-parameter logistic head including its intercept.
We checked the head against the original logits for **every variant**. For each review
we normalized $\exp((\text{cross-entropy}-\lambda\cdot\text{edits})/(\lambda\varepsilon))$ over its legal variants with
$\lambda=0.25$ and $\varepsilon=2$. The reference gradient is the probability-weighted mean of the
ordinary head gradients. [Checkpoint](https://huggingface.co/jongador/bert-imdb-512)

## Results

Median relative errors of the gradient averaged over reviews, across three sampler seeds on
one fixed review set. Every estimate used 128 draws per review. Stateful samplers retained
their chains or policy across heads ("reuse"). All methods are the shared categorical
samplers on a `CachedHeadProblem` (see [imdb_medium.md](imdb_medium.md#setup)).

| Method | Initial head | Second head | Third head | Cumulative head-loss queries | Policy TV, third head |
|---|---:|---:|---:|---:|---:|
| Uniform self-normalized importance sampling | 0.94% | 1.24% | 0.65% | 9,216 | |
| Persistent single-site Metropolis | 1.10% | 1.55% | 0.90% | 14,518 | |
| GFlowNet, one shared output block (first design) | 3.14% | 2.20% | 1.33% | 38,472 | 0.058 |
| GFlowNet, one output block per site | 0.75% | 1.15% | 0.67% | 38,472 | 0.033 |
| GFlowNet per site, reweighted by $R/P_\omega$ | 0.70% | 1.24% | 0.70% | 47,688 | 0.033 |

Section 6.1 showed that a single output shared by all construction steps makes the policy
infer its position from the pattern of undecided inputs. With one block of logits per site,
the policy's total-variation distance to the exact distribution at the third head is
almost half as large (0.033 against 0.058), at the same cost. The reweighted variant trains
the same policy and weights its draws by $R/P_\omega$, costing one extra head-loss query per
draw.

**This pilot cannot separate the methods.** Each review has only 15–33 legal variants, so
128 draws nearly enumerate the support. All methods except the shared-output GFlowNet sit
close to the same sampling-noise floor of about 1%. The empirical total variation of every
weighted sample is 0.15–0.18, except Metropolis at 0.25–0.27. An exact estimate costs only
509 head evaluations per head, less than any sampler here. The larger benchmark in
[imdb_medium.md](imdb_medium.md) addresses this.

**Fresh starts versus reuse.** Fresh starts rebuild the sampler at each head with the same
per-head budget. For the per-site GFlowNet, reuse cuts the policy's
total-variation distance at the third head about 2.7$\times$ (0.033 against 0.089). The gradient errors are
within sampling noise (0.67% reuse, 0.75% fresh).

Metropolis kept eight chains per review, starting at the clean review, with 16 transitions
at each head. Each GFlowNet used 200 trajectory-balance updates of 64 trajectories per head,
with one hidden layer of 64 units. It conditioned on the clean review's features and site
arities, and encoded prior categorical choices. Its masks enforced the allowed choices and
edit budget at each step.

The 509 variants took 11.1 seconds to encode once on CPU. Encoded features are cached
under `outputs/imdb-assets/feature-cache/`, keyed by the exact review selection and
checkpoint digests. Median cumulative times over three heads were 0.02–0.03 s for IS and
Metropolis and about 0.84 s for the GFlowNets. Reference evaluation, diagnostics and
output writing were outside those timers. The loss queries are cheap head evaluations. This
is a validation workload and gives no timing estimate for sampling with uncached BERT or for
full-network training.

The first two pilot runs used IMDB-specific sampler code (`outputs/imdb-restricted/study`
and `study-v2`). Their conclusions agree with this run within sampling noise.

## Reproduce

From the repository root, download the public inputs once into the ignored asset directory.

```sh
mkdir -p outputs/imdb-assets/bert
curl -fL --retry 2 https://s3.amazonaws.com/fast-ai-nlp/imdb.tgz -o outputs/imdb-assets/imdb.tgz
curl -fL --retry 2 'https://drive.usercontent.google.com/download?id=1Bp0xGybTLI24JDn4y3I7g6JGSAc7hZP6&export=download&confirm=t' -o outputs/imdb-assets/filtered.zip
curl -fL --retry 2 'https://huggingface.co/jongador/bert-imdb-512/resolve/a649e72096531e5a5919acb652e1881fda30c160/{model.safetensors,config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json,vocab.txt}' -o 'outputs/imdb-assets/bert/#1'
uv sync --locked --group imdb
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --group imdb gflownet-robustml +experiment=imdb_restricted \
  hydra.run.dir=outputs/imdb-restricted/study-v3
```

The review archive SHA-256 for this run was
`d501018afa17aee9fa1ebe8ac29859a5609980e13dc6e611aa21567cc357351f`.
The loader checks the published synonym archive digest and restricts the cache reader to
its known data types. The run directory contains the selected reviews and exact options,
checkpoint file hashes, features and head parameters, exact probabilities and gradients,
and all 81 sets of draws, weights, estimates and metrics. Raw artifacts for the reported
run are in `outputs/imdb-restricted/study-v3/`.
