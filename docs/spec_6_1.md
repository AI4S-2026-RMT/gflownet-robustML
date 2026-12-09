# Specification: experiment 6.1 (controlled classification with binary measurements)

Distilled from [docs/overleaf/neurips_2026.tex](overleaf/neurips_2026.tex) (Sections 2, 4, 5 and
6.1). The paper is the source of truth; this page restates what the code must implement, with the
derived formulas written in the form the code uses. Equation numbers are not used because the
tex labels are symbolic. Section 7 lists what the paper leaves open and how we resolve it.

## 1. The problem being solved

Robust training minimizes the entropy-regularized Wasserstein DRO objective

$$F_\varepsilon(\theta)=\max_{\mathbb P}\ \mathbb E_{Z\sim\mathbb P}[f(\theta,Z)]-\lambda\,S_\varepsilon(\mathbb P,\hat{\mathbb P}),$$

where $\hat{\mathbb P}$ is the empirical distribution of $N$ observations $\hat z_i$, $f$ is the
loss, and $S_\varepsilon$ is the fixed-reference entropy-regularized transport cost.

For each observation the maximizing conditional distribution over allowed perturbations
$\Xi(\hat z)$ is a Gibbs distribution:

$$R_\theta(z\mid\hat z)=\nu(z)\exp\!\Big(\tfrac{f(\theta,z)-\lambda\|\hat z-z\|_2^2}{\lambda\varepsilon}\Big),\quad
\mathcal Z_\theta(\hat z)=\sum_{z\in\Xi(\hat z)}R_\theta(z\mid\hat z),\quad
\mathbb P^\star(z\mid\hat z,\theta)=\frac{R_\theta(z\mid\hat z)}{\mathcal Z_\theta(\hat z)}.$$

The quantities the experiment estimates:

$$F_\varepsilon(\theta)=\frac{\lambda\varepsilon}{N}\sum_i\log\mathcal Z_\theta(\hat z_i),\qquad
\nabla_\theta F_\varepsilon(\theta)=\frac1N\sum_i\ \mathbb E_{z\sim\mathbb P^\star(\cdot\mid\hat z_i,\theta)}\big[\nabla_\theta f(\theta,z)\big].$$

**The core task is therefore: draw samples (or compute weights) from $\mathbb P^\star$ for many
observations and many $\theta$, and estimate the gradient average.** $\mathcal Z$ is exactly
computable here only because $|\Xi(\hat z)|=2^d$ is small; the samplers must never use it.

## 2. Setting of experiment 6.1

- Inputs $x\in\{-1,1\}^d$, labels $y\in\{-1,1\}^d$, example vector $z=(x,y)/(2\sqrt d)$.
  $\Xi$ has $4^d$ elements.
- Only the measurements are perturbable: $\Xi(\hat z)=\{(x,\hat y)/(2\sqrt d): x\in\{-1,1\}^d\}$,
  of size $2^d$. Labels stay fixed.
- Change cost: $\|\hat z-z\|_2^2=\#\{j: x_j\ne\hat x_j\}/d$, the fraction of flipped measurements.
- Reference $\nu$: uniform on $\Xi$.
- Interaction matrix $A\in\{-1,0,1\}^{d\times d}$: symmetric, zero diagonal, exactly four nonzero
  entries per row. Interaction strength $\gamma\ge 0$.
- Predictor $\theta\in[-2,2]^d$.

$$u_j(x)=x_j+\frac{\gamma}{2}\sum_k A_{jk}x_k,\qquad
f\big(\theta,(x,y)/(2\sqrt d)\big)=\frac1d\sum_{j=1}^d\log\!\big(1+e^{-y_j\theta_j u_j(x)}\big).$$

This is the mean binary logistic loss for $P_\theta(y_j=1\mid x)=\sigma(\theta_j u_j(x))$.

**Data.** $N=64$ clean inputs $\hat x_i$ uniform on $\{-1,1\}^d$; each label has
$y_j=1$ with probability $\sigma(u_j(\hat x_i))$. An independent test set of the same kind is
generated the same way.

## 3. Quantities in the form the code uses

Write $\tau=d\lambda\varepsilon$ (the paper's third grid parameter). Because
$f=\frac1d\sum_j\ell_j$ with $\ell_j=\log(1+e^{-y_j\theta_ju_j(x)})$ and the change cost equals
$\text{flips}/d$, the unnormalized log-weight of a perturbation $x$ of $\hat x$ is

$$\log R_\theta(x\mid\hat x)=\log\nu+\frac{\sum_j\ell_j(x)-\lambda\cdot\text{flips}(x,\hat x)}{\tau}.$$

- $\log\nu=-d\log 4$ is the same for every perturbation of a given $\hat x$ and cancels in
  $\mathbb P^\star$ and in all sampling. It only matters when reporting $F_\varepsilon$ itself.
- Gradient of the loss: $\partial f/\partial\theta_j=-\frac1d\,y_ju_j(x)\,\sigma(-y_j\theta_ju_j(x))$.
- Per-observation expected gradient $G_i=\mathbb E_{\mathbb P^\star(\cdot\mid\hat z_i)}[\nabla_\theta f]\in\mathbb R^d$;
  stacked $G\in\mathbb R^{N\times d}$; averaged gradient $\bar G=\frac1N\sum_iG_i$.

**$\gamma=0$ special case.** Then $u_j(x)=x_j$, both the loss term $\ell_j$ and the flip count
separate across coordinates, so $\mathbb P^\star$ is a product of independent bits:
$P(x_j)\propto\exp\big((\ell_j(x_j)-\lambda\,\mathbb 1[x_j\ne\hat x_j])/\tau\big)$. This gives the exact
coordinatewise sampler. For $\gamma>0$ the bits interact through $A$ and no factorization exists.

## 4. Methods to compare

All methods target the same $\mathbb P^\star$ and receive the same clean data, labels, graph and
predictor.

1. **Exact coordinatewise sampling** ($\gamma=0$ only): sample each bit from its exact marginal.
2. **Importance sampling**: draw from an easy proposal $q_0(x\mid\hat x)$, weight by
   $R_\theta/q_0$, self-normalize.
3. **Discrete MCMC** (Metropolis): two move types, *individual* (single-bit flips) and *joint*
   (several measurements at once). The normalizing constant cancels in the acceptance ratio.
4. **Conditional GFlowNet**: fixed bit order, so every completed input has exactly one construction
   path and the backward probability is 1. One network, shared across observations, conditioned
   on $\hat x$ (and labels). Policy $p_{\omega,j}(a_j\mid\hat x,a_{<j})$ over the next bit, and a
   second output $b_\omega(\hat x)\approx\log\mathcal Z_\theta(\hat x)$. Trained by minimizing the
   squared trajectory-balance residual on generated examples:

   $$\big[b_\omega(\hat x)+\log\mathbb P_\omega(x\mid\hat x)-\log R_\theta(x\mid\hat x)\big]^2.$$

   If the residual is zero for all $x$, then $\mathbb P_\omega=\mathbb P^\star$. Its samples then
   estimate the gradient like any other sampler.

   *Extension (not in the paper):* because $\mathbb P_\omega(x\mid\hat x)$ is exact for every
   draw, the policy can also serve as an importance-sampling proposal, with self-normalized
   weights $R_\theta/\mathbb P_\omega$. This removes the bias of an imperfect policy at the cost
   of one loss evaluation per draw. It is reported as a separate method, `gflownet_reweighted`.
5. **Exact enumeration** is the ground truth (all $2^d$ inputs), used only for evaluation and never
   available to a sampler's training or sampling code.

## 5. Experimental protocol

**Grid (initial).** $d\in\{8,12,16\}$, $\gamma\in\{0,0.5,1,2\}$, $\lambda=1$,
$\tau=d\lambda\varepsilon\in\{0.1,0.5,1\}$, i.e. 36 settings, each with several seeds. Selected
comparisons are later extended to larger $d$ (no exact reference there, so errors would be measured
against a high-accuracy proxy or differences between methods; decided when we get there).

**Parts of the experiment**

| Part | What is done |
| --- | --- |
| A. Fixed-predictor accuracy | For one predictor, estimate the gradient with each method; report gradient error vs. total wall-clock time and vs. number of loss evaluations, **including sampler training**. |
| B. Predictor sequence | Give every method the same sequence of predictors $\theta_0,\theta_1,\dots$. Compare **fresh start** (resample or retrain from scratch at each $\theta_t$) with **reuse** (keep chain state / sampler parameters and update them). |
| C. Robust training | Run robust training on the small instances with each sampler providing the gradient; compare the resulting predictors. |
| D. Scaling | Vary $d$, $\gamma$ and the size of the predictor updates to find where each method is useful. |

**Measurements**

- Gradient error against the exact reference (per-observation $G$ and the averaged $\bar G$,
  since errors on individual observations can cancel in the average).
- Cost: wall-clock time and number of loss evaluations, counting everything the method needs
  (training, burn-in, rejected proposals, setup).
- Diagnostics where available (e.g. effective sample size for importance sampling, acceptance rate
  for MCMC, trajectory-balance loss for the GFlowNet).

## 6. Research questions this experiment addresses

1. When does a GFlowNet estimate the robust gradient more accurately per unit of total computation
   than importance sampling or discrete MCMC?
2. How much computation is saved by sharing one sampler across observations and updating it as the
   predictor changes?
3. Does more accurate sampling improve robust prediction on the chosen application? (Part C here;
   the IMDB word-substitution experiments of Section 6.2 have their own pages, starting with
   [the pilot](imdb_restricted.md).)

## 7. Choices the paper leaves open (our resolution, change if you disagree)

| Open point | Resolution |
| --- | --- |
| Graph family for $A$ | Support: a **uniformly random simple 4-regular graph** on $d$ labeled vertices (pairing model with rejection, exactly uniform), plus an independent uniform $\pm1$ sign per edge. |
| What "joint" MCMC updates are | Mixture of single-bit and multi-bit flips with a symmetric proposal; the multi-bit size and mixing weight are config values. |
| Predictor sequence for part B | Projected exact-gradient steps on $F_\varepsilon$, generated once for every method. Step size is a config knob; actual displacements are logged. |
| Metric to compare trained predictors (part C) | Clean test loss, exact entropy-regularized train/test $F_\varepsilon$, adversarial expected test loss, and projected-gradient norm. These are not hard worst-case certificates. |
| Budget definition for equal-cost comparison | One loss evaluation = one evaluation of $f$ on one full input. A single shared counter charges every method. |
| GFlowNet policy network | One MLP shared by all steps and observations, input = observation features and previous decisions in $\{+1,-1,0\}$; it has $d$ outputs and step $j$ reads output $j$. A single shared output (the first implementation) learned the policy far less accurately per update and remains available as `per_step_logits=false`. |
| Larger $d$ reference | Exact coordinatewise two-point sums for the $\gamma=0$ scaling control. A validated reference for larger interacting problems remains open. |

## 8. Where this is implemented

The modules (package `gflownet_robustml`) are: `problems/` (sections 2, 3), `reference/` (exact
enumeration and the separable reference), `metrics/` (errors and cost), `samplers/` (section 4),
and `experiments/` (fixed-predictor, sequence, robust-training and analysis runners), configured
by the hydra groups in `configs/`. The IMDB experiments live in `imdb/` and reuse the same
interfaces through categorical problems and samplers. See
[the experimental protocol](experiments_6_1.md) for concrete budgets, commands and limitations.
