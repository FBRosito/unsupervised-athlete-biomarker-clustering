# Bayesian reanalysis — muscle and neuroendocrine biomarker panels

Code and result artefacts for the hierarchical Bayesian reanalysis of blood-biomarker
variance partitions in two male football cohorts.

This supersedes the earlier unsupervised-clustering pipeline kept under the
`v1-original-submission` tag, which is retained for transparency and is **not**
recommended.

## What is here

| Path | Contents |
|---|---|
| `../stan/muscle_panel.stan` | Bivariate longitudinal Student-*t* model, athlete-specific intercepts, non-centred |
| `../stan/muscle_panel_iw.stan` | Same model with inverse-Wishart priors (sensitivity variant) |
| `../stan/apply_fixed_population.stan` | Applies a fitted population to a new cohort without re-estimating any population parameter |
| `../stan/crp_censored.stan` | Univariate CRP model with left-censoring at the assay quantification limit |
| `scripts/` | Analysis scripts, one per phase |
| `../results_reanalysis/*.json` | Result artefacts: posteriors, diagnostics, contrasts |
| `../results_reanalysis/*.npz` | Posterior draws (see *Data* below) |

## Model

For athlete *i* at window *t*, on the natural-log scale:

```
y_it ~ Student-t(nu, mu_t + u_i, Sigma_e)
u_i  ~ Normal_2(0, Sigma_u)
```

with `nu = 5` fixed, half-Normal(0, 0.5²) priors on marginal scales and LKJ(1) on
correlations. `Sigma_e` is a **scale** matrix, not a covariance: the implied residual
standard deviation is the scale × sqrt(nu/(nu−2)) = 1.291 at nu = 5.

The primary quantity is the between-athlete variance share

```
S = 100 * sigma_u^2 / (sigma_u^2 + (sigma_e * sqrt(nu/(nu-2)))^2)
```

evaluated **on every posterior draw**, never as a ratio of posterior means.
Comparisons between cohorts are posterior contrasts on paired draws, not interval
overlap.

## Scripts

Run from the repository root with the project virtual environment.

| Script | Produces |
|---|---|
| `fase04s_stan.py` | Stan port of the primary fit; agreement with the earlier hand-written sampler |
| `fase05_stan.py` | Four alternative specifications; rank stability; neuroendocrine panel |
| `fase05_loao.py` | Leave-one-athlete-out and athlete-level bootstrap |
| `fase06.py` | External evaluation: predictive transport, fixed-parameter scores, independent refit |
| `fase06b_neuro.py` | Neuroendocrine panel in both cohorts; T:C ratio |
| `fase06c_crp.py` | CRP with and without left-censoring |
| `fase08_corrigido.py` | Corrected uniform estimator, posterior contrasts, external data audit |
| `fase08b.py` | Corrected stability and individual scores, all from Stan |

`fase08_corrigido.py` and `fase08b.py` supersede earlier phases where they overlap.
Scripts from phases 1–3B, which verified the specification on synthetic data, were run
interactively and are not reproduced here; their result artefacts are included.

## Data

The primary cohort's individual measurements are sensitive health data under Brazilian
law (LGPD) and are **not** in this repository. No artefact here contains an individual
measurement, an individual score or any identifier. The scripts read the primary data
from a path outside the repository.

The external cohort is public: Du et al., *Metabolites* 2026;16(6):370, Table S1.

Posterior draw files:

- `fase04s_stan_population_draws.npz` — **population parameters only**, from the real
  cohort fit, included so that convergence diagnostics can be re-verified independently.
- `fase03b_*.npz` — draws from **synthetic** datasets generated with known parameters
  during specification verification. These contain simulated observations, not athlete data.

## Reproducing

Requires CmdStan 2.40.0 via `cmdstanpy`, plus `numpy`, `pandas`, `scipy` and `arviz`.
Compiled Stan executables are platform-specific and are not versioned; `cmdstanpy`
rebuilds them on first run.

Convergence criteria were fixed before fitting: rank-normalised split R-hat < 1.01 and
effective sample size > 400 for every population parameter and every individual
deviation score, with zero divergent transitions. The leave-one-athlete-out and
bootstrap refits use shorter chains and are reported for stability only; the bootstrap
produced 38 divergent transitions across 300 refits and no posterior quantity is taken
from it.
