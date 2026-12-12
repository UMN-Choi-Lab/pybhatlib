# Changelog

All notable changes to pybhatlib are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`correst` for mixed MNL, MDCEV and MNP** (`MNLMixedControl`,
  `MDCEVMixedControl`, `MNPMixedControl`). It restricts correlations to exactly
  zero through the GAUSS restricted Cholesky, as in mixed MORP:
  - MNL and MDCEV: the random-coefficient correlation matrix (`k x k`, with
    coefficients in `normvar`, `logvar`, `yjvar` order).
  - MNP: the joint random-coefficient + differenced-kernel matrix
    (`k + nc - 1`), or its kernel block (`nc - 1`) as a shorthand.
  - Mixed MORP also accepts the joint random-coefficient + ordinal matrix, in
    addition to the ordinal block.

  Restricted pairs carry no parameter. They combine with the pairs that
  `randdiag`, `iid` or `copula=False` hold fixed. The analytic gradients match
  finite differences in every combination tested. Results report a restricted
  pair at 0 with SE 0: MNL, MDCEV and MNP list every pair, while MORP omits it.
  `*_ate_from_params` accepts those reported vectors and rejects a nonzero
  value at a restricted pair.

### Changed
- **Mixed MDCEV estimates in log space by default** (`gauss_zero_floor=False`).
  Even when a density would round to zero on the ordinary scale, its log
  density and score still contribute to the simulated likelihood and gradient.
  Use `gauss_zero_floor=True` only for comparisons with the legacy GAUSS
  likelihood. It replaces each underflowed density with `1e-4` and assigns that
  term a zero score. The replacement can outweigh valid draws, flatten the
  gradient, and make the optimizer report convergence prematurely.
- The preferred mixed-model module names are now `mnl_mixed`, `mnp_mixed`, and
  `morp_mixed`. The original module paths, classes, and post-estimation functions
  remain available as aliases. See the
  [mixed-model migration guide](README.md#mixed-model-import-migration) for the
  current names.

### Fixed
- **`correst` was ignored by MORP and MNP and only half-applied by mixed MORP.**
  `MORPModel` and `MNPModel` estimated every correlation whatever `correst`
  said (MNP, TRAVELMODE, `correst=np.eye(2)`: 5 parameters and the same LL as
  without it). `MORPMixedModel` zeroed the masked correlations inside the kernel
  but kept them as free parameters, with a zero score, a meaningless SE and an
  inflated parameter count. All three now follow GAUSS `restcholconst`: a
  restricted correlation is exactly zero through the restricted Cholesky and has
  no parameter, the other correlations keep their parameterization, and the
  analytic gradients chain through the restriction (GAUSS
  `grestcholunconstcorscaled`). As in GAUSS, a restriction that cannot hold at
  the estimate is released (clipped at `|z| = 0.98`), and a `RuntimeWarning`
  names the pairs. `correst` is validated the same way everywhere. It must be
  square with 0/1 entries and a diagonal of ones, and either upper-triangular
  (GAUSS) or symmetric. Combining it with `iid=True` or `heteronly=True` is an
  error in MORP and MNP; in the mixed models only kernel or ordinal pairs
  cannot be restricted under `iid=True`. New helpers in `pybhatlib.matgradient`: `CorrRestriction`,
  `validate_correst`, `restcorindx`, `restcholunconstscaled`,
  `grestcholunconstscaled` and `grestcholunconstcorscaled`.
- **Mixed MORP with `copula=True, iid=True` had wrong correlation gradients.**
  The kernel overwrote the ordinal block of the joint correlation with the
  identity. The analytic correlation gradient then disagreed with finite
  differences (5.670443 vs 4.957564 on the review repro), and the overwritten
  matrix could fail to be positive definite. `iid` now holds the ordinal
  correlation parameters at zero through `MixingSpec.active_corr_pairs` (GAUSS
  `_max_active`). The ordinal errors are independent given the random
  coefficients, and the gradient matches finite differences.
- **`MNPModel.predict()` / `mnp_predict` ignored mixture segments (`nseg > 1`).**
  Predictions used segment 1's coefficients and covariance only, so they did not
  match the fitted likelihood (Table 1 model (d): Σ log P(chosen) was -974.6 vs
  LL -634.9). Mixture models now use the segment-weighted probability, the same
  one `mnp_ate` and the likelihood already use. (#61)
- **Mixed MORP (`MORPMixedModel`) with `copula=False` could not estimate its
  correlation parameters.** The rectangle-MVNCD kernel emitted no
  joint-correlation gradient without the copula, and the shared MSL engine then
  dropped the entire `rcor` block from the analytic score, so the
  random-coefficient correlation and the ordinal-error correlation stayed at
  their starting values (reported as `0.0` with `SE = 0.0`) while the fit still
  reported convergence. The kernel now emits the unconditional ordinal-block
  gradient (honouring `iid` / `correst`), the engine holds the rc<->kernel slots
  at zero when the copula is off (GAUSS `_max_active`) instead of silently
  zeroing everything, and a joint layout without a kernel omega-gradient now
  raises instead of losing the block. Verified value-for-value against a live
  GAUSS `MORP` run (score and reporting-space SEs). New copula-off FD gates and
  a fit-level regression test cover the path.

### Changed
- **MNP random-coefficient and mixture coordinates/reporting change together
  with scaling in #71.**
  - Full random-coefficient covariance optimizer blocks now contain radial
    correlation coordinates followed by log standard deviations, replacing
    raw lower-triangular Cholesky entries. With `randdiag=True`, the block
    remains log SDs and omits correlations. Old full-covariance `startb`
    vectors require conversion even when their length is unchanged.
  - Reporting replaces `CovCOv*` covariance/variance entries with `corr[...]`
    correlations and `scal[...]` SDs. `omega_hat` (and `segment_covs` for
    mixtures) remains a covariance matrix; `results.params` remains the
    optimizer vector, while `b_original` is the reporting vector. Existing
    SEs/covariances must also be transformed, not merely relabeled.
  - `segunpar` now reports segment 2's probability for two segments;
    `segunpar_sN` reports probabilities for segments 2..N in larger mixtures.
    Optimizer segment coordinates remain logits relative to segment 1,
    labeled `segment_logit[sN]`; `segment_probs` includes every probability.
  - Automatic random-coefficient starts use SD `0.1` (log SD `log(0.1)`)
    and zero correlations in every segment. In particular, the previous
    diagonal start of log SD `0` (SD `1`) is now `log(0.1)`. Explicit starts
    are not automatically migrated. These starts can change optimizer paths
    and the selected local optimum. See the README migration guidance.
- **MNP defaults to `scaling="sumsq"`.** The squared differenced kernel-error
  scales sum to one, replacing the earlier implicit first-scale-equals-one
  normalization. `MNPMixedControl` retains its existing `sumsq` default.
  Use `MNPControl(scaling="first")` for direct comparisons with GAUSS BHATLIB
  coefficients and standard errors. The two identifications represent the
  same probabilities after consistent parameter conversion; reported values
  and optimizer starting coordinates are not interchangeable across them.
  Externally supplied IID GAUSS coefficients require `scaling="first"`, or
  division by `sqrt(J - 1)` for the default `sumsq` convention (`J` alternatives).
  Non-IID external beta/covariance pairs are normalized together. (#71)
- **Mixed models (MNLMixed, MNPMixed, MORPMixed, MDCEVMixed) stop on GAUSS's
  relative-gradient rule.** `control.tol` is now MaxLik's `gradtol`
  (default `1e-5`, was a scipy `gtol` of `1e-8` on the summed -LL): the fit
  stops once `max|g|·max(|x|,1)/max(|f|,1)` of the per-individual mean -LL
  falls below it. The BFGS path is unchanged; only the stop moves. Before,
  the absolute gtol sat below the simulation noise floor, so most fits ended in
  a line-search "precision loss" failure. Now they stop cleanly, in about half
  the evaluations, at the same optimum. A line-search stop is
  reported as converged only within 10× of `tol` (was a 0.1 guard), and
  L-BFGS-B no longer receives `ftol=tol`, which ended fits early. Requires
  `scipy>=1.11`.
- **Mixed models refit when a random-coefficient SD collapses.** SDs are
  estimated as `exp(theta)`, so as one collapses toward 0 its gradient
  vanishes and the fit can stop short. When the fit ends with
  `log SD < -5`, that SD is reset to its start value and the model is refit,
  keeping the better optimum (`control.reset_collapsed_sd`, default on). An SD
  that is still collapsed raises a `RuntimeWarning`: the coefficient is
  effectively fixed and its correlations are not identified.
- **MDCEV `gamma_spec` no longer includes the outside good.** Satiation specs
  list the inside goods only; the outside good's gamma is pinned to
  `MDCEVControl.outside_good_gamma` (GAUSS `u[.,1] = -1000`) and is no longer a
  fixed entry of `params` / `b_reported` / `param_names`. Old-style dicts with an
  outside-good row and column still parse (the column is dropped). A GAUSS
  `bmdcev` vector must have its `-1000` placeholder removed before it is passed
  to `MDCEVResults.from_estimates` / `mdcev_forecast`. (#58)
- `mdcev_ate` reports participation rates (share of simulated allocations with
  positive consumption, from `mdcev_forecast`) instead of the row-normalised
  participation returned by `mdcev_predict`. (#58)
- `mdcev_mixed_ate` / `MDCEVMixedModel.ate()` follow the same participation-rate
  definition (new `make_mdcev_mixed_participation_predict` hook over
  `mdcev_forecast`; `budget_col` accepted), so an `nrndcoef == 0` mixed model
  still collapses onto `mdcev_ate` value-for-value. The mixed prediction /
  forecast hooks now forward the model's `control.utility`, so a linear mixed
  MDCEV forecasts with the linear allocation. (#58 harmonization)

### Added
- Linear (Bhat 2018) outside-good forecasting: `mdcev_forecast` /
  `mdcev_predict` honour `utility="linear"` (from the results' control or the
  new `utility=` argument) with the allocation recursion of the GAUSS
  `Forecasting_LinMDCEV.gss` driver; validated against its `fout1.xlsx`
  reference (`tests/test_models/test_mdcev_gauss_forecast_parity.py`). (#58)
- `prepare_mdcev_forecast_data` / `mdcev_ate(scenarios=...)` accept string
  overrides that copy another column, as the MNP and MORP scenario APIs do. (#58)

### Fixed
- MNP sandwich and Hessian SEs now invert the observed Hessian only over
  active optimizer coordinates before projecting to natural/reporting
  parameters. This excludes uncertainty from frozen coordinates, including
  coupled `sumsq` scales and random-coefficient covariances. The sandwich's
  BHHH fallback uses the same active-coordinate projection as BHHH. (#71)
- `simmdcev` / `simtradmdcev` clip uniform draws away from 0 and 1 so the
  double-log Gumbel transform stays finite. (#58)
- The MDCEV satiation and gradient helpers accept both gamma index layouts --
  inside-goods-only (fixed-coefficient model) and the full GAUSS layout kept by
  the mixed MDCEV kernel -- and raise on any other length instead of silently
  reading the wrong columns. (#58 harmonization)

## [0.4.0] - 2026-09-16

### Added
- **Linear regression (LR)** — `LRModel` / `LRControl` / `LRResults`: one
  continuous outcome solved in closed form (SVD least squares) with classical,
  White-robust, and BHHH standard errors; the residual standard deviation
  `sigma` is reported as the trailing parameter (MDCEV convention);
  `lr_predict`, `lr_ate` / `lr_ate_from_params` on the shared `scenarios=`
  API; tutorial `t09a_lr`.
- **Mixed (simulation-based) model family** — a shared maximum-simulated-
  likelihood engine (Halton draws, panel broadcast, normal / log-normal /
  Yeo-Johnson coefficient transforms, analytic scores through the
  reparameterisation Jacobians), plus four models built on it:
  `MixMNLModel` (mixed multinomial logit), `MNPKerCPModel` (mixed MNP
  coupling random coefficients to the kernel error through a copula),
  `MORPFlexModel` (mixed MORP with a flexible Yeo-Johnson
  kernel and rectangle MVNCD), and `MDCEVMixedModel` (mixed MDCEV with a
  vectorized per-draw kernel). These are new and still under active
  refinement; the closed-form models above are the stable API.

### Fixed
- **MNP mixture-of-normals** — coefficients that are not random now stay shared
  across segments instead of being re-estimated per segment.

## [0.3.2] - 2026-07-22

First version available on PyPI. Identical in code to 0.3.1; released under a new
patch number only because 0.3.1's filenames had already been reserved on PyPI (an
earlier 0.3.1 upload was deleted, and PyPI never permits reusing a deleted
filename). See the 0.3.1 entry below for the full feature list.

## [0.3.1] - 2026-07-22

Prepared as the first PyPI release but withdrawn before general availability; never
installable from PyPI. Superseded by 0.3.2 (same code). Contents:

### Models
- **Multinomial Probit (MNP)** — IID, flexible covariance, heteroscedastic-only,
  random coefficients, and mixture-of-normals specifications.
- **Multivariate Ordered Response Probit (MORP)** — multiple ordinal outcomes
  with shared covariance and per-outcome `spec` mapping.
- **Multiple Discrete-Continuous Extreme Value (MDCEV)** — traditional
  (Bhat 2008) and linear (Bhat 2018) outside-good utility specifications.
- **Multinomial Logit (MNL)**.

### Numerical core
- `vecup` — vecdup, matdupfull, LDLT decomposition, truncated MVN moments.
- `matgradient` — gradcovcor, gomegxomegax, spherical / Cholesky parameterizations.
- `gradmvn` — Bhat (2018) MVNCD analytic approximation with analytic gradients.

### Estimation & post-estimation
- BHHH / Hessian / sandwich standard-error estimators, computed at fit time.
- Average Treatment Effects (ATE) with scenario-matrix support, forecasting,
  per-category MORP probability prediction, and ATEs computed directly from
  supplied coefficients without re-fitting.
- Optional PyTorch backend (`pip install pybhatlib[torch]`) with GPU support;
  all numerical functions accept an optional `xp` backend kwarg.

### Verification
- Reproduces Table 1 of Bhat (2018) on the TRAVELMODE dataset: models (a)-(c)
  match published log-likelihoods and BHHH standard errors to =0.001; model (d)
  is documented as multi-modal.

[0.3.2]: https://github.com/UMN-Choi-Lab/pybhatlib/releases/tag/v0.3.2
[0.3.1]: https://github.com/UMN-Choi-Lab/pybhatlib/releases/tag/v0.3.1
