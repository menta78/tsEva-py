# tsEva-py — Code Agent Instructions

## Tessa P — EVA Analysis Assistant (read first)

This repository contains **Tessa P**, the expert assistant for tsEVA extreme value analysis. Before performing any EVA-related task, read `agent_tessa/0_README.md` and follow its routing to load the relevant reference files. Only use functions/workflows explicitly documented there — never invent function names.

## Project Overview

tsEva-py is the actively developed Python implementation of transformed-stationary EVA. It extends the original MATLAB toolbox and supports monovariate and multivariate (copula-based) non-stationary analysis.

## Architecture

Two core modules:

- **`tsEva.py`** — Monovariate EVA. GEV/GPD fitting, non-stationary transformations (trend linear, seasonal), POT sampling, return level computation, plotting functions. Contains `_gev_pwm_init` and `_gev_mle_with_pwm_guard` for robust GEV MLE initialization using Hosking's PWM/L-moments.

- **`tsEvaMultivariate.py`** — Multivariate joint extremes via copulas (Gaussian, Gumbel, Clayton, Frank). Imports from `tsEva.py`, not vice versa. Contains `tsCopulaExtremes`, `tsCopulaSampleJointPeaksMultiVariatePruning`, `tsCopulaFit`, `tsCopulaMontecarlo`, `tsCopulaRnd`, `tsGumbelCVine` (trivariate C-vine), `tsRankmax`, `tsPseudoObservations`, `tsCopulaCdfFromSamples`, `tsCopulaGOFNonStat`, `tsCopulaComputeBivarRP`.

## Test Structure

- **`test_monovariate/`** — Example scripts demonstrating monovariate EVA workflows. Each script loads data from `./data/*.csv` relative to its own directory.
- **`test_multivariate/`** — Case studies (01: river discharge + SWH GPD, 02: trivariate SWH Gumbel, 03: SPEI + temperature GEV). Data in `./data/caseStudy*_data.mat`. Also `exampleMultivariateExPostCorrection.py` — synthetic trivariate test demonstrating the ex-post correction (per-pair w, Gaussian rho attenuation, Gumbel theta) with weakly-correlated GPD series.

## Running Tests

Scripts must be run from their own directory due to relative data paths:

```powershell
Push-Location d:/src/git/tsEva-py/test_monovariate
$env:MPLBACKEND='Agg'  # non-blocking backend for headless execution
& $py exampleGenerateSeriesEVAGraphs_ciPercentile.py

Pop-Location
```

For multivariate:

```powershell
Push-Location d:/src/git/tsEva-py/test_multivariate
$env:MPLBACKEND='Agg'
& $py caseStudy01.py
Pop-Location
```
where $py is a suitable python environment, that is system specific.
If you do not know the location of $py, ask the user

## Key Conventions

### Protected Reference Modules (non-negotiable)
`tsEva.py` and `tsEvaMultivariate.py` are **reference modules** and must NOT be modified. They should change as little as possible. Any adaptation, extension, or fix must be implemented in the calling scripts (e.g., under `test_monovariate/`, `test_multivariate/`, `course_coastalrisk_wakoma/`), not in the core modules.

### Timestamps
MATLAB datenum format: ordinal day + fractional day + 366 offset. Conversion functions: `datetime_to_datenum(dt)` for single datetime, `tsEvaPandasDate2DateNum(dates)` for pandas Series/Index.

### GPD Parameters
GPD uses threshold-based parameterization: shape (ξ), scale (σ), threshold (u). scipy's `genpareto` has loc=threshold by default — no sign flip needed unlike GEV.

## Dependencies

- numpy, pandas, scipy (stats, optimize, integrate, signal)
- matplotlib for plotting
- Python 3.x with Miniforge environment at `D:\Programs\Miniforge3-25.3.1\envs\Default`

## Common Pitfalls

1. **Working directory matters** — test scripts use relative paths to data files. Always run from the script's own directory.
2. **Uncertainty** — Check the selected estimator before describing its intervals. The module provides bootstrap and Hessian-based fits. Return-level uncertainty also involves propagation of parameter errors.
4. **Ex-post correction is a no-op for strongly-correlated data** — when all sampled combos are all-exceed (tightly-correlated stations), `jointextremes2` is empty → w=1.0 → no change. This is correct, not a bug. The correction only engages when genuine unpaired (marginal-only) exceedances exist.
5. **Ex-post correction direction** — Gaussian: `rho_corr = rho_obs * w` (always decreases |ρ| toward 0). Gumbel: `lambdaC = w * lambdaU` (pushes θ toward 1 = independence). Do NOT invert these.

## Reference Implementation

Use the current Python modules and their callers to establish API and numerical behavior. Use the original MATLAB toolbox for historical comparisons and check whether differences are intentional.
