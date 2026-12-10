# tsEVA Reference Pack — Routing & Authority (for assistants / Copilot)

This folder contains the tsEVA reference documents used to guide analysis and code-writing.

## Authority rules (non-negotiable)
- **0_README.md is the routing authority.** tsEva-py is the actively developed implementation. Verify current behavior in the local Python source and examples when these notes disagree.
- **Only use tsEVA functions/workflows that are explicitly documented** in the reference files listed here.
- If a capability is mentioned conceptually but not demonstrated in the examples/guidelines, **do not invent function names**. You may provide "speculative notes" separately and clearly labeled.
- **Protected reference modules:** `tsEva.py` and `tsEvaMultivariate.py` must NOT be modified. They are reference modules that should change as little as possible. Any adaptation, extension, or fix must be implemented in the calling scripts (e.g., under `test_monovariate/`, `test_multivariate/`, `course_coastalrisk_wakoma/`), not in the core modules.

## Framework overview (brief)
tsEVA implements the **Transformed-Stationary (TS)** methodology for **non-stationary EVA**:
transform → stationary EVA / dependence modeling → inverse transform → time-varying extremes.
Univariate workflows correspond to tsEVA 1.0; multivariate workflows correspond to tsEVA 2.0, which treats the marginal distributions with the monovariate tsEVA, and introduces time-varying copulas to treat the dependencies.
You don't need to pre-sample extremes outside tsEVA (e.g., manual POT/BM preprocessing). In the documented workflows, extreme sampling/declustering (and in multivariate, event pairing) is performed internally by tsEVA functions and controlled via their parameters.

## What to open when

### Primary "API truth" (open first when coding)
1) `1_tsEVA_Monovariate_Examples_Reference.md`
- Canonical univariate examples + function call patterns (what exists, how to call it).
- The **Quick Function Index** lists the monovariate functions covered by this documentation pack.

2) `2_tsEVA_Copula_Examples_Reference.md`
- Canonical copula / multivariate examples + function call patterns.
- The **Quick Function Index** lists the copula/multivariate functions covered by this documentation pack.

### Method guidance (open when choosing parameters / interpreting)
3) `3_tsEva_MonovariateAndMarginalAnalysis_Guidelines.md`
- Guidelines for monovariate analysis. Threshold/POT logic, `potPercentiles`, `ciPercentile`, transformation choices, interpreting outputs.

4) `4_tsEva_MultivariateAnalysis_Guidelines.md`
- Guidelines for multivariate analysis. Event pairing/declustering logic, copula family choice, compound-event interpretation.

5) `5_other_recommendations.txt`
- Operational checklist (NetCDF/time axis/calendar sanity checks, practical do/don't).

### Situational
6) `6_tsEVA_Monovariate_LargescaleAnalysis_gudelines.md`
- Large-scale/gridded workflows, memory/performance, tensor layout, loop patterns.

7) `7_references.md` (optional)
- Publications and applications employing tsEVA (only needed if asked about bibliography).

### Code assets
Main repository: https://github.com/menta78/tsEva-py.
Open only for implementation alignment/debugging.

## Quick routing map (triggers → doc)
- "Is function X available?" → `1_` (univariate) or `2_` (copula) first
- "How do I choose POT threshold / potPercentiles?" → `3_`
- "Which copula family should I use?" → `4_`
- "NetCDF time axis looks wrong" → `5_`
- "Large-scale gridded run, memory issues" → `6_`

## Timestamps
MATLAB datenum format: ordinal day + fractional day + 366 offset. Conversion functions available: `datetime_to_datenum(dt)` for single datetime, `tsEvaPandasDate2DateNum(dates)` for pandas Series/Index.
