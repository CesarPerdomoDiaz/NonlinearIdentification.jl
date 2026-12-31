# Changelog

Until version 1.0, names and defaults can change with the second number of the version.

## 0.1.0

First version.

- **Recordings:** `Experiment`, `from_table`, `split_gaps` and `align_input` read runs with gaps, late packets and several machines.
- **Equations:** `NARX` writes a library of lags, products, powers and functions of your own. `fit` estimates the coefficients, `FROLS` selects terms, and
  `design_report` tells whether the data can separate them.
- **Predictions:** `predict`, `simulate`, `forecast` and `scorecard` test a model one step ahead, several steps ahead and alone, and record which later inputs a score needed.
  `fitdirect` fits a forecast that needs none.
- **Noise and feedback:** `ELS` corrects for a noisy sensor and gives standard errors, `fitiv` uses a set point as instrument.
- **Your own laws:** `ParametricMap`, `fitmap` and `refine` estimate parameters inside a function.
- **Comparisons:** `tune`, `compare_direct`, `assess_direct`, `paired_bootstrap`, `diagnostics` and `selection_stability` work on whole runs that were held back.
  `calibrate_runs` puts a band around forecasts.
- **Live data and files:** `OnlineQR` follows a running process, `save_model` and `load_model` store an equation as text.

The state before the cleanup of 31 December 2026, with every study, is on the branch
[`research`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/research). Since then `simulate(model, record)` takes a record, results print a summary and stand in for their
model, `fit` and `predict` are the functions of StatsAPI.jl, and a model with known coefficients is `Model(spec, record, coefficients)` instead of `fitted(...)`.
