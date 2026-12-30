# Changelog

Evidence: **implemented**. Lists features. The linked pages give the level of their results.

## 0.1.0-DEV, first public version

Names and defaults can still change. Pin a commit if you need the same behaviour later.

- **Records.** `Experiment`, `from_table`, `split_gaps` and `align_input` read runs with gaps, late packets, several clocks and several machines, and say what they
  left out. See [Import experiments](docs/src/records.md).
- **Equations.** `NARX` builds a library of lags, products, powers and functions of your own. `fit` estimates the coefficients, `FROLS` selects terms, and
  `design_report` tells whether the data can separate them. See [Equations and term selection](docs/src/equations.md).
- **Predictions.** `predict`, `forecast`, `simulate` and `scorecard` test one model one sample ahead, several steps ahead and alone, and record which inputs each
  score needed. `fitdirect` fits a forecast that needs no future input. See [Prediction and simulation](docs/src/prediction.md).
- **Noise and feedback.** `ELS` models correlated and sensor noise and gives standard errors, `fitiv` uses instruments for recordings made under a controller. See
  [Innovations](docs/src/innovations.md) and [Estimation under feedback](docs/src/feedback.md).
- **Physical laws.** `ParametricMap`, `fitmap` and `refine` estimate parameters inside a function that you write. See [Physical equations](docs/src/optimization.md).
- **Validation.** `tune`, `compare_direct`, `paired_bootstrap`, `diagnostics` and `selection_stability` compare models on whole runs, days or machines that were held
  back. `calibrate_runs` puts a band around a forecast. See [Validation](docs/src/validation.md) and [Independent units](docs/src/grouped.md).
- **Use.** `OnlineQR` follows a running process, `save_model` and `load_model` store an equation as text. See [Streaming](docs/src/streaming.md) and
  [Model files](docs/src/persistence.md).
- **Tests on real and simulated systems,** successful or not, are on [a page of their own](docs/RESULTS.md).

Short hashes in the pages, such as `269c419`, name versions from before this repository began. They cannot be looked up here.
