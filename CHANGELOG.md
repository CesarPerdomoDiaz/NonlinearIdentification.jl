# Changelog

Until version 1.0, names and defaults can change with the second number of the version.

## Unreleased

- **Block models:** `fit(Blocks(ulags=1:100, curve=:before), runs)` finds the shape of a curve, such as a saturation or a dead zone, and the linear memory behind it, or in front of it with `curve=:after`. `curve` returns the curve with its
  likely error, `kernel` the memory. The books call them Hammerstein and Wiener models.
- **Volterra series:** `fit(Volterra(ulags=1:200, degree=2), runs)` describes a system by its response instead of an equation. `kernel` returns the kernels as arrays, `plot(model)` draws them, and the fit finds from the data how fast
  they die out, how much is noise and how far the kernels may be off.
- With both, `predict`, `simulate`, `forecast`, `tune`, `scorecard`, `save_model` and `load_model` work as with an equation, and `plot(model)` draws them.

## 0.1.0

First version.

- **Recordings:** `Experiment`, `from_table`, `split_gaps`, `align_input` and `downsample` read runs with gaps, late packets and several machines.
- **Equations:** `NARX` writes a library of lags, products, powers and functions of your own. `fit` estimates the coefficients, `FROLS` selects terms, and
  `design_report` tells whether the data can separate them.
- **Predictions:** `predict`, `simulate`, `forecast` and `scorecard` test a model one step ahead, several steps ahead and alone, and record which later inputs a score needed.
  `fitdirect` fits a forecast that needs none.
- **Noise and feedback:** `ELS` corrects for a noisy sensor and gives standard errors, also while `FROLS` selects the other terms, `fitiv` uses a set point as instrument.
- **Your own laws:** `ParametricMap`, `fitmap` and `refine` estimate parameters inside a function.
- **Comparisons:** `tune`, `compare_direct`, `assess_direct`, `paired_interval`, `diagnostics` and `selection_stability` work on whole runs that were held back.
  `calibrate_runs` puts a band around forecasts.
- **Live data and files:** `OnlineQR` follows a running process, `save_model` and `load_model` store an equation as text.

The studies behind this version are on the branch [`research`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/research).
