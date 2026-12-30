# When the actuator saturates

**The saturation term improved free-run RMSE on 20 of 20 simulated devices.**
The structured prediction-error fit (PEM) did better on every one.
On the linear control the linear ARX won on every device. The result
supports checking the actuator law before adding complexity.

Evidence: **synthetic evidence**. 20 simulated devices, one registered panel, scored once.

We ran the [registered panel](registration.tsv) once on 20 December 2026.
The [protocol](PROTOCOL.md) specifies 20 simulated devices with hidden
actuator state and noisy position. Each pair shares device parameters,
commands and disturbances. Only the actuator law changes. After fitting
on 384 targets we changed all three command frequencies, reset the device
and scored 256 targets. The two arms share an experimental unit.

## Errors after the frequency change

Evidence: **synthetic evidence**. The same 20 simulated devices, 256 targets per record.

Entries are medians across devices in dimensionless output units. The
p95 column summarizes the within-device nearest-rank 95th percentile of
absolute error. Free simulation uses the known reset and planned command.
One-step prediction can also use preceding measurements.

| Actuator | Fit | Free RMSE | Free p95 | One-step RMSE | One-step p95 |
|---|---|---:|---:|---:|---:|
| Saturating | ARX | 0.08282 | 0.16433 | 0.06829 | 0.13620 |
| Saturating | NARX | 0.06276 | 0.12676 | 0.06346 | 0.12341 |
| Saturating | PEM | 0.05235 | 0.10276 | 0.05053 | 0.09996 |
| Linear | ARX | 0.06361 | 0.12559 | 0.06629 | 0.12945 |
| Linear | NARX | 0.10656 | 0.21045 | 0.07965 | 0.15829 |
| Linear | PEM | 0.11159 | 0.21420 | 0.09071 | 0.17376 |

Each cell below counts paired RMSE wins and losses for the first fit.
No ties, incomplete pairs, rejected fits or failed trajectories occurred.
The first numeric cell is the primary comparison. The protocol set no
superiority threshold.

| First vs second | Saturating free | Saturating one-step | Linear free | Linear one-step |
|---|---:|---:|---:|---:|
| NARX vs ARX | 20–0 | 20–0 | 0–20 | 0–20 |
| PEM vs ARX | 20–0 | 20–0 | 0–20 | 0–20 |
| PEM vs NARX | 20–0 | 20–0 | 9–11 | 2–18 |

The lag models regress on noisy past outputs. The two-state estimator
uses the correct noise covariances and propagates a filtered state.
Consequently the PEM advantage on saturation cannot be attributed to
optimization alone. Both nonlinear routes impose tanh even on the
linear control. The changed record also has new phases and disturbances.
The experiment cannot isolate the effect of frequency alone. This is a test of structural assumptions in a known
simulation. It gives no ranking for physical actuators.

## Fit cost and audit

Evidence: **implemented**. The times describe one fixed-order run on one computer. The independent replay checks arithmetic only.

| Fit | Maximum pole modulus | Median ms | Median allocated bytes |
|---|---:|---:|---:|
| ARX | 0.86814 | 0.0706 | 84,646 |
| NARX | 0.86968 | 0.1914 | 138,345 |
| PEM | 0.84071 | 9.14085 | 3,205,713 |

Each row covers 40 fits in fixed execution order. Timings include
preflight and may include compilation. PEM used at most 249,601 of
960,000 allowed callbacks per fit. See [fits](results/fits.tsv) for
coefficients, convergence and costs and [scores](results/scores.tsv)
for signed bias, complete horizons and errors. From the repository root
run `python -B experiments/latent/summarize.py` to verify both hashes
and reconstruct the tables using only the Python standard library.
Run `python -I -B -S experiments/latent/check_retained.py` for an independent
decimal audit. It confirmed all 24 error medians, all paired
counts and the maximum pole moduli from the saved coefficients.

The fit table encodes solver identity through the fixed method mapping
in [the source](latent.jl). The labels `linear`, `package` and `pem`
correspond to `least_squares`, `NI_LeastSquares` and `nonlinear_pem`.
The writer omitted the redundant solver column and kept only the aggregate
convergence flag. The component termination checks and training objective
were checked at run time. They cannot be rechecked from these two tables.

Source `007cab1` and registration `4a153ee` precede all device draws.
The fit digest was frozen before generating any changed-band observations.
Julia checked the training objective with a scalar Kalman filter.
The independent NumPy [verifier](verify.py) fit both lag regressions
again by SVD and evaluated PEM from the recorded state parameters.
It did not repeat the nonlinear optimization. All 61,440 forecast
slots agreed within 1.79 × 10⁻¹⁴ absolute error and all 12 sets of
device decisions matched. SHA-256 of the retained trajectory ledger
is `b99f7c26d0b92c37c4e19c978ce992280710c72707e20c821a3e9d8c8a5a69a6`.
The panel is spent. No fit or threshold was revised from these results.
