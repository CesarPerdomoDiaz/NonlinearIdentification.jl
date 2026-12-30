# Independent whole-run calibration check

Prespecified before simulation on 15 December 2026. Run
`node examples/run_calibration_reference.js` with no dependencies.
Use 2,048 independent Monte Carlo panels from one xorshift32 stream
seeded 418121. No parameter tuning, optional stopping, dropped panels,
or flight data. This tests the statistical protocol separately from the
Julia implementation.

Evidence: **synthetic evidence**. 2,048 simulated panels for one design. It cannot establish validity on hardware or after a regime shift.

Each panel has six development units. Each produces a two-step direct
response to shuffled balanced ternary inputs (12 each of -1, 0, 1).
For 36 eligible targets, y[t+2] = g*u[t] + 0.035*u[t]^2 + e[t].
A fresh unit has g = 0.6 + Uniform(-0.2,0.2). Start e at zero and use
e[t] = 0.8*e[t-1] + Uniform(-0.06,0.06). All draws are independent
except as specified. Use two zero leading outputs and two unused zero
trailing inputs if constructing full records.

Choose between an affine regression and an intercept plus linear
and quadratic regression using leave-one-development-unit-out mean
RMSE. Use the affine candidate within 0.001 of the minimum. Refit on
the six development units. With balanced ternary inputs, the saturated
quadratic predicts three cell means. The affine fit uses the grand mean
and half the difference between the positive and negative cell means.
Freeze the chosen fit. Use the 18th smallest of 19 whole-run maximum
absolute errors for a 90% band. Report simultaneous hits, mean half-width,
model frequencies and Monte Carlo standard errors. Check the matched
count against 90% with a prespecified four-null-standard-error tolerance.

1. Calibrate on 19 independent units. Assess a fresh independent unit.
2. Keep the same band and replay that fresh unit with gain increased
   by 0.45. This tests an unmodeled deployment change.
3. Reuse the gain of the first calibration unit for 18 additional
   independent visits. Mislabel its 19 visits as independent calibration
   units and assess the same fresh, unshifted unit. This deliberately
   violates unit exchangeability.

Report paired changes relative to case 1 with Monte Carlo standard
errors. Cases 2 and 3 are diagnostic controls without pass thresholds.
A simulation cannot establish validity on hardware or after regime shift.

## Results

Evidence: **synthetic evidence**. 2,048 simulated panels for this design alone. Coverage fell to 2.73% after the gain shift.

The pre-score protocol was recorded in Git blob
`49f155a4d27d46258a7786c7c31585ee442923d1`. Two V8 executions agreed
exactly. The affine model won 598 panels and the quadratic model won
1,450. Both choices used development records only.

| Case | Whole-run hits / 2,048 | Coverage (MC SE) | Mean half-width (MC SE) | Paired coverage change (MC SE) |
| --- | ---: | ---: | ---: | ---: |
| Matched | 1,837 | 89.70% (0.67 pp) | 0.31331 (0.00078) | Reference |
| Gain shift | 56 | 2.73% (0.36 pp) | 0.31331 (0.00078) | −86.96 pp (0.80 pp) |
| Shared unit | 1,342 | 65.53% (1.05 pp) | 0.25030 (0.00148) | −24.17 pp (1.01 pp) |

The matched case fell inside the predeclared 90% ± 2.65 percentage
point check. Reusing the same physical unit narrowed the bands and
lost coverage. The large shift overwhelmed the matched calibration.
These are synthetic controls for this design alone. The code uses
closed-form cell means and does not execute the Julia package.

## Julia verification

Evidence: **numerically verified**. Julia reproduced both model frequencies and all three hit counts of the independent oracle.

Run `julia --project=. examples/run_calibration_replay.jl`. At dd45a06b
the Julia replay padded records by only one sample. That encoding matched
the paired values but failed to exercise the prespecified two-step delay.
The corrected replay uses two samples at each end and checks all 36 first
panel target indices and fitted cell predictions. Julia 1.10.14 reproduced
both model frequencies and all three hit counts across 2,048 panels.
Mean half-widths agreed with the independent oracle within 5e-16.
These checks leave physical-unit coverage and regime transfer open.
