# Disentangling slow-actuator perturbation and reference alignment

Evidence: **synthetic evidence**. 512 simulated paired panels. Every detection rate at the original departure fell short of 80%.

## Prespecified synthetic experiment

Use the [equal-cost protocol](feedback_budget.md), including four windows
of 1500 samples, 5664 scored transitions, the first 60 assignments and
commands for lag choice, the diagonal group of 20 rotations and unique
maximum rejection. Keep both sensor schedules, independent and 12/15
sample assignments, reset and continuous histories. Use the same draws
for both actuator poles and all eight cells within each panel. Use
`FeedbackBudget.sample` with a fresh SplitMix64 state for each phase.

1. Calibrate on 128 panels at seed 20270128, without testing hypotheses.
   For each cell separately pool the sum of squares of the applied
   perturbation 0.2 u² over all scored origins and panels for each pole.
   Freeze the square root of the ratio of these sums (0.75 over 0.98)
   as the multiplier. Do not select or drop cells.
2. On 512 new paired panels at seed 20270129, compare the 0.75 plant
   and 0.75 filter (F), the 0.98 plant and 0.98 filter (S), and the
   0.98 plant and 0.75 filter (M). The two slow scores share the same
   realized histories. Test truth and the original +0.2 quadratic
   departure in all three. Also test +0.2 times the frozen multiplier
   on each slow history with both filters (S* and M*). Recompute each
   candidate's block scales before randomization, holding them fixed
   across rotations. Do not change the data-generating coefficients.
3. Report multipliers, pooled perturbation RMS and achieved S*/F RMS
   ratio. Flag deviations beyond 5% without recalibrating. Report null
   and detection counts with marginal 95% Wilson intervals. For paired
   detection changes S−F, S*−S, S−M, S*−M* and S*−F, report discordant
   counts and paired SE (sample SD of differences divided by √512).
   Apply the empirical 2–8% null and 80% detection gates separately to
   the original F and S tests only. M and both rescaled tests are
   diagnostic. No multiplicity correction or sample expansion.
4. Verify the structural identity on every record and positive rank
   throughout. On the first assessment panel per cell independently
   reconstruct the filtered assignments, candidate residuals, scales
   and scalar weighted scores for all rotations, requiring agreement
   within 1e-9 absolute plus 1e-10 relative tolerance and identical
   rejection decisions. Flag any violation before interpretation.

RMS matching changes the tested coefficient. It cannot certify recovery
at the original effect, balance the perturbation waveform, isolate a
causal mechanism, or establish performance on physical equipment.

## Assessment

Evidence: **synthetic evidence**. The multipliers come from 128 simulated pilot panels. First-panel scores agreed with direct scalar calculations.

Protocol commit `7ec7f25fc224633dac469d005709d64b16f4f4a8`.
Run `julia --project=. --startup-file=no -O1 examples/feedback_pilot.jl`
with one OpenBLAS thread. On Julia 1.10.14 all 1,280 first-panel scores
agreed with direct scalar calculations within 7.54e-13, with identical
decisions. Structural and rank checks passed throughout.

The pilot achieved the RMS tolerance in all eight cells. The frozen
multipliers imply quadratic departures of about 1.08 to 2.86, much larger
than the original 0.2. The two slow filters share the same applied RMS.

| Cell | Dwell | Sensor | History | Multiplier | F RMS | S RMS | S\* RMS | S\*/F |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | 1 | Shared | Reset | 14.30565 | 0.0076310 | 0.0005503 | 0.0078720 | 1.03159 |
| 2 | 1 | Shared | Continuous | 14.30608 | 0.0076310 | 0.0005503 | 0.0078722 | 1.03161 |
| 3 | 1 | Stationary | Reset | 10.58480 | 0.0085301 | 0.0008200 | 0.0086791 | 1.01747 |
| 4 | 1 | Stationary | Continuous | 10.58375 | 0.0085301 | 0.0008200 | 0.0086783 | 1.01738 |
| 5 | 12/15 | Shared | Reset | 5.41400 | 0.0235963 | 0.0043506 | 0.0235540 | 0.99821 |
| 6 | 12/15 | Shared | Continuous | 5.41444 | 0.0235963 | 0.0043506 | 0.0235562 | 0.99830 |
| 7 | 12/15 | Stationary | Reset | 5.40858 | 0.0239658 | 0.0044229 | 0.0239215 | 0.99815 |
| 8 | 12/15 | Stationary | Continuous | 5.40897 | 0.0239658 | 0.0044227 | 0.0239224 | 0.99819 |

### Rejection counts

Evidence: **synthetic evidence**. 512 simulated paired panels per cell. Every F and S detection rate fell short of 80%.

Each entry is out of 512 paired panels. Every F and S null proportion
passed the empirical range and every F and S detection rate fell short of
80%. Several marginal null intervals cross the range limits.

| Cell | Null F | Null S | Null M | F | S | M | S\* | M\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 30 | 30 | 52 | 29 | 30 | 101 | 37 |
| 2 | 30 | 30 | 30 | 52 | 29 | 30 | 101 | 37 |
| 3 | 13 | 29 | 13 | 124 | 28 | 13 | 64 | 26 |
| 4 | 13 | 28 | 13 | 124 | 27 | 13 | 63 | 26 |
| 5 | 24 | 25 | 24 | 205 | 54 | 28 | 359 | 123 |
| 6 | 24 | 25 | 24 | 205 | 55 | 28 | 359 | 123 |
| 7 | 26 | 21 | 26 | 375 | 35 | 30 | 335 | 114 |
| 8 | 26 | 22 | 26 | 375 | 38 | 30 | 337 | 114 |

Marginal 95% Wilson intervals in percent, indexed by hit count.

| Hits | Interval | Hits | Interval | Hits | Interval |
|---:|---:|---:|---:|---:|---:|
| 13 | 1.49–4.30 | 30 | 4.13–8.24 | 101 | 16.51–23.39 |
| 21 | 2.70–6.19 | 35 | 4.96–9.36 | 114 | 18.88–26.07 |
| 22 | 2.85–6.42 | 37 | 5.29–9.80 | 123 | 20.53–27.91 |
| 24 | 3.17–6.88 | 38 | 5.45–10.02 | 124 | 20.71–28.11 |
| 25 | 3.33–7.11 | 52 | 7.83–13.08 | 205 | 35.88–44.34 |
| 26 | 3.49–7.34 | 54 | 8.17–13.51 | 335 | 61.21–69.42 |
| 27 | 3.65–7.56 | 55 | 8.35–13.72 | 337 | 61.61–69.80 |
| 28 | 3.81–7.79 | 63 | 9.74–15.43 | 359 | 66.01–73.92 |
| 29 | 3.97–8.02 | 64 | 9.91–15.65 | 375 | 69.24–76.89 |

### Paired detection contrasts

Evidence: **synthetic evidence**. The same 512 simulated panels. They do not qualify either design at the original departure.

Each entry gives change in percentage points (paired SE), followed by
the number of discordant panel decisions. Uncertainty is conditional on
this pilot. It excludes variation from repeating calibration.

| Cell | S−F | S\*−S | S−M | S\*−M\* | S\*−F |
|---|---:|---:|---:|---:|---:|
| 1 | -4.49 (1.64) / 71 | 14.06 (1.70) / 86 | -0.20 (1.48) / 57 | 12.50 (2.03) / 116 | 9.57 (2.13) / 123 |
| 2 | -4.49 (1.64) / 71 | 14.06 (1.70) / 86 | -0.20 (1.48) / 57 | 12.50 (2.03) / 116 | 9.57 (2.13) / 123 |
| 3 | -18.75 (2.16) / 140 | 7.03 (1.40) / 54 | 2.93 (1.21) / 39 | 7.42 (1.67) / 76 | -11.72 (2.32) / 148 |
| 4 | -18.95 (2.15) / 139 | 7.03 (1.38) / 52 | 2.73 (1.20) / 38 | 7.23 (1.66) / 75 | -11.91 (2.33) / 149 |
| 5 | -29.49 (2.46) / 203 | 59.57 (2.21) / 309 | 5.08 (1.69) / 76 | 46.09 (2.88) / 326 | 30.08 (2.98) / 278 |
| 6 | -29.30 (2.47) / 204 | 59.38 (2.21) / 308 | 5.27 (1.70) / 77 | 46.09 (2.88) / 326 | 30.08 (2.98) / 278 |
| 7 | -66.41 (2.21) / 354 | 58.59 (2.18) / 300 | 0.98 (1.50) / 59 | 43.16 (2.90) / 315 | -7.81 (2.83) / 212 |
| 8 | -65.82 (2.22) / 351 | 58.40 (2.18) / 299 | 1.56 (1.54) / 62 | 43.55 (2.90) / 317 | -7.42 (2.84) / 214 |

At the original departure the strongest slow result was 55/512 (10.74%),
compared with a maximum of 375/512 (73.24%) for the faster plant.
Rescaling increased detection in every slow cell. In cell 5 the matched
filter detected 359/512 versus 123/512 for the mismatch on exactly the
same rescaled records. The S\*−F differences change sign between sensor
schedules. Similar pooled effect size therefore leaves substantial
sensitivity to the sensor and instrument. These synthetic comparisons
do not qualify either design for use at the original departure.

A next experiment could separate temporal alignment from amplitude with
an independently frozen, noise-weighted projection of the applied
quadratic perturbation onto the reference instrument. Keep the original
coefficient shift and use a new set of panels before judging detection.

### Independent reconstruction

Evidence: **numerically verified**. A scalar simulator agreed on all 64 rejection counts and 40 discordances from the same panels.

Run `node examples/feedback_pilot_reference.js` from the package root.
The scalar simulator regenerates the pilot and all assessment panels
from the seeds without Julia inputs. The first eight columns checked per
cell follow the rejection table. The other five are the discordance
counts in contrast order. All 64 rejection counts and 40 discordances
agreed. All eight multipliers and all eight ratios agreed at the five
displayed decimals. The previous slow-pole script retained byte-identical
output. This checks implementation parity on the same simulated panels.
It adds no independent acquisitions or power.
