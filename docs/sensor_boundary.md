# Sensitivity to the sensor variance transition

Prospective synthetic study based on `2f1194c93f6943fcc14ee264dcd657de2eb7abd0`.
Before scoring, require Julia parity for the [paired ablation](paired_studies.md).
Keep the previous results and power thresholds unchanged. The question is
whether misweighting a single transition, contamination of neighboring
weights, or both can explain the observed loss of detection.

Evidence: **synthetic evidence**. 256 simulated paired panels at the fast pole. Slow poles, designs without resets and physical sensors are not covered.

Regenerate the original 128-panel pilot with seed 20270130. Reserve
seed 20270202 for 256 paired panels, cells 5 and 7 only, held reference,
fast pole .75, independent resets and either changing sensor noise or
a stationary control. Use four 1500-sample windows, all 5664 transitions,
20 diagonal rotations, truth and the fixed +0.2 departure. Hold the
projection and candidate-specific weights fixed across rotations.
Reject only at a unique identity maximum of the signed score.

Use zero-based indexing within each window. Block one covers 83–298.
The first row of block two is the transition from sample 299 to 300.

| Arm | Weight at 299 | Weights at 300–598 |
|---|---|---|
| K | Known inverse transition variance | Known inverse transition variance |
| R | Original second block | Original second block |
| B | Original first block | Original second block |
| C | Original second block | Recompute excluding 299 |
| BC | Original first block | Recompute excluding 299 |

K and R reproduce the SK and SR definitions on every scored row.
Elsewhere B, C and BC retain R. Use the same candidate residuals,
floor at 1e−4 times the full-window residual mean square, and use
unit weights when the full window is zero. No rows are removed.

Require positive finite norms, fixed assignments and residual alignment.
Check the first panel via independent scalar residual reconstruction
and reweighting, tolerance 1e−8 times one plus the absolute reference
score, and identical decisions. Report counts and marginal 95% Wilson
intervals for each null and detection rate. Report paired detection
changes B−R, C−R, BC−R and BC−K with discordance and paired standard
errors. Apply the empirical 2–8% null and ≥80% power criteria to each
arm separately. No reselection, seed extension or tuning. Results
cannot qualify the slow pole, non-reset designs or physical sensors.

Run `node examples/weighted_boundary.js` for the deterministic fixture.
It checks all 6000 positions, a variance floor and a zero window without
drawing panels. The first assessment used `--assess`. It first ran the
previous Julia replay on a single thread and required all registered
rejection and discordance counts to agree. The seed is now spent. Any
further execution is a reproduction.

## First assessment

Evidence: **synthetic evidence**. 256 simulated paired panels per sensor case in one fixed design.

The first run was made with version `269c419`.
Each entry gives a count in **256** paired panels and a marginal 95%
Wilson interval in percent. The gates apply to observed fractions. A
passing fraction can still have an interval extending outside the gate.

| Sensor | Arm | Truth rejections | Departure detections | Both empirical gates |
|---|---|---|---|---|
| Changing (5) | K | 19 [4.80, 11.30] | 249 [94.46, 98.67] | Yes |
| Changing (5) | R | 20 [5.11, 11.76] | 141 [48.95, 61.05] | No |
| Changing (5) | B | 19 [4.80, 11.30] | 248 [93.96, 98.41] | Yes |
| Changing (5) | C | 20 [5.11, 11.76] | 145 [50.52, 62.57] | No |
| Changing (5) | BC | 18 [4.49, 10.84] | 249 [94.46, 98.67] | Yes |
| Stationary (7) | K | 17 [4.19, 10.38] | 241 [90.56, 96.42] | Yes |
| Stationary (7) | R | 18 [4.49, 10.84] | 241 [90.56, 96.42] | Yes |
| Stationary (7) | B | 17 [4.19, 10.38] | 241 [90.56, 96.42] | Yes |
| Stationary (7) | C | 18 [4.49, 10.84] | 241 [90.56, 96.42] | Yes |
| Stationary (7) | BC | 17 [4.19, 10.38] | 241 [90.56, 96.42] | Yes |

Detection contrasts use the mean and standard error of paired binary
differences, both in percentage points. The signs in the discordance
column refer to the first arm gaining or losing a detection.

| Sensor | Contrast | Net change | Discordant (+/−) | Paired SE |
|---|---|---:|---:|---:|
| Changing | B−R | +41.80 | 108/1 | 3.14 |
| Changing | C−R | +1.56 | 4/0 | 0.78 |
| Changing | BC−R | +42.19 | 109/1 | 3.14 |
| Changing | BC−K | 0 | 0/0 | 0 |
| Stationary | Each of the four | 0 | 0/0 | 0 |

At the moving variance boundary, assigning the first transition to
the preceding weight recovered almost all lost detections. Estimating
the second weight without this transition recovered few. The contrast
isolates two changes in *this* fixed synthetic design. It does not
locate a change point in observed data. Identical detection decisions
on the control panels do not establish population equivalence or
interchangeability under the null.

## Independent reproduction

Evidence: **numerically verified**. Julia matched all 28 counts, 40 interval endpoints, 20 gates and eight changes.

The [Julia implementation](../examples/sensor_boundary.jl) recomputed
the pilot by pooled QR, froze its output before consulting the Node
assessment and then checked the complete table. It matched all 28
counts, 40 interval endpoints, 20 gates and eight changes. The largest
absolute paired SE difference was below 7e−18. Independent first-panel
scalar reconstruction differed by at most 1.11e−13 in Julia. Use one
Julia and one BLAS thread for the replay.

```sh
julia --startup-file=no --project=. -O1 examples/sensor_boundary.jl --replay
```

Omit the flag for a small invented fixture. The separate
[assignment dependence study](assignment_dependence.md) examines a
different failure mode on the stationary schedule.
