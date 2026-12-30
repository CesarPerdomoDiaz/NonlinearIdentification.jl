# Equal-cost reset comparison

Run `node examples/feedback_budget.js`. The [fixed design](dwell_control.md)
uses seed 20270126, 512 paired panels per cell, four windows of 1500 samples
and 5664 scored transitions. Each panel shares its reference and innovation
draws across both arms, sensor schedules and dwell choices. Counts below
are true-vector rejections and detections of a +0.2 quadratic shift.
The paired difference is reset minus continuous detection fraction.
SE uses the sample variance of those 512 paired differences.

Evidence: **synthetic evidence**. 512 simulated panels per cell. No physical actuator.

| Sensor | Dwell | Arm | Null | Detected | Effect RMS | Saturated | Paired difference (SE) |
|---|---|---|---:|---:|---:|---:|---:|
| shared | 1 | reset | 25 | 53 | 0.0076555 | 5.101% | 0.000000 (0.000000) |
| shared | 1 | continuous | 25 | 53 | 0.0076555 | 5.101% |  |
| stationary | 1 | reset | 28 | 131 | 0.0085514 | 5.101% | 0.000000 (0.000000) |
| stationary | 1 | continuous | 28 | 131 | 0.0085514 | 5.101% |  |
| shared | 12/15 | reset | 27 | 175 | 0.0237324 | 2.412% | 0.000000 (0.000000) |
| shared | 12/15 | continuous | 27 | 175 | 0.0237324 | 2.412% |  |
| stationary | 12/15 | reset | 30 | 371 | 0.0241004 | 2.414% | 0.000000 (0.000000) |
| stationary | 12/15 | continuous | 30 | 371 | 0.0241004 | 2.414% |  |

All 20 rotations compose within the declared groups and preserve the
conditioned prefixes. Structural residual identities and positive weighted
norms were checked throughout. On the first panel every arm and schedule
was compared with direct isolated-window or uninterrupted replay, including
the assignment filter under each rotation. This synthetic reference uses
a scalar JavaScript implementation. The Julia replay below checks the same panels. Elapsed field time and physical actuator behavior were not tested.

All null counts met the 2–8% empirical gate. Detection peaked at
371/512 (72.46%) and missed 80% in every cell. No shifted decision changed
within a pair. This zero observed discordance and its zero sample SE
cannot establish equivalence. The first 84 targets of each window are
excluded, giving the stable system time to attenuate initialization
differences. Before changing the sample budget, quantify that attenuation
from the actual state histories and test a prespecified slower-memory
stress case on new seeds. Keep the original result visible.

## Monte Carlo precision

Evidence: **synthetic evidence**. Intervals for the simulated counts above.

Marginal 95% Wilson intervals in percent use 512 panels per cell. They
are descriptive, without adjustment for the four paired comparisons.
Each arm has the same counts. For stationary noise with long dwell, the
null point estimate passed the empirical check but the upper endpoint
exceeds 8%. The best detection interval lies below the 80% target.

| Sensor | Dwell | Null (%) | Detection (%) |
| --- | --- | ---: | ---: |
| Shared | 1 | 3.33–7.11 | 8.00–13.29 |
| Stationary | 1 | 3.81–7.79 | 22.00–29.54 |
| Shared | 12/15 | 3.65–7.56 | 30.20–38.39 |
| Stationary | 12/15 | 4.13–8.24 | 68.44–76.15 |

## Julia replication and initial state sensitivity

Evidence: **numerically verified**. Julia and JavaScript agree on all counts.

Run `julia --project=. examples/feedback_budget.jl`. Julia 1.10.14
matched the JavaScript reference for all 16 rejection counts, all
eight saturation fractions and all paired changes. Maximum effect RMS
discrepancy was 6.94e-18. The two arms have equal power in this sample.

### Sensitivity to the initial state

Evidence: **synthetic evidence**. The same simulated histories, 1,536 boundaries per cell.

A descriptive follow-up used the same reference histories. For each of
the three interior boundaries per panel, compare the applied actuator
signal after reset with its continuously filtered counterpart. The
root mean square difference over the 1,536 paired boundaries per cell
was 0.047907–0.098233 at window sample 1. By sample 84, the first scored
origin, the range was 5.990e-10–6.428e-10. This attenuation explains why
these stable dynamics offer little leverage on reset sensitivity.
It gives no assurance for systems with slower actuator dynamics.

## Synthetic stress protocol, locked before execution

Evidence: **unresolved**. The design. The next section reports the outcome.

Use seed 20270127 for 512 new paired panels. Preserve all original
settings, pilot lag rule, 20 rotations, scoring mask and threshold,
except that the actuator and matched assignment filter both use pole 0.98.
The reset and continuous arms use the same underlying draws. Include
a 0.75-pole instrument as a separate mismatch control on the same
0.98-pole plant. Keep the 0.2 quadratic departure. For both filters,
report null and detection counts per cell, Wilson intervals, discordant
pairs, reset-minus-continuous power differences and paired standard errors.
Report applied-input RMS differences at samples 1 and 84 for each cell.
Check structural identities, rank and the group action before interpreting
counts. No sample expansion or parameter selection from these outcomes.
Use the original empirical 2–8% null and 80% detection gates separately
for each matched-filter cell. The mismatch arm is descriptive.

### Slow actuator results

Evidence: **synthetic evidence**. 512 simulated panels per cell, counts equal in two programs.

Protocol commit `2677fa56535da8ae2f2445086d4d55d0010123f1`. Reproduce
with `node examples/feedback_slow.js` and
`julia --project=. -e 'include("examples/feedback_budget.jl"); FeedbackBudget.validate_slow()'`.
Both use 512 panels per cell. Each pair of counts lists reset first,
continuous second. Each filter uses the same realized slow-plant data.

| Sensor | Dwell | Matched null | Matched detection | Mismatched null | Mismatched detection | Input RMS difference at 1 → 84 |
|---|---|---:|---:|---:|---:|---:|
| Shared | 1 | 28 / 28 | 29 / 29 | 26 / 26 | 26 / 26 | 0.009170 → 0.000957 |
| Stationary | 1 | 23 / 23 | 24 / 25 | 21 / 21 | 22 / 22 | 0.042622 → 0.002435 |
| Shared | 12/15 | 32 / 32 | 67 / 67 | 26 / 26 | 21 / 21 | 0.026820 → 0.001526 |
| Stationary | 12/15 | 29 / 28 | 40 / 40 | 28 / 28 | 27 / 27 | 0.049014 → 0.002704 |

The matched stationary, single-sample cell had one continuous-only
detection. Reset minus continuous power was −1/512 with paired SE 1/512.
The matched stationary long-dwell cell had one reset-only null rejection.
All other paired decisions agreed, giving zero observed power differences
and paired SEs elsewhere. The small number of discordances cannot show
equivalence.

Marginal 95% Wilson intervals in percent, by count out of 512, apply
separately to each null and detection entry. No multiplicity adjustment.

| Count | Interval | Count | Interval |
|---:|---:|---:|---:|
| 21 | 2.70–6.19 | 27 | 3.65–7.56 |
| 22 | 2.85–6.42 | 28 | 3.81–7.79 |
| 23 | 3.01–6.65 | 29 | 3.97–8.02 |
| 24 | 3.17–6.88 | 32 | 4.46–8.69 |
| 25 | 3.33–7.11 | 40 | 5.79–10.46 |
| 26 | 3.49–7.34 | 67 | 10.44–16.28 |

Julia and JavaScript agreed on all 32 counts and the discordant pairs.
All matched null proportions passed the 2–8% empirical check, although
some upper endpoints exceed 8%. Even the highest detection rate, 13.09%,
missed the 80% target. The original pole and slow pole have different seeds
and effective perturbations. Avoid interpreting their difference as a paired
causal estimate. The matched filter alone cannot restore the lost response.
A [longer design with a different test](slow_actuator_results.md) reached the
target later. It does not change the counts above.
