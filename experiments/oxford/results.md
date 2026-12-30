# A fast drive fit can fail under a sustained discharge

**Rejected on all three cells.** A quadratic input–output model trained
only on the dynamic drive overpredicted the displayed pulse voltage
by 231–275 mV on average across the three held cells. Simply keeping
the most recent reading gave 9–12 mV RMSE on each. All 62,850 rolling
forecasts were finite and in range. Completing every forecast did
little to protect against systematic error.

Evidence: **independent experimental validation**. Negative result. Three held cells, five repeats each, scored once under a frozen design.

[Schommer and Domenico Sciortino, Experiment I](https://doi.org/10.5281/zenodo.12543440)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) supplied the
measurements. These are derived error summaries. See the [original
question and attribution](README.md), [frozen design](forecast_design.md)
and [exposure inventory](../../docs/assessment_inventory.md).
Only the logger display is evaluated. Instrument latency and physical
availability at deployment are unknown.

## Primary endpoint

Evidence: **independent experimental validation**. Three held cells, 745 targets each. The quadratic model lost every comparison.

One second ahead, pulse including transition. Each entry is RMSE /
99th percentile absolute error in mV, using all 745 targets of one
cell. Each of five repeats contributes 149. All four comparators
beat quadratic on **both** statistics on every cell. Each comparison
used the same origins, past logger values through the origin and
targets. No future load signal entered the rolling forecast.

| Cell | Hold | Secant | Profile | Affine | Quadratic |
|---|---:|---:|---:|---:|---:|
| 3 | 11.18 / 65.03 | 41.47 / 234.93 | 5.81 / 10.49 | 201.30 / 221.85 | 278.21 / 350.92 |
| 4 | 10.45 / 58.32 | 39.31 / 221.32 | 5.79 / 10.84 | 198.05 / 219.45 | 265.29 / 336.36 |
| 5 | 9.28 / 52.07 | 35.07 / 215.75 | 5.60 / 13.65 | 190.87 / 210.49 | 234.81 / 302.02 |

## Where the error arose

Evidence: **independent experimental validation**. A breakdown of the same single assessment, not further evidence.

Pooled RMSE in mV. Each interval below refers to the target, with
transition indicating that the origin was still on the drive.

| Lead and interval | Targets | Hold | Secant | Profile | Affine | Quadratic |
|---|---:|---:|---:|---:|---:|---:|
| 1 s drive | 4,050 | 90.54 | 119.57 | 16.06 | 77.42 | 71.37 |
| 1 s transition | 75 | 47.66 | 203.61 | 8.31 | 167.10 | 172.18 |
| 1 s pulse origin | 2,160 | 5.62 | 10.53 | 5.62 | 197.74 | 262.60 |
| 1 s pulse total | 2,235 | 10.33 | 38.71 | 5.73 | 196.79 | 260.07 |
| 1 s all | 6,285 | 72.94 | 98.72 | 13.34 | 132.79 | 165.33 |
| 0.2 s pulse total | 2,235 | 1.36 | 2.20 | 1.36 | 37.97 | 91.16 |
| 0.2 s all | 6,285 | 26.59 | 27.70 | 11.31 | 34.18 | 60.72 |

On the drive, quadratic improved on affine and hold but trailed the
repeated-schedule profile. Its worst errors persisted after transition.
At the one-second lead including transition, the mean signed errors
from the displayed runs were approximately +274.73, +261.72 and
+230.86 mV on cells 3, 4 and 5, respectively. Their pooled mean was
+255.77 mV. With the origin already in the pulse it was +259.64 mV.
The profile uses the common schedule and elapsed tick. It
clamps to its last training tick and reduces to hold for pulse origins.
The profile's advantage on the full pulse therefore comes from just
75 transition targets. Do not extrapolate it to an unseen schedule.

The maximum sample age was 0.1013 s. Actual source separations ranged
from 0.0991 to 0.3009 s at nominal 0.2 s and from 0.8990 to 1.1011 s at
nominal 1 s. The primary endpoint alone spanned 0.9183 to 1.0217 s.

| Pulse RMSE by 1 s origin offset (mV) | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Targets | 450 | 450 | 450 | 450 | 435 |
| Hold | 8.87 | 10.95 | 12.08 | 12.50 | 5.51 |
| Secant | 35.22 | 51.16 | 43.81 | 40.61 | 3.86 |
| Profile | 5.75 | 5.74 | 5.74 | 5.90 | 5.51 |
| Affine | 195.72 | 195.79 | 196.33 | 196.76 | 199.41 |
| Quadratic | 257.40 | 258.29 | 259.90 | 261.28 | 263.57 |

Here the offset is `(origin − 6) mod 5` on a one-based clock. All
15 repetitions contribute 30 targets at each of offsets 0–3 and 29
at offset 4. Logger times establish sample order. They do not prove
physical receipt by a deployed controller. The held condition combines
a device change and sustained loading. These results cannot separate
duration from a change in the instantaneous current range.

## All repetitions at the primary endpoint

Evidence: **independent experimental validation**. The same assessment by run. Repeats on the same cell share equipment and schedule.

Primary RMSE in mV. The last two columns give quadratic absolute-error
p99 and signed bias in mV. Positive bias means overprediction.

| Run | Hold | Secant | Profile | Affine | Quadratic | p99 | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| ID3_1 | 11.50 | 42.57 | 5.85 | 201.94 | 280.35 | 351.90 | 277.00 |
| ID3_2 | 11.40 | 43.65 | 5.80 | 201.05 | 277.41 | 349.73 | 273.70 |
| ID3_3 | 10.97 | 41.02 | 5.81 | 201.35 | 278.22 | 351.57 | 274.88 |
| ID3_4 | 11.13 | 39.27 | 5.81 | 201.20 | 277.70 | 349.88 | 274.42 |
| ID3_5 | 10.87 | 40.71 | 5.77 | 200.98 | 277.34 | 349.98 | 273.66 |
| ID4_1 | 10.68 | 38.88 | 5.74 | 198.51 | 267.08 | 337.21 | 263.62 |
| ID4_2 | 10.67 | 39.74 | 5.78 | 197.99 | 264.96 | 334.44 | 261.33 |
| ID4_3 | 10.45 | 38.17 | 5.75 | 198.15 | 265.62 | 336.28 | 262.15 |
| ID4_4 | 10.04 | 39.29 | 5.86 | 197.82 | 264.30 | 334.53 | 260.66 |
| ID4_5 | 10.41 | 40.44 | 5.81 | 197.78 | 264.48 | 335.48 | 260.83 |
| ID5_1 | 9.20 | 34.76 | 5.59 | 191.26 | 235.70 | 302.01 | 231.81 |
| ID5_2 | 9.36 | 34.85 | 5.62 | 190.78 | 234.59 | 301.99 | 230.71 |
| ID5_3 | 9.18 | 35.39 | 5.64 | 190.78 | 234.25 | 300.47 | 230.34 |
| ID5_4 | 8.97 | 34.84 | 5.66 | 190.51 | 233.70 | 299.40 | 229.48 |
| ID5_5 | 9.70 | 35.49 | 5.47 | 191.03 | 235.81 | 302.33 | 231.97 |

## Conditional replay

Evidence: **independent experimental validation**. Negative result. Both learned models failed on all 15 runs.

Using measured current throughout and only six initial voltages,
**both learned recursions left (0,6) V in every run**. Affine stopped
at tick 11 once and tick 12 fourteen times. Quadratic stopped at tick
11 eight times and tick 12 seven times. Respectively 6,271 and 6,278
of 6,285 targets failed or were suppressed. The common scoring window
starts at tick 11, leaving five earlier ticks at the earliest one-second
origin. Replay propagates ticks 7–10 without credit. Affine retained
14 finite scored targets, then 15 first failures across the runs and
6,256 suppressed targets. Quadratic retained 7 with 15 first failures
and 6,263 suppressed targets. Both aggregate losses
are infinite. Full-trajectory RMSE for the anchored constant and
profile was 179.98 and 50.64 mV. A one-step regression can depend
critically on frequent measured corrections.

## Verification and limits

Evidence: **numerically verified**. Two separate programs agreed on trajectories, scores and the decision. This adds no recordings.

Training on cells 1–2 at `93df48f` preceded assessment at `08428ff`.
The two paths agreed on 87,990 trajectory entries including masks,
4,180 score rows and the decision. The full table of scores is not in this
repository. Its SHA-256 is
`282ea710c4014b2613f7ba08080a6dc30e178128263502a943b5b6990bd883fd`. Use the generated rehearsal for software
replication. This physical assessment is spent.

Five repeats on the same cell share equipment and schedule. There are
only three held cells. No population interval or claim about unseen
laboratories, chemistry, safety or general battery performance follows.
