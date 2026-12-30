# A linear reference check can miss dependence

In this [preregistered synthetic stress test](assignment_dependence.md)
the commanded reference has its usual marginal distribution and zero
linear covariance with the sensor residual. The two interventions make
the **sign** of one innovation depend on the **magnitude** of the
assigned reference. At the true structural coefficient the squared
linear moment L² rejected only 5 and 7 times out of 256. The squared
even moment D² rejected 256 times in both directions. The diagnostic
uses the known injection phase. Its success here cannot establish the
exogeneity of an experimental reference.

Evidence: **synthetic evidence**. 256 simulated paired panels. The diagnostic uses the known injection phase.

## Rejections in 256 paired panels

Evidence: **synthetic evidence**. Simulated panels from one registered seed and one fast plant.

First run at `319cecf`, development seed 20270130 and
consumed assessment seed 20270211. The pilot coefficients were
`(0.002167717516033558, 0.004302071371243642, 0.18830827236439035)`.
S is the full signed projection and Q its square. At the specified
phase, D uses a centered squared reference, L a linear reference and
H a centered squared reference times a centered squared residual.
The superscript squares a pooled moment. Wilson intervals are marginal.
Only clean truth has a null screen (2–8%). Only the two clean +0.2
departures have a power gate (≥80%). The other counts are responses to a
broken assignment assumption. The true structural parameter is unchanged.

| Intervention | Score | Count | Rate (%) | 95% interval (%) | Gate |
|---|---|---:|---:|---:|---|
| Clean | S | 15 | 5.86 | 3.58–9.44 | Pass |
| Clean | Q | 13 | 5.08 | 2.99–8.49 | Pass |
| Clean | D | 12 | 4.69 | 2.70–8.01 | Pass |
| Clean | D² | 17 | 6.64 | 4.19–10.38 | Pass |
| Clean | L² | 12 | 4.69 | 2.70–8.01 | Pass |
| Clean | H² | 17 | 6.64 | 4.19–10.38 | Pass |
| Negative | S | 83 | 32.42 | 26.98–38.38 | Descriptive |
| Negative | Q | 53 | 20.70 | 16.19–26.08 | Descriptive |
| Negative | D | 256 | 100.00 | 98.52–100.00 | Descriptive |
| Negative | D² | 256 | 100.00 | 98.52–100.00 | Descriptive |
| Negative | L² | 5 | 1.95 | 0.84–4.49 | Descriptive |
| Negative | H² | 10 | 3.91 | 2.14–7.04 | Descriptive |
| Positive | S | 1 | 0.39 | 0.07–2.18 | Descriptive |
| Positive | Q | 41 | 16.02 | 12.03–21.01 | Descriptive |
| Positive | D | 0 | 0.00 | 0.00–1.48 | Descriptive |
| Positive | D² | 256 | 100.00 | 98.52–100.00 | Descriptive |
| Positive | L² | 7 | 2.73 | 1.33–5.54 | Descriptive |
| Positive | H² | 18 | 7.03 | 4.49–10.84 | Descriptive |
| Clean +0.2 | S | 231 | 90.23 | 85.98–93.30 | Pass |
| Clean +0.2 | Q | 231 | 90.23 | 85.98–93.30 | Pass |

A sign reversal changed the one-sided D decision in every panel of the
positive arm relative to D². In contrast, the two full-row scores S
and Q gave identical decisions on the clean +0.2 departure. Equal
observed counts do not imply interchangeable tests.

## Identity moments

Evidence: **synthetic evidence**. Means over the same 256 simulated panels, compared with nine analytic targets.

Each row averages an identity score over the 256 panels. All nine
specified analytic targets fell within four standard errors of their
observed means. The full projected score S has no analytic target here.

| Intervention | Moment | Mean | Panel SE | Target |
|---|---|---:|---:|---:|
| Clean | S | 0.113303 | 0.097880 | — |
| Clean | D | -0.000108 | 0.002589 | 0.000000 |
| Clean | L | 0.000670 | 0.001873 | 0.000000 |
| Clean | H | 0.002295 | 0.002546 | 0.000000 |
| Negative | S | 1.391935 | 0.099347 | — |
| Negative | D | 0.304897 | 0.002488 | 0.304769 |
| Negative | L | -0.001732 | 0.001857 | 0.000000 |
| Negative | H | 0.002855 | 0.002487 | 0.000000 |
| Positive | S | -1.136812 | 0.100744 | — |
| Positive | D | -0.303613 | 0.002463 | -0.304769 |
| Positive | L | 0.002995 | 0.001797 | 0.000000 |
| Positive | H | 0.002160 | 0.002631 | 0.000000 |

## Paired decisions

Evidence: **synthetic evidence**. The same 256 simulated panels. Arms share the same random draws.

Gains and losses count panels unique to the first and second decision
respectively. Changes and paired standard errors are in percentage points.
The two arms in a contrast share the same random draws.

| Arm or arm contrast | Score or score contrast | Gains | Losses | Change | SE |
|---|---|---:|---:|---:|---:|
| Clean | Q−S | 6 | 8 | -0.78 | 1.46 |
| Clean | D²−D | 8 | 3 | 1.95 | 1.29 |
| Clean | D²−L² | 16 | 11 | 1.95 | 2.03 |
| Clean | D²−H² | 15 | 15 | 0.00 | 2.14 |
| Negative | Q−S | 1 | 31 | -11.72 | 2.09 |
| Negative | D²−D | 0 | 0 | 0.00 | 0.00 |
| Negative | D²−L² | 251 | 0 | 98.05 | 0.87 |
| Negative | D²−H² | 246 | 0 | 96.09 | 1.21 |
| Positive | Q−S | 41 | 1 | 15.63 | 2.34 |
| Positive | D²−D | 256 | 0 | 100.00 | 0.00 |
| Positive | D²−L² | 249 | 0 | 97.27 | 1.02 |
| Positive | D²−H² | 238 | 0 | 92.97 | 1.60 |
| Negative minus clean | S | 69 | 1 | 26.56 | 2.82 |
| Negative minus clean | Q | 45 | 5 | 15.63 | 2.59 |
| Negative minus clean | D | 244 | 0 | 95.31 | 1.32 |
| Negative minus clean | D² | 239 | 0 | 93.36 | 1.56 |
| Negative minus clean | L² | 4 | 11 | -2.73 | 1.51 |
| Negative minus clean | H² | 4 | 11 | -2.73 | 1.51 |
| Positive minus clean | S | 0 | 14 | -5.47 | 1.42 |
| Positive minus clean | Q | 35 | 7 | 10.94 | 2.44 |
| Positive minus clean | D | 0 | 12 | -4.69 | 1.32 |
| Positive minus clean | D² | 239 | 0 | 93.36 | 1.56 |
| Positive minus clean | L² | 7 | 12 | -1.95 | 1.70 |
| Positive minus clean | H² | 6 | 5 | 0.39 | 1.30 |
| Clean +0.2 | Q−S | 0 | 0 | 0.00 | 0.00 |

## Reproduction

Evidence: **numerically verified**. A second implementation agreed on all 102,400 scores within tolerance and on 5,120 rank decisions.

Use one Julia and one BLAS thread. The original seed is spent. The
first-panel scalar audit checked 400 score values and 20 rejection
decisions. Its maximum score discrepancy was 1.315e−13 or less.

```sh
julia --project=. --startup-file=no -O1 -e 'include("examples/assignment_dependence.jl"); show(AssignmentDependence.study(Ref(UInt64(20270211))))'
```

These counts apply to a fast plant with independent resets, a stationary
sensor and held reference. They leave the slow-pole power limit, actual
instrument validity and other intervention phases open.

The [independent replay](assignment_dependence_replay.md) reconstructs
every panel using a second implementation. All 102,400 scores agreed
within tolerance, including 5,120 rank decisions. The largest absolute
score difference was 1.92 × 10⁻¹². See the paired contrasts and
reproduction commands there.
