# Paired ablations and informative loss

Locked before scoring on the design at `17a8467e667609601b1212e632a64acd1909297a`.
Both experiments are synthetic. No reselection, extension or tuning on the
assessment panels. Require an independent Julia replay before qualification.

Evidence: **synthetic evidence**. 512 and 2,048 simulated paired panels. No detection rate reached 80% for the slow pole.

## Direction and weights

Regenerate the [frozen projection](weighted_pilot.md) on 128 development
panels at seed 20270130. Use seed 20270201 for 512 new paired panels,
eight cells, four 1,500-sample windows, 5,664 scored transitions, 20
diagonal rotations and matched fast and slow poles. Test truth and the
original +0.2 departure under SK, QK, SR and QR in that order. S uses
the signed normalized negative moment, Q its square. K uses known inverse
transition variances. R uses the candidate-specific inverse block residual
mean square in feedback_slow.js, floored at 1e-4 times window residual mean
square and fixed across rotations. Only the scoring weights change.

Reject at a unique identity maximum. Report null and detection counts,
marginal 95% Wilson intervals and paired detection differences SK−QK,
SR−QR, SR−SK, QR−QK and reset minus continuous, including discordance
and paired SE. Screen each cell, pole and method separately against
2–8% empirical null rejection and 80% detection. Require finite positive
norms and structural consistency. Audit first-panel scores with scalar
residual reconstruction to absolute plus relative tolerance 1e-8 and
equal decisions. The pilot and nominal plant dynamics are fixed.

## Informative loss

Use 2,048 new paired panels at xorshift32 seed 418124. Follow
[the roster design](shared_outage.md) for generation of 26 two-visit
units, grouped development on six, calibration on 19 and one fresh,
then draw 20 uniforms. Keep selection, alignment, margin, limit and the
90% rank of 18 fixed. Remove only visit two.

- Clean keeps every visit.
- Independent drops visits when the corresponding uniform is below .05.
- Informative drops visits where abs(true unit gain − .6) exceeds .19.
- Shift applies informative loss in calibration and keeps fresh units complete.

Gain is a simulator variable and never enters fitting. Strict withholds
on any missing calibration visit. Conservative assigns an infinite score
to each affected unit and withholds with two or more missing units.
A missing fresh visit is incomplete and never an operational hit.
Track simulator-only latent hits on incomplete issued units separately.
Report issuance, incomplete and issued-incomplete counts, hits per panel
and among issued, mean finite half-widths and paired changes with panel SE.

For q=.95, clean issuance is 1 and hit probability .9. Otherwise strict
and conservative issuance are q^19 and 2q^19. Under matched independent
or informative loss, operational hit probabilities are .9 q^20 and
q^20 (.9 + 18/19) by exchangeability of complete units conditional on
masks, assuming continuous scores. Check rates within four binomial SE.
No shift coverage gate. Compare sorted rank to exceedance counts, require
finite issued widths and verify strict issuance and hits are nested in
the conservative policy.

## Locked results

Evidence: **numerically verified**. The V8 results were reproduced in Julia from the same draws. The seeds are spent.

Protocols at `cf217525c64ac170d07de79e679ec36e23d9705f`.
The V8 results below were independently reproduced at `269c419` on
Windows with Julia 1.13.5, one Julia and one OpenBLAS thread. Both
studies passed their arithmetic and count checks in
[the five-track replay](../examples/maturity_replay.jl).
The new seeds are spent. Preserve the earlier pilots and failures.

### Closed-loop assignment

Evidence: **synthetic evidence**. 512 simulated paired panels. The best slow-pole detection was 24.61%, below the 80% gate.

Each entry gives counts out of 512 in method order SK, QK, SR, QR.
F and S in the pole column stand for .75 and .98. Odd cells reset,
even cells continue. Cells 1–4 use independent references and 5–8
held steps. Cells 1–2 and 5–6 attenuate sensor noise with excitation.
The last column counts discordant detections in contrast order
SK−QK, SR−QR, SR−SK, QR−QK.

| Cell | Pole | Null | Detection | Discordant |
|---:|:---:|---|---|---|
| 1 | F | 26 34 21 19 | 219 191 78 51 | 28 29 177 174 |
| 1 | S | 21 28 26 24 | 25 29 32 22 | 18 26 43 43 |
| 2 | F | 26 34 21 19 | 219 191 78 51 | 28 29 177 174 |
| 2 | S | 21 28 26 24 | 25 29 32 22 | 18 26 43 43 |
| 3 | F | 24 23 25 24 | 182 153 186 156 | 31 32 14 15 |
| 3 | S | 17 25 19 25 | 21 23 24 25 | 24 25 9 8 |
| 4 | F | 24 23 25 24 | 182 153 186 156 | 31 32 14 15 |
| 4 | S | 17 25 19 25 | 21 23 24 25 | 24 25 9 8 |
| 5 | F | 21 31 29 36 | 484 484 278 261 | 0 17 222 239 |
| 5 | S | 24 27 17 28 | 126 108 72 53 | 22 23 114 101 |
| 6 | F | 21 31 29 36 | 484 484 278 261 | 0 17 222 239 |
| 6 | S | 25 27 17 28 | 126 108 72 53 | 22 23 114 101 |
| 7 | F | 22 23 22 23 | 468 468 469 469 | 0 0 3 3 |
| 7 | S | 22 25 25 25 | 67 56 71 55 | 25 30 12 9 |
| 8 | F | 22 23 22 23 | 468 468 469 469 | 0 0 3 3 |
| 8 | S | 23 26 25 25 | 68 57 71 55 | 25 30 13 10 |

All 64 empirical null rates passed the screen. Only 12 detections
met the power gate. None did so for the slow pole. Its best detection
was 126/512 (24.61%, marginal Wilson 95% interval 21.08–28.52%).
With held steps and changing noise at the fast pole, SK and QK detected
484/512 (94.53%, 92.21–96.19%), with identical decisions. SR detected
278/512 (54.30%, 49.97–58.56%). The paired SR−SK change was −40.23
percentage points (SE 2.31 points). With stationary noise in cells 7–8
that change was +0.20 points (SE 0.34). Known transition variance
is privileged simulator information. These rates cannot support a
recommendation to use oracle weights in a measured system. K uses
marginal variances and does not whiten the full residual covariance.
R changes only the scoring weights. Both use the same privileged
pilot. Signed and squared scores disagree in other cells and on null
panels even when the detection counts coincide.

Reset minus continuous had zero discordant detections except SK and QK
in slow cells 7–8. Each lost one detection (−1/512, SE 1/512). Agreement
at this resolution does not establish equivalence. All 2,560 first-panel
scalar score comparisons passed, with maximum absolute error below
2.74e−12 and identical decisions in 128 comparisons.

The [JavaScript replay](../examples/weighted_ablation.js) prints every
Wilson interval, paired change, SE and discordance. The paired SE is
sqrt((d/n−change²)/(n−1)) for d discordances and n paired panels.
The [Julia replay](../examples/weighted_ablation.jl) checks every count
and discordance against this table. Keep the original +0.2 departure.
The separate [registered boundary experiment](sensor_boundary.md)
compares changing one transition with recomputing the block scale.

### Informative visit loss

Evidence: **synthetic evidence**. 2,048 simulated panels. Physical coverage still needs fresh independent units.

The grouped selector chose affine 439 times and quadratic 1,609 times.
Each row has 2,048 panels. Incomplete counts refer to fresh units.
Latent hits are simulator-only and never enter operational totals.
Widths are mean finite half-widths. Hit percentages include one SE
in percentage points. The last percentage uses issued panels only.

| Mask | Policy | Issued | Incomplete | Issued incomplete | Hits | Latent | Width | Hits/panel % | Hits/issued % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | strict | 2048 | 0 | 0 | 1860 | 0 | 0.327121 | 90.82 ± 0.64 | 90.82 ± 0.64 |
| clean | conservative | 2048 | 0 | 0 | 1860 | 0 | 0.327121 | 90.82 ± 0.64 | 90.82 ± 0.64 |
| independent | strict | 778 | 113 | 39 | 676 | 31 | 0.328812 | 33.01 ± 1.04 | 86.89 ± 1.21 |
| independent | conservative | 1551 | 113 | 84 | 1371 | 73 | 0.339273 | 66.94 ± 1.04 | 88.39 ± 0.81 |
| informative | strict | 764 | 114 | 44 | 647 | 24 | 0.319791 | 31.59 ± 1.03 | 84.69 ± 1.30 |
| informative | conservative | 1538 | 114 | 90 | 1345 | 55 | 0.330511 | 65.67 ± 1.05 | 87.45 ± 0.84 |
| shift | strict | 764 | 0 | 0 | 671 | 0 | 0.319791 | 32.76 ± 1.04 | 87.83 ± 1.18 |
| shift | conservative | 1538 | 0 | 0 | 1400 | 0 | 0.330511 | 68.36 ± 1.03 | 91.03 ± 0.73 |

The conservative policy gained 0, 33.94, 34.08 and 35.60 percentage
points of hits per panel in table order (paired SE 0, 1.05, 1.05 and
1.06 points). It issued wider bands on average in the three loss arms.
All specified analytic and nesting checks passed. A separate orthogonal
projection implementation agreed on 40 counts and all eight widths to
within 6e−17.

Gain-dependent losses are informative about unit heterogeneity. Given
the training fit and matched masks, complete units remain exchangeable.
With zero or one missing calibration unit, the complete fresh hit
probabilities are 18/20 or 18/19 respectively. Averaging over issuance
and multiplying by fresh completeness gives .8775 among issued panels.
That is below 90%. The shift breaks the matched-mask assumption. Of
the 90 issued units whose second visit would be hidden under matched
informative loss, only 55 were covered when revealed, versus 1,345
of 1,448 retained units. These are descriptive simulator counts.
Physical coverage still needs fresh independent experimental units.

Run `node examples/informative_outage.js` for every SE and
`julia --project=. examples/informative_outage.jl` for package parity.
Neither script changes the package's public calibration rules.
