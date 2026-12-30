# Frozen assignment projection under feedback

Evidence: **synthetic evidence**. 512 simulated panels with known dynamics and noise.

## Preregistered synthetic design

Evidence: **unresolved**. The design. The assessment below reports the outcome.

Use the eight cells, ordering, initialization, input holds, diagonal
group of 20 rotations and four 1,500-sample windows from
[the preceding pilot](feedback_pilot.md). Keep 5,664 scored transitions
and the original +0.2 quadratic coefficient departure throughout.
Draw 128 development panels at seed 20270130 and 512 fresh assessment
panels at 20270131 with FeedbackPilot.panels!, pairing all cells.
Use F (plant/filter 0.75), S (both 0.98) and M (0.98 plant with the
frozen F predictor). S and M share their realized trajectories.

For each matched cell and pole, project the applied perturbation
d = 0.2 u² on an intercept and two assignment-only features at the
actual origin. These are squared clipped-reference filter output and
squared actuator output in a noiseless simulation of the nominal loop
under the reference. Reconstruct both from zero under each rotation,
resetting only in reset arms. Use the original structural coefficients,
no fitted lag, and pooled weighted least squares on development only.
Weight each transition by the inverse known synthetic variance of
e[t+1] − 0.65 e[t], using sensor SD 0.4 or 0.04 and correlation 0.8
including across scale boundaries. Freeze the coefficients. Do not use
assessment responses to set weights or choose features.

For predicted perturbation z and candidate structural residual E,
rank the 20 values of −sum(w z E) / sqrt(sum(w z²)). Reject only at
a unique identity maximum. This test is directional, specified for
a positive departure. Assess truth and the shifted candidate. As an
invalid negative control, add a direct unmodeled path −0.2 z(identity)
to the true residual, held fixed over rotations. This intentionally
breaks exclusion in a synthetic residual experiment. It does not
simulate another dynamical plant. Report weighted pooled cosine
between z and d including their means, counts and marginal 95% Wilson
intervals, and reset minus continuous paired detection changes and SE.
Apply the empirical 2–8% null and 80% detection gates to F and S
separately in every cell. M and invalid controls are descriptive.
Keep all cells and negative results. No pilot reselection or extension.

Check structural identities, full pilot rank and finite nonzero score
denominators. Reconstruct independently with the scalar Node simulator,
compare counts exactly and pooled cosines within 1e-8. These checks are
conditional on the fixed pilot and known synthetic dynamics and noise.

## Assessment

Evidence: **synthetic evidence**. All cells are reported, also those that failed.

Protocol commit `1a65bad10f1232df3b49ec575c3d776b8d4494ec`. From the
package root, run `OPENBLAS_NUM_THREADS=1 julia --project=. -O1 examples/weighted_pilot.jl`
and `node examples/weighted_pilot_reference.js`. The Julia 1.10.14
report prints the 16 frozen coefficient triples for intercept, squared
filtered assignment and squared noiseless actuator. Compare the first
six fields of each data row with Node. The latter uses a separate scalar
reconstruction with a centered two-variable solve and an equivalent
variance formula split into innovation and previous-state contributions.

Each rejection entry gives a count out of 512 and its marginal 95%
Wilson interval in percent. Within each pair, the odd cell resets and
the even cell carries memory. Cells 1–4 use independent assignments.
Cells 5–8 use holds of 12 or 15 samples. Cells 1–2 and 5–6 vary the
sensor scale with the assignment scale. The others have stationary
sensor noise. Invalid denotes rejection of truth under the artificial
direct path, so it cannot be interpreted as nominal size or power.

| Cell | Arm | Cosine | Null | Detection | Invalid |
|---|---|---:|---:|---:|---:|
| 1 | F | 0.92643 | 23 (3.01–6.65) | 222 (39.13–47.69) | 41 (5.96–10.68) |
| 1 | S | 0.81852 | 28 (3.81–7.79) | 35 (4.96–9.36) | 28 (3.81–7.79) |
| 1 | M | 0.30300 | 23 (3.01–6.65) | 25 (3.33–7.11) | 41 (5.96–10.68) |
| 2 | F | 0.92643 | 23 (3.01–6.65) | 222 (39.13–47.69) | 41 (5.96–10.68) |
| 2 | S | 0.81852 | 28 (3.81–7.79) | 35 (4.96–9.36) | 28 (3.81–7.79) |
| 2 | M | 0.30299 | 23 (3.01–6.65) | 25 (3.33–7.11) | 41 (5.96–10.68) |
| 3 | F | 0.86799 | 28 (3.81–7.79) | 182 (31.52–39.79) | 43 (6.29–11.12) |
| 3 | S | 0.69698 | 32 (4.46–8.69) | 39 (5.62–10.24) | 34 (4.79–9.14) |
| 3 | M | 0.43004 | 28 (3.81–7.79) | 28 (3.81–7.79) | 43 (6.29–11.12) |
| 4 | F | 0.86799 | 28 (3.81–7.79) | 182 (31.52–39.79) | 43 (6.29–11.12) |
| 4 | S | 0.69694 | 32 (4.46–8.69) | 39 (5.62–10.24) | 34 (4.79–9.14) |
| 4 | M | 0.43001 | 28 (3.81–7.79) | 28 (3.81–7.79) | 43 (6.29–11.12) |
| 5 | F | 0.97006 | 15 (1.78–4.78) | 486 (92.66–96.51) | 85 (13.63–20.07) |
| 5 | S | 0.97559 | 28 (3.81–7.79) | 120 (19.97–27.30) | 37 (5.29–9.80) |
| 5 | M | 0.33874 | 15 (1.78–4.78) | 35 (4.96–9.36) | 85 (13.63–20.07) |
| 6 | F | 0.97006 | 15 (1.78–4.78) | 486 (92.66–96.51) | 85 (13.63–20.07) |
| 6 | S | 0.97559 | 28 (3.81–7.79) | 120 (19.97–27.30) | 37 (5.29–9.80) |
| 6 | M | 0.33875 | 15 (1.78–4.78) | 35 (4.96–9.36) | 85 (13.63–20.07) |
| 7 | F | 0.96095 | 25 (3.33–7.11) | 467 (88.44–93.37) | 85 (13.63–20.07) |
| 7 | S | 0.96286 | 35 (4.96–9.36) | 74 (11.67–17.76) | 38 (5.45–10.02) |
| 7 | M | 0.52667 | 25 (3.33–7.11) | 32 (4.46–8.69) | 85 (13.63–20.07) |
| 8 | F | 0.96095 | 25 (3.33–7.11) | 467 (88.44–93.37) | 85 (13.63–20.07) |
| 8 | S | 0.96284 | 35 (4.96–9.36) | 74 (11.67–17.76) | 38 (5.45–10.02) |
| 8 | M | 0.52667 | 25 (3.33–7.11) | 32 (4.46–8.69) | 85 (13.63–20.07) |

All 16 matched empirical null rates passed. Some intervals crossed the
gate limits. For each of the 12 reset versus continuous detection pairs,
discordances, observed changes and paired SE were zero. This does not
prove equivalent behavior outside the scored windows.

The fast held cases passed the 80% detection criterion under both
sensor schedules. Independent assignments failed, as did every slow
case. The highest slow cosine (about 0.976) coincided with only 120
detections, even though mismatch reduced this to 35. That cosine is not
centred, and wrong assignments are not orthogonal. In a separate
simulation their rotated predictors had
cosines with a median of 0.37 and a maximum of 0.63. Those are one value per
rotation, pooled over 2,000 windows. The test ranks 19 rotations inside one
panel of four windows, where chance makes some of them look much more alike. In
a [second simulator](../examples/wrong_assignments.py) with 500 panels and a
shared sensor, the closest wrong assignment had a median cosine of 0.77 and a
maximum of 0.97, and it exceeded 0.63 in 88% of the panels. The right
assignment had a median of 0.98. Alignment alone
does not measure signal strength. The invalid path produced 85 false
rejections in the fast held cases (16.6%), while some violations were
essentially invisible. A low rejection rate cannot certify exogeneity.

The gain relative to earlier studies cannot be attributed solely to
projection. The directional test, known scales, features, time alignment
and panels also changed. Before any generalization, preregister a paired
ablation of signed versus squared scores and estimated versus known
weights on new panels. Preserve this slow design, with 6,000 samples and holds
of 12 or 15, as unsupported. A [longer design](slow_actuator_results.md) passed
its own registered gates later.

### Independent numerical audit

Evidence: **numerically verified**. A scalar reconstruction in JavaScript matched all 72 counts.

The first Node reconstruction mistakenly multiplied simulated sensor
noise by its SD a second time. This left null ranks and cosines unchanged
but inflated detection, including 512/512 for the fast held cases.
Correcting the redundant factor of 0.4 without changing the protocol,
seeds or Julia implementation matched all 72 counts exactly. The largest
absolute cosine discrepancy was 1.26e-12. Full pilot rank, positive
denominators and the Julia structural residual checks passed.
