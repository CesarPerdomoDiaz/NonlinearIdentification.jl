# Independent verifier contract · servo v1

This file is safe to give to the blind fitter with only its authorized training TSVs. It discloses no fitted coefficients, generating friction formula, key, assessment trajectory, outcome or Julia prediction. The independent implementation should use its own solver, stepping code and receipt writer.

## Information boundary

The known plant is a 1 kg stage on an 8 N/m linear spring. The only unknown constitutive function is odd kinetic friction D(v) in newtons. Positions are metres. Forces are applied newtons, measured after saturation. Time step h = .020 s, acceleration from applied force minus spring and friction. Controller gains for an issuance run are given. Velocity, future sensor errors and true states are unavailable. The observed channels have no missing times. Require absolute measured training and prefix positions ≤1.5 m, absolute measured forces ≤7.5 N and each supplied gain in [0,100].

1. **Calibrate.** Receive the SHA-256 of each training packet and its bytes. Fit once per device using every training run. Report all starts, chosen model, training objective, local sensitivity and bound diagnostics. Freeze and hash the independent fit and its implementation before seeing the primary model. Never rank candidates on future outcomes.
2. **Check a fixed model.** After that commitment, receive the primary bundle and its SHA-256, still without the primary predictions or targets. Independently evaluate the objective at every supplied successful parameter vector. This distinguishes solver differences from a recurrence or alignment discrepancy. Keep the separately optimized fit for inspection.
3. **Issue.** After both calibrations are frozen, receive the plan packets. Verify the input digests. Issue every trajectory under the supplied frozen laws. Separately label the independently optimized ones if supplied. Commit receipt digests before comparison with primary receipts. No future measurements or post-origin applied forces enter this step.
4. **Compare and release.** Before any targets, require matching input hashes, method order, all status and failure indices, the number and order of all issued values, position agreement within 1e−9 m and command agreement within 1e−7 N at every sample. At fixed coefficients require record-weighted training loss agreement within 1e−14 m² + 1e−8 times the absolute primary loss. Output bytes may differ across numerical implementations. Hashes identify each implementation’s own commitment. If an optimizer differs, preserve both fits, coefficient differences, force curves, termination diagnostics and losses. A better independent objective by more than 1e−12 m² + 1e−4 times the primary loss or an availability disagreement requires review before unblinding. No replacement model. After receipt comparison the coordinator alone scores the sealed targets and runs offline force replay.

## Common plant recurrence

Use one-based k with y₁…y₇ and u₁…u₇ observed at issuance. At calibration, replay and issuance take q₆ = y₆ and q₇ = y₇. The discrete plant state is this last pair of measured positions. There is no fitted initial state or smoothing per run. Retain the full seven pairs for auditing and the same forecast origin throughout. Initialize the controller memory with y₇.

Let m=1, K=8, α=h/(2m). Given qₖ₋₁, qₖ, uₖ₋₁, uₖ, solve the following scalar implicit step. The first target is q₈.

```text
v− = (qₖ − qₖ₋₁)/h
ū  = (uₖ₋₁ + uₖ)/2
v̄ + α D(v̄) = v− + α (ū − K qₖ)
qₖ₊₁ = qₖ₋₁ + 2h v̄
```

An independent bisection on qₖ₊₁ can use the equivalent equation

```text
m (qₖ₊₁ − 2qₖ + qₖ₋₁)/h² + K qₖ
    + D((qₖ₊₁ − qₖ₋₁)/(2h)) − ū = 0 .
```

Take the entire run as failed if any forecast is nonfinite, has no valid root, or exceeds 1.5 m in absolute value. No output clipping. Exactly ±1.5 m is admissible. Use binary64. For valid inputs the root is unique within the boxes below. In the compact model the negative part of the force derivative has magnitude at most √(2/e) × 1.2/.08. In the signed table the worst falling secant is −4.8/.070 N s/m. Smoothing averages these slopes. In both cases 1 + αD′ remains strictly positive. A fixed-position bracket spanning the guard interval suffices to check admissibility.

- **Training and offline force replay.** For k=7,…,N−1 use the actual measured uₖ. Never feed yₖ back into q after startup. The full record of forces is available only in these modes.
- **Closed-loop issuance.** At j=1 forecast q₈ using the measured pair u₆,u₇. Then use `uₖ = clip(kp (rₖ−qₖ) − kd (qₖ−last)/h, −7.5, 7.5)` for k=8,…,N−1, with last=y₇ at k=8 and last=qₖ₋₁ thereafter. Do not invent future noise. The first new command u₈ first affects q₉. Save the force that preceded each target, including the measured u₇ in the first row.

## Candidate laws and the frozen optimizer choices

All methods receive the same data, oddness, dynamics, units, initialization and objective. For v in m/s put g=tanh(v/.045). All bounds are inclusive. Method order is fixed.

| Name | Force and parameter order | Bounds | Deterministic starts |
|---|---|---|---|
| `viscous` | b v | b ∈ [0,3] | (.8) |
| `dry` | b v + c g + d abs(v) v, order b,c,d | [0,2] × [0,1.5] × [0,.5] | (.45,.35,.08), (.15,.60,.15) |
| `weakening` | dry + s exp(−(v/w)²) g, order b,c,d,s,w | dry bounds × [0,1.2] × [.08,.65] | (.45,.25,.06,.36,.18), (.15,.38,.12,.25,.42) |
| `table` | eight positive-speed support heights | [0,2.4] N per height | both curves below |
| `signed` | same basis with unrestricted sign | [−2.4,2.4] N per height | same two starts |

For both tables, use support speeds (.045,.115,.22,.38,.66,1.05,1.55,2.35). Construct L(v) by linear interpolation from (0,0) through the eight heights, continuing with a constant force above 2.35 and extending oddly for negative v. D(v) is the mean of L over [v−.020,v+.020]. Integrating successive affine intervals is exact. Heights parameterize the unsmoothed interpolant. The smoothed force need not equal a height at its knot. Initialize the heights by evaluating each of these two functions at the eight support speeds.

```text
.35 tanh(v/.045) + .4v
(.32 + .36 exp(−(v/.22)²)) tanh(v/.045) + .23v + .08v²
```

On each training run i of length Nᵢ compute free logged-force position errors versus the measured y on 8:Nᵢ. Minimize the **mean of the run MSEs** with equal weight per run. Equivalently scale each residual by 1/√(R (Nᵢ−7)), R the number of records. A failed trial has infinite objective. No correction of noisy forces by later measurements, no derivatives of the target as labels, no multi-step restarts and no weighting based on fit quality.

The primary implementation calls the package's box-constrained damped Gauss–Newton `fitmap` for each listed start separately. It requests simulation, record weighting, warm-up 7, limit 1.5, single start, 70 iterations, atol 1e−10 and rtol 1e−8. No random starts. Select the least training loss among finite, converged runs, earliest listed on an exact tie. If none converged retain `no_convergence`. Independent optimization need not reproduce a stopping rule. Keep the starts, boxes, objective and all failure records.

For a selected solution, form a Jacobian of the scaled residual vector versus unit-box coordinates. For each parameter j, perturb by ∛eps(Float64) times its box width, clipping at bounds. Divide the residual difference by the actual width of the finite-difference interval and multiply by the parameter box width. Require numerical rank equal to parameter count, with singular values strictly above max(rows,columns) × eps(Float64) × largest singular value. Otherwise retain `singular`. Report all singular values, smallest/largest ratio and parameters within 10⁻⁶ of either bound in unit-box coordinates. This is a local information diagnostic. No covariance or global identifiability claim follows.

## Wire format

Use UTF-8, literal TAB between fields, LF after every row, no BOM, no carriage returns. Numeric fields are finite decimal values preserving a binary64 round trip. Digest means lowercase SHA-256 of the entire byte stream including final LF. Opaque identifiers use 1–48 ASCII letters, digits, underscore or hyphen. The notation below uses spaces to show field boundaries. There are no wildcard or extra channels.

```text
servo-training-v1  index  position_m  applied_N
id                 k      y_k         u_k
```

Runs are contiguous and unique, k starts at 1 for each run. Each final sample uses literal `NA` in place of its unavailable u_N. The four calibration lengths are required to be 211, 253, 237 and 281 in this order. Input padding in a matrix implementation has no physical meaning.

```text
servo-laws-v1  training_digest
method         p1  ...  pJ
```

Exactly five method lines. For a failed method use `method  failed  reason`. No substitution or dropping.

```text
servo-plan-v1  id  kp  kd  H
prefix         k   y_k  u_k
reference      k   r_k
```

Exactly seven prefix rows and H−1 reference rows for k=8,…,7+H−1. H counts targets. There are no future applied forces, hidden positions, measured targets or tail labels.

```text
servo-issue-v1  id  model_digest  plan_digest
status          method  status  first_bad
method          k       q_k     u_(k-1)
```

One status row followed by H rows for k=8,…,7+H for each of the five methods. On success use `ok` and 0. For `diverged` use the one-based forecast index of the first invalid target. For `singular` and `no_convergence` use 1. Write `NA` for both numeric result fields throughout a failed method's trajectory. No partial score. Report any malformed input or exception to the coordinator as a blocked comparison.
