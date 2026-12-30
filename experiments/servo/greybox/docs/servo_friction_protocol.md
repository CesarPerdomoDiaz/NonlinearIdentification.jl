# Proposed registration · a hidden friction curve in a closed position loop

**Draft for review only. No assessment device, random key or assessment output exists in this handoff.** The coordinator owns registration, generation, blinding, unsealing and the research log. Lock this text, [the numerical contract](servo_verifier.md), source and test hashes and the exact Julia/package environment together before any assessment. Keep the four public development signals outside the assessment.

## One question

When only position and applied force are logged, can a compact velocity-weakening term improve both recovery of the unknown friction force and free closed-loop prediction under a new controller, while staying competitive with a flexible force table?

The unit is **one synthetic device with one unknown, fixed, memoryless scalar friction law**. Use 16 independently generated devices. For each device calibrate once from four runs, seal the five models and predict four new matched operating conditions. The controller, sampling period, mass, spring, saturation and observed channel identities are supplied equally. All methods use the same origin after seven samples with q̂₆ = y₆ and q̂₇ = y₇, recorded-force simulation objective and training records. The mechanical prior is deliberate. No hidden velocity, future measurement, friction label, fitted initial state, neural correction, per-device model selection or controller tuning is allowed.

The origin rule was chosen before registration after a development comparison of three initializers. The compact and table trajectory ranking was sensitive to the choice. Never change it by device, controller or measured error.

The three-parameter dry model is the physical comparator. The five-parameter weakening model adds one positive shoulder and its decay scale. The positive and signed eight-height tables are equally informed flexible alternatives. The viscous fit quantifies the cost of a much simpler physical approximation. A negative slope is allowed for a passive force. The physical constraint is nonnegative dissipation, v D(v) ≥ 0. The signed table relaxes that restriction. Report every method, including failed fits and identical solutions.

## Sealed generator, for the coordinator only

This section specifies the proposed design. There is deliberately no assessment generator in the submitted code. After approval, the coordinator privately commits the digest of a fresh 256-bit key **before** generating any device. Use its 64 lowercase hex characters as `key` in the ASCII string `SFR1|key|device|field`. Device is decimal 1 through 16 with no leading zero. For each named field take the top 53 bits of SHA-256 of that complete string in big-endian order and divide by 2⁵³ to obtain U(field). No sequential generator state, extra draws, retries, outcome rejection or key choice by results. Distinct fields and devices model independent draws. Withhold the key, laws, latent states and scored suffixes from the fitter and verifier. Release the calibration and issuance packets only in the order below. This allocation has no relationship to any earlier study.

For each device define the following numbers once. Decimal constants are in SI units.

```text
b = .18 + .24 U(b)           d = .04 + .08 U(d)
c = .19 + .14 U(c)           s = .25 + .40 U(s)
w = .14 + .16 U(w)           z = .030 + .025 U(z)
n = 1.6 + .9 U(n)
D(v) = b v + d |v| v + [c + s / (1 + (|v| / w)^n)] v / hypot(v,z)
```

For calibration the estimator sees only the training packets. The generating function differs from all fitted families, including in its transition around zero and its shoulder decay. Consequently coefficient-by-coefficient comparison of fitted and generating parameters would be misleading. The law itself is an independent scoring target. This population deliberately contains a shoulder. It cannot establish how often such a mechanism occurs, or the feature's false discovery rate in systems without one.

Integrate q′ = v, v′ = u − 8q − D(v) with classical explicit RK4, eight equal substeps per .020 s interval. Use binary64. Each applied force is constant within the interval, even across a zero crossing. Advance through every interval, stopping at sample N. At sample k, t = .020(k−1), as follows.

1. Measure `y = q + .00016 [sin(41t+ψ) + .42 cos(83t−.7ψ)]` metres. The ripple has a known amplitude envelope and unobserved phase. It enters feedback.
2. Unless k = N, set `r = a [sin(ωt+φ) + .42 sin(1.71ωt−.4φ) + .23 sin(.46ωt+.7φ)]` metres.
3. Compute `u = clip(kp (r−y) − kd (y−y_previous)/.020, −7.5, 7.5)` newtons. Set y_previous = y on the very first sample only. The force is measured exactly after saturation. Then integrate.

Use fresh plant states for every run. No carry between trials. Angles are in radians. All four **calibration** runs on each hidden device use gains (22, 1.6), ψ = φ and these fixed designs, the same observation design used in development. Their trajectories depend on the new hidden law. The calibration phases deliberately coincide. The evaluation reference and sensor phases vary separately. No instrumental-variable exogeneity is presumed.

| Run | N | q₁ (m) | v₁ (m/s) | a (m) | ω (rad/s) | φ |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 211 | .035 | .16 | .115 | 2.4 | .28 |
| 2 | 253 | −.08 | −.24 | .185 | 4.0 | 1.30 |
| 3 | 237 | .11 | −.10 | .235 | 5.1 | 2.35 |
| 4 | 281 | −.05 | .32 | .255 | 3.3 | 3.10 |

For each device use **one more** set of draws shared by its four evaluation arms. Here N = 247 (240 future targets, 4.8 s). The symbols U below use new literal field names from the same device.

```text
q₁ = .18 (U(q0) − .5)        v₁ = .60 (U(v0) − .5)
a₀ = .13 + .07 U(amp)         ω = 3.0 + 1.6 U(freq)
φ = 2π U(phase)               ψ = 2π U(sensor)
```

| Arm | kp, kd | Amplitude | Purpose |
|---|---|---|---|
| A | 22, 1.6 | a₀ | New record, original controller |
| B | 31, 2.2 | a₀ | **Primary** controller transfer |
| C | 22, 1.6 | 1.8 a₀ | Excitation shift |
| D | 31, 2.2 | 1.8 a₀ | Joint stress |

These are four correlated runs on the same unit. Changing a gain changes applied force and can change which speeds are visited. The gain contrast therefore includes feedback and excitation consequences. Each arm uses its own observed prefix under its specified controller. Gains remain fixed for the full arm. Larger amplitude need not extend the speed range under clipping. Arm B assesses deployment with a new controller, record and phase assignment. Only a matched contrast such as B−A isolates changing the controller within a device and schedule.

## Order of operations

1. Hash the registration, input generator, coordinator's environment and sealed key commitment. Generate only after registration. Use opaque IDs and a complete external ledger mapping each calibration, model, plan, target and receipt digest to its device and arm. Withhold truth functions, hidden parameters, latent states, scored positions and all post-origin applied forces.
2. Give the fitter only the four calibration records per device. Fit all five methods once using `ServoExchange.calibrate`. Preserve every start, termination reason, objective, selected coefficients, singular values, bound flags and model SHA-256. A method without a valid solution stays failed. Freeze all bundles before exposure to any issuance plans.
3. Give each issuer the planned references and measured origin via the [exchange](servo_verifier.md). Require all four receipts per device with hashes before scoring. Compute the forecasts without later actual commands or sensor readings. A reference at time k first changes position k+1. The control memory is the last raw measured position.
4. The independent verifier first commits its implementation, calibration objectives and independently fitted coefficients without access to the primary coefficients or outcomes. For deterministic arithmetic checks, it then receives the sealed primary coefficients and plan packets, still without primary predictions or targets. Require its predictions and hashes before comparison. Use the same frozen coefficients for the arithmetic comparison. Retain any discrepancy between optimizers as a separate outcome.
5. The coordinator compares the implementations, seals the comparison and releases targets for scoring only after all predictions are frozen. Logged-force replay is a subsequent diagnostic. No substitution of that easier information set for an issued forecast. No expanding the sample, adding dynamics, replacing a failed trial, revising a gate or selecting a controller on the outcomes.

## Primary endpoint and decision

For each device, let F be force RMSE on the 30 fixed speeds .04, .08, …, 1.20 m/s against the sealed D. Give each point equal weight irrespective of trajectory occupancy. Oddness makes the negative grid redundant. Let Q be position RMSE over **all** arm B observations 8:247 versus each issued position (metres). Use the observed position for the primary endpoint. No burn-in change or trimming.

Compute in binary64, without rounding reported summaries first. The per-device signed differences returned by `ServoScores.margins` must all be nonnegative and present. A missing result counts as a failure. One joint success requires all of the following on the same device. Subscripts g, d, t and f mean weakening, dry, passive table and signed table.

- All four methods issue complete arm B trajectories from valid fits. All law evaluations and scores are finite. A missing comparator cannot confer a win.
- Fg ≤ .80 Fd and Fd − Fg ≥ .020 N.
- Qg ≤ .80 Qd and Qd − Qg ≥ .00050 m.
- Qg ≤ min(Qt, Qf) + .00050 m. This is a practical competitiveness condition, with no claim of statistical equivalence or superiority over the tables.

These are prospective engineering choices for this simulated rig. The relative margin requires a material gain. Half a millimetre exceeds twice the .2272 mm peak sensor ripple. The force margin is of the order of the static incremental spring-plus-feedback force for that displacement in arm B, (8+31) × .00050 = .0195 N. It is not a dynamic error bound.

Count successful **devices** out of 16. The only primary criterion is at least 12 joint successes. At a 50% success probability the upper binomial tail is 2517/65536 = .0384064. This is a one-sided test of probability at most one half conditional on the specified device distribution, independent unit assumption and frozen workflow. Report the marginal 95% Wilson interval and exact one-sided tail. The small panel has limited resolution. Do not treat 64 matched arms, 954 calibration targets or individual time steps as independent devices. No early stopping, reclassification of ties or multiple primary searches.

Any disputed input, ordering, arithmetic or blind-integrity check blocks a scientific verdict. Treat a valid, agreed failure code as an observed failure of the relevant method. It does not by itself block the comparison. Record failed fits and divergent trajectories separately even when a numerical gate is blocked. A passing result would support the precise synthetic joint endpoint. It never promotes a method, changes a default, authorizes control action or clears an experiment.

## Mandatory secondary reports

- Record all five methods, statuses and failure indices for every device and arm. For completed runs report position RMSE, signed mean error, peak and nearest-rank 95th absolute error (sorted entry 228 of 240), versus both measured y and latent q. Report applied-force RMSE for the 239 newly predicted commands 8:246, excluding the common known force. Show paired differences B−A and D−C within each device. Report failures in the full denominator before any finite-only summaries.
- Replay the same fitted plant with measured post-origin forces and report the gap to the controller-driven forecast. Show measured and issued saturation fractions. Neither closed-loop trajectory quality nor logged-force simulation alone proves the constitutive law is right.
- Report y₇−q₇ and the error of (y₇−y₆)/h against the true mean velocity (q₇−q₆)/h over the last interval. Report speed support of calibration, the counts of |(yₖ₊₁−yₖ₋₁)/(2h)| for k=7,…,N−1 in left-closed bins cut at the eight support speeds, sensitivity spectra and active bounds. Report absolute errors of force at each grid point and the maximum absolute error on .04, .08, .12, .16 and .20 m/s. Width is unidentified when the shoulder amplitude is zero.
- For extrapolation, define V as the maximum absolute latent speed at all stored calibration sample and RK4 substep **endpoints** for that device. Keep every unit. Report law RMSE at 1.1V, 1.2V, …, 1.5V separately, and the fraction of latent sample velocities on 8:247 outside [−V,V] for each evaluation run. If a trajectory never leaves the observed envelope, its forecast does not demonstrate extrapolation. This rule never affects fitting, the primary grid or the gate.
- Audit discrete energy balance, zero-drive boundedness of the passive laws, and negative dissipated power anywhere on the reporting grids for the signed fit. Report saturation, guard violations and any non-finite arithmetic. Do not infer robust closed-loop stability from these finite tests.

Scope excludes backlash, stiction with memory, drift, unmeasured force, unknown clocks, hidden actuator dynamics, structural mismatch outside the stated family and field performance. No neural or learned residual correction is part of this proposal.
