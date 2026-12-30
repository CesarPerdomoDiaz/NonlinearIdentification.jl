# Hidden actuator · prospective protocol v1

Frozen before the developer checks on 20 December 2026. **No assessment seed, draw, panel or authorization exists here.** Only the two short deterministic development signals may be exercised now. Their results are implementation checks. Any future design change requires a dated amendment before a new draw.

**Amendment A1 · 20 December 2026, 15:04 UTC.** Before running the fixtures or generating any assessment, the coordinator identified the existing resolved optional stack as Julia 1.13.5. Register that runtime and its resolved manifest for the prospective comparison and PEM checks, superseding the proposed 1.10.14 comparison environment. Standard developer checks remain on 1.10.14 and 1.13.5. No change to stimuli, estimators, costs, endpoints or failure accounting.

## Question and independent unit

Does a prespecified saturation term improve free simulation over a linear ARX after the excitation spectrum changes? How does a structured two-state prediction-error fit behave under the same observations? The comparison concerns these three workflows, including their different noise assumptions. It cannot rank toolboxes in general.

A future, separately authorized study would use 20 independent virtual devices. For each device draw independent uniforms `a ∈ [0.64,0.86]`, `c ∈ [0.18,0.48]`, `b ∈ [0.10,0.24]`. Keep these parameters private to the generator. Train once per arm on 386 samples. Check once per arm on 258 new samples from rest. Draw phases independently and uniformly in cycles on [0,1) and independent standard normal disturbances for each channel and time, separately by record and device. Pair the same parameters, commands and disturbances across the saturating and linear arms. The arms are dependent controls, never extra devices.

## Frozen plant and clocks

All signals are dimensionless. One tick is 0.05 s. The actuator state `x` is hidden. Only command `u` and noisy position `y` reach estimators.

```text
x[k+1] = a x[k] + b φ(u[k]) + 0.012 ξ₁[k]
s[k+1] = x[k] + c s[k]      + 0.008 ξ₂[k]
y[k]   = s[k]               + 0.045 ξ₃[k]
```

The main arm uses `φ = tanh`. The control replaces it with identity. Candidate structures and starting values stay unchanged. Both states start at exactly zero at tick 3. Ticks 1 and 2 are padded rest with zero inputs and outputs, outside every fit and score. Noise starts at tick 3. Disturbance column `j` is for tick `j+2`. Process noise enters the next state. No transition follows the final observation.

All commands are issued before each reset. For `j = k−3` use the sum of three sinusoids `Aᵢ sin(2π(fᵢ j/64 + phaseᵢ))` with amplitudes (1.25, 0.90, 0.60). Training uses bins (1, 5, 11) and held excitation uses (2, 7, 15). Complete periods give equal nominal input energy per sample and disjoint command harmonics. The first possible response to command 3 is at tick 5.

## Information, estimators and cost

Every fit uses the same measured targets **3 through N inclusive**. Every score uses precisely that window, including the first two noise-only output targets. Fit before exposing the new measurements. All three methods have the same planned input, known reset, sample period and noise scales. There is no model selection, scaling, latency, hidden history, parameter oracle or holdout tuning.

| Route | Prespecified structure | Training and prediction |
|---|---|---|
| Linear ARX | y₋₁, y₋₂, u₋₂ | One ordinary least-squares solve |
| Package NARX | y₋₁, y₋₂, tanh(u₋₂) | One unregularized package least-squares solve |
| JuliaControl PEM | Two-state cascade with tanh and fixed state-to-sensor coupling | One `nonlinear_pem` call with free (a,c,b), start (0.55,0.25,0.12), fixed zero initial state and supplied process and sensor covariances |

No intercept, extra restarts, regularization or stability projection. Each route has three fitted scalars. The LS fits ignore the noise covariances. The PEM fit receives their true values, an advantage when the structure is correct. Its training record starts at tick 3 with the fixed reset, using the pinned optimizer and filter initialization defaults. Raw LS uses the two padded lags. The common output equation in the noiseless main arm has coefficients `(a+c, −ac, b)`. Sensor noise makes the lagged output regressors endogenous.

Free simulation receives the plan and known reset only. One-step forecasts can use measured outputs through k−1. LS substitutes those measurements. For PEM, compute the prior output from an analytic Kalman recursion for the fitted equations with zero reset covariance, then assimilate y[k]. This scores a specified observer, independently of the optimizer's internal filter. Report both endpoints separately.

Use Julia 1.13.5, one Julia and one BLAS thread, and the coordinator's resolved ControlSystemIdentification, LeastSquaresOptim and StaticArrays environment. Freeze its complete manifest, package revision, executable hashes and runtime context before any draw. Fit each route once, in table order. Limit PEM to 2,500 total transition plus observation callback entries per training target, aggregated over the fit. Reject overrun, missing convergence evidence and nonconvergence. Record attempts, solver, raw design rank, solves, callback counts, available optimizer iterations and evaluation counts, elapsed fit time, allocation bytes and GC time, including failed attempts. Missing counters stay missing. Timing includes preflight and can include compilation. Warm up on the developer fixture only. Equal information and attempt limits do not imply equal computational work.

## Endpoints and failures

The primary result is the number of devices where package free-run RMSE is strictly lower than linear ARX on the main arm. Count a win only with both scores complete. Ties and unavailable pairs contribute zero wins. Report the count out of 20, with no superiority threshold. Report paired wins, ties, losses and incomplete pairs for the other contrasts and the linear control separately. No inference from pooled ticks. Report each device, arm, method and endpoint with target count, finite prefix, RMSE, signed prediction-minus-measurement bias, nearest-rank absolute p95 and first failure. Report the two fitted poles' maximum modulus without deleting unstable fits.

Require three numerical design directions above 1e−10 times the largest singular value of the corresponding output-lag design. For PEM use the saturation-aware design as a support screen only. Keep every failure. A failed fit retains both endpoint rows. Stop a trajectory at its first nonfinite forecast or absolute output above 20. Never clip, restart or score a surviving prefix. Give failed rows infinite RMSE and p95 and missing bias. Missing optional software is `not_run`, never evidence of estimator failure. Missing routes, malformed records or protocol violations block a complete comparison. No replacement draws or reruns after exposure.

## Checks before any future use

Require noiseless recovery and agreement with independent lag elimination, causal perturbation checks, common clocks and masks, correct handling of a linear control, rank failure, budget and nonconvergence tests, and failure retention. The coordinator must verify the optional adapter on the tiny fixtures, including solver metadata, training alignment and convergence semantics. Resolve discrepancies before any prospective draw. The developer fixtures contain no hidden assessment material.

## Amendment A2 · 20 December 2026 · before drawing any devices

The preregistration will name one source commit containing these rules
and one 32-byte seed drawn from the operating system. Commit that identity
before generating any panel record. The original fixture-only restriction
above continues until that registration. The synthetic seed is reproducible.
The generation routine passes only the measured output and planned input
to each estimator. This is procedural separation within one program.
No claim of a secret or independently administered assessment follows.

For device `d` (1–20), hash ASCII `seed/d/label/i` with SHA-256, with
lowercase hex seed and decimal indices without leading zeros. Interpret
the first six bytes big-endian, add 0.5 and divide by 2⁴⁸. Index from
zero. Map `plant` entries 0,1,2 linearly to a,c,b. For stage `train` or
`changed` use `stage-phase` entries 0–2. For noise channel r (1–3) at
tick k, let j = 3(k−3)+r−1. Use `stage-shock` entries 2j and 2j+1 in
`sqrt(-2 log(u)) cos(2πv)`. Use the same keys across paired arms.

Run the developer warmup, write the attempt marker and retain all
subsequent failures. Process devices in increasing order and saturation
before linear. Freeze all 120 fit rows and their SHA-256 before generating
any changed-band record. Each row is keyed by device, arm and method.
Bind scored rows to that same fit. Do not retry after exposure.

The training filter starts with mean zero and covariance Q, as implemented
in the pinned JuliaControl extension. Its 384 unweighted prediction errors
include the first observation. Check the returned Jacobian shape and
recompute the final sum of squares by a separate scalar Kalman filter
to relative 10⁻⁸ or absolute 10⁻¹⁰. Require agreement of the solver's
Boolean and component termination flags. A metadata conflict or unexplained
objective discrepancy blocks interpretation. The independent issue-time
observer starts with zero covariance because the reset is known.
A state overflow is counted at the first lost observable. The callback
that exceeds the cap is counted. Missing methods block a full comparison.
Report elapsed costs descriptively because execution order is fixed.

The independent Python verifier regenerates the data from the published
addressing scheme, refits both lag regressions by SVD, and recomputes
the two PEM paths from the recorded state parameters. It does not repeat
the nonlinear optimization. Require absolute differences ≤ 10⁻⁸ plus
10⁻⁸ times the absolute reference value. Require identical masks,
statuses, first losses and all device decisions, including ties and
incomplete pairs. Retain the full denominators. Unresolved discrepancies
block a verdict. The fixed plan contains 240 endpoint rows and 61,440
forecast slots. Do not select any estimator, threshold or new seed from
these outcomes.
