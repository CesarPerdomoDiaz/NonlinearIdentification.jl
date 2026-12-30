# Closed-loop evidence from the registered synthetic records

Evidence: **synthetic evidence**. Simulated feedback loops with known plants, noise and assignment laws. No physical equipment.

## Decision for an engineer

Evidence: **synthetic evidence**. The rates below come from simulated panels.

**With 6,000 samples per panel and holds of 12 or 15 samples, keep the slow actuator unsupported for detecting the original +0.2 quadratic departure.** In the paired ablation its best detection count was 126/512 (24.61%, marginal 95% Wilson interval 21.08–28.52%). A later design with 36,000 samples, holds of 60 or 75 and 199 reassignments does detect it in simulation, see [the slow actuator results](slow_actuator_results.md). A pole of 0.99 stays unsupported there. Even a well-aligned predictor can have very little perturbation energy. For fast actuation with a deliberately held reference, the fixed-vector test met the empirical gates in specific cells. Its sensitivity depended on the noise model and the transition weights. At fixed sample cost, the original filter-only design missed the 80% target in every matched arm.

**Replay result.** All 645 reported rejection counts matched. The interval audit covered every row, and all 324 paired rows passed their checks. They reuse the original observations within each simulation, with no new assessment, field data or power. A fixed-vector rejection can reflect a wrong structural equation, a bad log or a broken assignment law. It does not by itself identify a coefficient or diagnose which assumption failed.

[All marginal counts and intervals](closed_loop_rates.csv) and [paired differences](closed_loop_pairs.csv) accompany this note. Each row has a seed and cell. Percentages use whole records or whole four-window panels. Rows across cells, methods and arms are paired, often nearly identical. Never add their denominators. The first four controls use **+0.1 in the linear input coefficient**. The principal studies use **+0.2 in the quadratic coefficient**.

## What needed replay

Evidence: **numerically verified**. Julia and NumPy recompute the same spent panels.

Native Julia and an independent NumPy path cover saturation, the pilot-matched effect and randomized dwell. The later studies of equal budget, misspecification and exogeneity were checked in NumPy too. Earlier work often had a Julia and a JavaScript implementation. All paths use the same spent draws.

| Spent seed and sample | Fixed comparison and registration | Julia evidence | NumPy evidence | Rates |
|---|---|---|---|---:|
| 20270105, 512 | Gaussian sensor oracle, SD 1 or .01, clip 4 or 1, corrupted log, `51089bd` | Full count and fit error check added | `feedback_noise_oracle.py` | 20 |
| 20270106, 512 | Current versus next error in the log, assumed AR coefficient .7/.8/.9, `6ccb146` | Timing check added | `feedback_noise_timing.py` | 9 |
| 20270107, 512 | Whole-reference randomization versus whitening, `273abc4` | Full paired check added | `feedback_reference_test.py` | 12 |
| 20270108, 512 | Global versus within-block rotations under scale changes, `71576fa` | Existing `FeedbackAssignment.study` checked at 512 | `feedback_blocks.py` | 12 |
| 20270120, 512 | Raw and clipped squares with/without an intercept, `4ef5ae6` | Full count and contrast check added | `feedback_saturation.py` | 48 |
| 20270121, 512 | Five symmetric combinations, `f76f7a6` | Full check added | `feedback_aggregate.py` | 40 |
| 20270122, 512 | Applied versus requested input, actuator poles 0 and .75, `00f9e89` | Existing `FeedbackSaturation.study` checked at 512 for both poles | `feedback_memory.py` | 64 |
| 20270123, 64 → 20270124, 512 | Pooled RMS pilot for 0 versus .75, `2e5cd0c` | Earlier full `dwell_control.jl` | `feedback_effect_size.py` | 40 |
| 20270125, 512 | Assignment dwell 1, 3 or 12/15, `ff06716` | Earlier full `dwell_control.jl` | `feedback_dwell.py` | 48 |
| 20270126, 512 | Equal samples and .75 filter, `d034f12` | Earlier `FeedbackBudget.validate` | Added | 16 |
| 20270127, 512 | .98 plant with .98 or .75 filter, `2677fa5` | Earlier `FeedbackBudget.validate_slow` | Added | 32 |
| 20270128, 128 → 20270129, 512 | Paired .75/.98 RMS pilot, `7ec7f25` | Earlier `feedback_pilot.jl` | Added | 64 |
| 20270130, 128 → 20270131, 512 | Frozen projection and direct path, `1a65bad` | Earlier `weighted_pilot.jl` | Added | 72 |
| Same 128 → 20270201, 512 | Sign and weights, `cf21752` | `weighted_ablation.jl` replay at `269c419` | Added | 128 |
| Same 128 → 20270202, 256 | Variance boundary in cells 5 and 7, `06db706` | Earlier `sensor_boundary.jl --replay` | Added | 20 |
| Same 128 → 20270211, 256 | Assignment-dependent shocks in cell 7, `319cecf` | Logged Julia run and second implementation | Added | 20 |

The original `feedback_assignment_test.jl` checks first-32 controls. `feedback_saturation_test.jl` covers 320 rank rows across ten settings, including only pole .75 for the memory fixture. The full study functions existed, but fixture agreement alone left the published totals unverified. The full checks used the package's existing Julia design matrices, SVD, whitening, `fitiv` and thin QR. The fit and rank thresholds stayed fixed. The two `dwell_control.jl` matrices already had an 88-count native Julia verification (Linux, Julia 1.10.14). Only their NumPy side was run again, and the full native four-window runs were taken from the record. Windows package smoke, full test, integration and timing runs were outside this audit.

The supporting records are `docs/src/feedback_studies.md`, `docs/dwell_control.md`, `docs/feedback_budget.md`, `docs/feedback_pilot.md`, `docs/weighted_pilot.md`, the closed-loop section of `docs/paired_studies.md`, `docs/sensor_boundary.md` and the assignment protocol, results and independent replay notes. Short commit IDs name versions from before this repository began. This inventory covers the fixed-vector track criteria. Nuisance-set inversion, long-record compression and the separate latency-selection and instrument-search studies of 20270109–19 are outside these count totals.

## Reconstructing the null

Evidence: **implemented**. The rules that both programs follow.

Write the measured output as y = x + e. The requested command is clip(r − .55 y), the actuator is u[t] = p u[t−1] + (1−p) command[t], and x[t+1] = .65 x[t] + .7 u[t] + .08 u[t]². Start the plant and actuator at zero. Start latent AR(.8) sensor noise at its stationary SD .4, with later innovation SD .24. Apply any scheduled amplitude after this recursion. Every main candidate uses the measured applied u. At truth its structural residual is e[t+1] − .65 e[t]. At the original alternative subtract .2 u[t]². The request substitution deliberately changes this equation. The shifted candidate changes the residual, never the simulated plant.

- **Early reference controls.** Use 1,500 samples and 1,497 transitions. For clean logs the Gaussian oracle whitens both the five instruments and residuals with the initial transient accounted for. The critical value is 11.0704976935. The white comparator scales by marginal variance only. The randomization statistic projects on r[t], r[t−1], r[t−2], r[t]² and 1. Shift the full reference by 75j when exchangeable. With five scheduled blocks of 300, shift by 15j inside every block and then rebuild lagged columns. Keep actual responses and inputs fixed.
- **Saturation to dwell.** The high block contains 300 samples followed by four low blocks at .1 amplitude. Shared means the sensor also follows this schedule. Stationary means only the reference changes scale. The full sample count per record stays 1,500. Choose the lag with the largest absolute centered correlation in 0,3,…,21 from the first 60 assignments and commands. The first usable one-based origin is 84, the last is 1499. Rotate the 240 high suffix samples by 12j and the four 300-sample low blocks by 15j. Keep the 60-sample pilot unchanged. Holds divide these widths, so rotations permute complete experimental units. Rebuild each assignment-only filter from the prefix through all five blocks. No sensor or command enters that filter.
- **Equal cost.** Four windows give 6,000 acquired samples and 5,664 scored transitions per panel, in both arms. One lag from window one for the budget and matching studies, no fitted lag for the projection studies. Condition on all four assignment prefixes, never on later feedback commands. Use the same j in every block and window. The reset arm restarts the plant, actuator, assignment filter and latent sensor at each window. The continuous arm carries all states through unscored times, including the last command. Equal sample counts say nothing about field reset time.
- **Scores.** For each candidate hold the residual and its weights fixed across assignments. Block weights use inverse mean square in target blocks of 216,300,300,300,300 with floor 10⁻⁴ of the window mean square. All-zero windows get unit weights. Pool the moment and norm before squaring. K uses inverse marginal transition variance, incorporating both sensor scales across a change. K does not whiten time dependence. For the directional score use −Σ(w z E)/√Σ(w z²). Q squares this pooled quantity. Freeze the assignment predictor on the separate development pilot by weighted least squares on an intercept, the squared filtered clipped assignment and squared noiseless nominal-loop actuator. M applies the frozen faster model to the slower plant history.
- **Inference.** The identity must be the unique largest of 20 finite scores. Ties count against rejection. This requires invariance of the full assigned suffix under the specified group conditional on the prefix and null disturbance. Correlated disturbances are allowed under that assumption. Estimates, trial exclusions or delay choices informed by the scored responses can break it. Maximizing over a fixed delay set is defensible for a fixed-vector test only if the entire search is repeated for each assignment. It cannot locate the delay or restore exogeneity.

Marginal 95% Wilson intervals use the normal .975 quantile. The registered gates apply to observed fractions, **2–8% null and at least 80% detection**, separately where prespecified. At 512 the inclusive count screens are 11–40 and ≥410. At 256 they are 6–20 and ≥205. A passing point estimate can have an interval extending past a limit. No adjustment for multiplicity or repeated pilot uncertainty. For n paired decisions, g gains and l losses, the change is (g−l)/n and its SE is √(((g+l)/n−change²)/(n−1)). A zero observed SE from no discordances cannot show equivalence.

## Findings that change practice

### 1. Check what the log actually records

Evidence: **synthetic evidence**. 512 simulated records per setting.

In the controls below each count has denominator 512. The linear coefficient departure is +0.1. The oracle assumes Gaussian stationary noise with the correct correlation and perfect alignment.

| Case and seed | Truth | Departure | Reading |
|---|---:|---:|---|
| Strong SD 1, limit 1, whitening, 20270105 | 23 | 512 | Median coefficient errors were .04812 for LS and .02131 for IV. |
| Weak SD .01, same limit and whitening, 20270105 | 23 | 24 | Every fit had full rank. Median errors were .57126 and .89017. |
| Weak SD .01, randomization, 20270107 | 20 | 25 | Detection 4.88% [3.33, 7.11]. Nonrejection has little evidential value. |
| Strong contaminated reference, randomization, 20270107 | 510 | 512 | The logged reference includes twice the current sensor error. The physical commands are unchanged. |
| Both scales scheduled, global shifts, 20270108 | 185 | 511 | This group moves high-scale samples into low-scale slots. |
| Same panels, within-block shifts, 20270108 | 21 | 490 | Null 4.10% [2.70, 6.19], detection 95.70% [93.58, 97.15]. |

The timing study at 20270106 needs no changed plant coefficient. At the correct assumed correlation .8 the clean, current-error and next-error log variants rejected 34, 43 and 512 times at truth. On clean logs alone, assuming .9 gave 145 rejections. Neither acceptable size on one diagnostic nor full first-stage rank establishes instrument validity.

### 2. Separate saturation, actuator memory and a changed alternative

Evidence: **synthetic evidence**. 512 simulated records per setting.

At seed 20270120 with strong shared excitation, raw, clip 1 and clip .5 squares without intercept detected 273, 391 and 456 times. With stationary noise they detected 415, 482 and 425 times. The true actuator clip was always 1. Selecting the apparent best clip after seeing the results has no identification justification. The 20270121 standardized maximum reached 452 and 483 under strong excitation. Both low-amplitude settings missed 80% across all prespecified statistics in both studies.

At seed 20270122 the memoryless command equals the applied input. For pole .75, substituting the request for the measured input gave **71 and 86** rejections at the physical coefficients using clip 1, against **26 and 30** using the applied input. The first pair diagnoses a different structural equation. Even the filtered assignment detected only **37 and 54** departures on the correctly measured path. Shared noise is listed first throughout.

| One-window control | Shared truth / detected | Stationary truth / detected | Interpretation |
|---|---:|---:|---|
| 20270124, pole .75, filtered, +.2 | 23 / 35 | 27 / 58 | Original alternative |
| Same observations, RMS-matched departure | 23 / 392 | 27 / 466 | Larger departures ≈1.387 and 1.262 |
| 20270125, dwell 1, filtered, +.2 | 28 / 33 | 23 / 54 | Independent suffix assignments |
| Same panels, dwell 3 | 29 / 62 | 28 / 94 | Change +5.66 and +7.81 points |
| Same panels, dwell 12/15 | 27 / 101 | 22 / 134 | Change +13.28 and +15.63 points |

The first independent pilot multipliers were 6.93483 and 6.31186. The achieved RMS ratios were 1.01088 and 1.00905. Filtered detection after rescaling was 76.56% [72.70, 80.03] and 91.02% [88.22, 93.20]. Neither qualifies the original coefficient. In the dwell trial, moving from 1 to 12/15 raised the applied perturbation RMS from .00756 to .02383 and from .00847 to .02420, while reducing saturation and the number of independent draws. All 24 null screens passed. The best detection across all four methods was 141/512 [23.85%, 31.56%]. No optimal dwell duration follows.

### 3. Equal acquired samples and actual state histories

Evidence: **synthetic evidence**. 512 simulated panels of four windows per cell.

Cells 1/2 use independent draws with shared noise, 3/4 independent with stationary noise, 5/6 long holds with shared noise, 7/8 long holds with stationary noise. Odd cells reset, even cells continue. Entries below are truth and +.2 counts per 512, in reset then continuous order. F means .75 plant and filter, S means .98 for both, M means .98 plant with the faster filter.

| Cells | F, 20270126 | S, 20270127 | M, same slow histories |
|---|---|---|---|
| 1/2 | 25,53 / 25,53 | 28,29 / 28,29 | 26,26 / 26,26 |
| 3/4 | 28,131 / 28,131 | 23,24 / 23,25 | 21,22 / 21,22 |
| 5/6 | 27,175 / 27,175 | 32,67 / 32,67 | 26,21 / 26,21 |
| 7/8 | 30,371 / 30,371 | 29,40 / 28,40 | 28,27 / 28,27 |

The fast maximum was 72.46% [68.44, 76.15]. The matched slow maximum was 13.09% [10.44, 16.28]. All matched empirical null fractions passed. The fast 30/512 null interval reaches 8.24%. There was one continuous-only slow detection in cells 3/4 (reset minus continuous −1/512, paired SE 1/512), and one reset-only slow null rejection in cells 7/8. All other paired decisions agreed. These comparisons are paired **within** a seed.

Across the three interior window boundaries per panel, the fast applied-input RMS difference between arms fell from .047907–.098233 at window sample 1 to about 6 × 10⁻¹⁰ at sample 84, the first scored origin. The slow differences at 84 were .000957–.002704. Carrying states correctly matters even when the scoring mask discards most of the initialization contrast. The design has limited leverage to separate resets from continuity.

The second pilot calibrates **.75 versus .98**, separately for eight cells. At 20270129 the original paired maxima were 375/512 for F [69.24%, 76.89%] and 55/512 for S [8.35%, 13.72%]. The frozen multipliers 5.40858–14.30608 achieved S*/F RMS ratios .99815–1.03161. In cell 5 the rescaled slow test detected 359 versus 123 for the mismatched filter, with 326 discordances. The change was +46.09 points (SE 2.88). RMS matching changed the coefficient and left the waveform and noise alignment unequal. None of the matched original alternatives qualified.

### 4. Direction, weights and exogeneity

Evidence: **synthetic evidence**. 256 or 512 simulated panels of four windows per cell.

- **Weighted projection, 20270131.** At the original departure the fast held cases reached 486/512 [92.66%, 96.51%] and 467/512 [88.44%, 93.37%] for both histories. All independent-draw and slow cases failed. In cell 5 the matched slow weighted cosine was .97559 and detection was 120/512. The mismatched predictor gave 35. A direct unmodeled path added to the true residual gave 85/512 [13.63%, 20.07%] false rejections in the fast held cases. This is a deliberately invalid residual experiment.
- **Ablation, 20270201.** All 64 empirical null screens passed. Only 12/64 detection screens passed, all fast held. SK and QK detected 484/512 in the fast shared held arms. Changing just the scoring weight from K to candidate block R reduced signed detections to 278/512 (−40.23 points, paired SE 2.31). With stationary noise the same change was +.20 points (SE .34). Reset and continuous detection decisions differed only once for each of SK and QK in the slow stationary held pair. Do not attribute the earlier gain exclusively to squaring or direction.
- **Sensor boundary, 20270202.** In fast held reset cell 5 the signed K/R/B/C/BC detections were 249/141/248/145/249 out of 256. B assigns the single 299→300 transition (zero based) to the preceding weight. C omits it only from the following scale estimate, without deleting a score. B−R gained 108 and lost one (41.80 points, SE 3.14). C−R gained four. The stationary cell gave 241/256 for every method. At the transition the true marginal variance is .05256 versus .000612 for a typical low-scale transition. Boundary placement matters even when almost all weights look reasonable. An unknown boundary needs external timing evidence or a separate prespecified study.
- **Dependence, 20270211.** On fast stationary held resets, the innovation at dwell start +6 inherits a sign based on comparing the magnitudes of the first and unused second raw assignments. The marginal sensor law can stay unchanged. Let X be the standardized held level and U the structural residual divided by .4 at start +5. Symmetry gives E[XU]=0. For direction λ=−1 or +1 the expected negative moment −E[(X²−1)U] is −.6λ(2/π)^(3/2), approximately ±.30477. Square **after pooling** the 392 aligned products. The squared statistic D² detected both directions 256/256 [98.52%, 100%]. The one-sided D detected 256 and 0, the squared linear moment 5 and 7, and the centered squared-residual product H² only 10 and 18. The full signed projection S rejected 83 and 1. Clean S and Q detected 231/256 [85.98%, 93.30%] at +.2. The targeted result depends on knowing the phase and form of the violation. Passing a placebo check never certifies a logged reference.

## A usable decision sequence

1. **Establish assignment before fitting.** Obtain the actual randomized reference, independent assignment units, the logged request and the applied actuator. Check clocks, latency, limits, controller switches, warm-up, sample losses, reset states and the high/low schedule. Record which channel was available at prediction time. If reference changes depend on disturbances, overrides or unrecorded commands, withhold a randomization or causal claim unless a defensible assignment law is supplied.
2. **Freeze the actionable departure.** Pick the physical coefficient, units, direction, dwell, state history, lag rule, weights and held controllers before seeing evaluation outcomes. Report perturbation RMS and saturation separately. Matching RMS on an independent pilot is diagnostic only. Never increase the coefficient and count the improvement toward the original sensitivity target.
3. **Check identification and utility separately.** Fit least squares and `fitiv` on identical training rows with the measured input. Use `design_report` for excitation and scaling. Check the effective first-stage span and the weakest normalized projection of model regressors onto assigned instruments, alongside sensitivity to a deliberately irrelevant or invalid instrument. A numerical rank check alone cannot measure usable strength. Keep whole controllers or runs outside tuning. Compare one-step predictions and repeated simulation at common origins with identical initial histories and report failures, bias and tail errors separately.
4. **Use the registered group and falsification checks.** Recompute assignment-only features throughout every rotated history. Fix candidate residuals before rotation. Report all applicable null and power screens, failed ranks, paired contrasts and marginal intervals. A designed positive control with an even reference term complements a linear check when magnitude-dependent errors are plausible. The phase must come from the design, independent calibration or a separately registered search. Observational references and unknown actuator/sensor histories remain unqualified.

There is no recommendation to change a physical controller, impose the simulated dwell, use oracle weights in the field or rely on a passing synthetic cell as evidence of equipment performance.

## Numerical handoff and reproduction

Evidence: **numerically verified**. Two programs in different languages agree on every count.

**Implemented and checked.** 205 full-panel counts in the added native checks (53 reference controls, 152 saturation/aggregation/memory), 88 effect and dwell counts compared to the existing native tables, and 352 new NumPy comparisons against the later full native results. That is **645 marginal rows**, including controls and repeated identical paths. All counts matched. The interval calculation inverts the score inequality and checks both endpoints against SciPy's Wilson implementation. Printed intervals are compared at the precision given by the source tables. Only the 20270108 blocked methods and the designated original alternatives and valid nulls of the later studies receive a gate label in the CSV.

There are **324 paired rows**, including the zero differences to each method's own baseline. For the original one-window logs, integer discordance is recoverable from the reported change and SE. The audit checks integer feasibility, reconstructs the rounded values and compares to native results where present. For the four-window studies the audit counts gains and losses directly from aligned Boolean decisions. The new comparison does not imply per-panel rank identity across all languages when only a published total was available.

- The production NumPy path uses the original NumPy SplitMix64/Box–Muller draws and 60-sample pilot correlation. It independently implements the rotations, scored rows, nonlinear dynamics, SciPy linear filters, pooled least squares, weights and scores. The four-window projection uses a tall weighted least-squares solve. All 16 pilot designs had rank three. Across 24 weighted cosines the maximum difference from the full-precision scalar Node reconstruction was 8.81 × 10⁻¹³ or less (registered tolerance 10⁻⁸). The stored scalar reference is `test/weighted_cosines.txt`.
- Separate direct recursion on the first panels of 20270126, 20270127 and 20270129 checked 320, 640 and 1,280 scalar scores. Maximum absolute differences were 2.60 × 10⁻¹³, 6.68 × 10⁻¹³ and 4.55 × 10⁻¹³ or less, respectively. All 112 decisions agreed. These comparisons use absolute tolerance 10⁻⁹ plus relative tolerance 10⁻¹⁰. For the later studies this audit adds independent totals, interval and paired checks to the prior scalar audits. The earlier JS–Julia check of all 102,400 dependence scores remains the full score-level comparison.
- Counts and effect estimates here are conditional on fixed pilots and synthetic assignment laws. The sensitivity claims stop at the documented cells. Physical log validity, unknown actuator dynamics, other disturbance phases and real reset costs are unresolved.

## Independent replay

Evidence: **implemented**. Commands that repeat the comparison on the spent panels.

Run from the root of a clean working copy. These programs only reconstruct
already spent panels. The Windows replay used Julia 1.13.5, Python 3.13.5,
NumPy 2.4.6, SciPy 1.17.1 and Node 24.16.0. Use the same software when
comparing last digits. Point `$py` and `$julia` at the local executables
if they are outside PATH. No network or new seed is needed.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:JULIA_NUM_THREADS = $env:JULIA_NUM_PRECOMPILE_TASKS = '1'
$env:JULIA_LOAD_PATH = '@;@stdlib'
$env:JULIA_PKG_OFFLINE = 'true'
$py = (Get-Command python.exe).Source
$julia = (Get-Command julia.exe).Source
& $py -B examples/replay_originals.py
& $py -B examples/replay_originals.py --reference
& $julia --startup-file=no --project=. -O1 test/actuator_replay.jl
& $julia --startup-file=no --project=. -O1 examples/actuator_replay.jl --replay
& $julia --startup-file=no --project=. -O1 test/reference_replay.jl --replay
& $py -B test/closed_loop_numpy.py -v
& $py -B examples/replay_closed_loop.py --replay
& $py -B test/budget_scores.py --replay
& $py -B test/audit_closed_loop.py
```

Check each exit code. The scripts use `outputs/closed_loop/` for local
summary tables and paired decisions. Start with an unused output path.
The final audit checks the two tracked tables without writing to them.
Labels, counts and decisions must match literally. Only derived
percentages, intervals and standard errors are allowed to differ by
at most 1e-12 percentage points from the stored tables. All original
comparisons keep their own tolerances.

To inspect the scalar cosine fixture independently, run
`node --v8-pool-size=1 --single-threaded examples/weighted_pilot_reference.js`.
Its 24 lines give cell, arm, three counts and the cosine. The short Julia
and Python tests can run alone. Keep the long replays opt-in.
