# Does the heading-rate equation transfer to a different flight?

**A proposal.** Nobody has done this test yet. The sampling plan, decision margins and quality thresholds below are suggestions. Fix and date them before you see any response data from the new flight. A change after inspection makes the analysis exploratory.

The primary question is whether the fixed eight-term nonlinear finite impulse response (NFIR) equation reduces mean cycle RMSE by more than **0.005 rad/s** relative to the speed-scaled ten-lag FIR on a different flight. Both equations receive the realized steering history and measured apparent speed. The result concerns conditional reconstruction on that flight. Operational forecasting, causal steering gains and controller performance require separate studies.

## Freeze the comparison

1. Select one previously unseen launch on a different day from 8 October 2019, using metadata alone. Choose the first chronological qualifying flight in the declared archive or acquisition window. Record the archive version, selection window, UTC launch ID, site, airframe, control unit, bridle, controller and sensor revisions, nominal steering range, depower setting, line length and wind conditions. Require the same 25 m² V3 configuration, nominal 22% depower during traction, compatible steering calibration and equivalent heading and apparent-speed definitions for this direct comparison. Record departures as a separate domain-shift study. A second cut of the same recording is ineligible.
2. Use the first 64 consecutive pumping cycles starting with the first complete traction phase after launch, determined by the independent phase log. Do not select by wind, tracking quality or observed errors. If fewer cycles are available, report a descriptive pilot with its actual count. Never substitute another cycle or flight after viewing results.
3. Before opening the new target channel, run the [development pilot](README.md#run-the-experiment) on the bundled 2019 data only. It fits on cycles 1–40 and checks cycles 41–55. Require the seven reference fits, selected terms and all 105 cycle errors to pass the existing absolute tolerance of `1e-8`. Copy the fitted TOML files, trusted basis definitions, units and ordered supports into an immutable analysis directory. Record SHA-256 digests of the protocol, raw files, conversion code, environment, fitted equations and package revision. Preserve data rights and source credits. Keep the [historical study](RESULTS.md) at offline revision `a416af2` separate. Never reopen its held recordings.
4. Lock the roles below. Apply every equation unchanged. No refitting, rescaling by test statistics, delay optimization, offset removal, support search or selection between model sizes on the new flight.

| Role | Pilot model file | Purpose |
|---|---|---|
| Primary candidate | `models/selected_nfir.toml` | Eight terms including signed quadratic steering |
| Primary comparator | `models/speed_fir10.toml` | Speed and ten speed-scaled steering lags |
| Secondary controls | `models/bilinear8.toml`, `models/fir10.toml` | Equal term budget without signed quadratic steering, then linear memory |
| Secondary dynamics | `models/arx2.toml`, `models/nonlinear_arx2.toml`, `models/persistence.toml` | Compare conditioning on past output with free simulation |

## Signal contract and common mask

| Channel | Definition and audit |
|---|---|
| Clock and IDs | UTC acquisition time in seconds, cycle and segment IDs, source row number, phase and quality flags. Record sensor latency and clock synchronization from hardware specifications or independent calibration. Use a common 10 Hz acquisition grid. |
| Steering | Measured actuator position with the historical sign and calibrated neutral. Divide a signed percentage by 100. Commands and line-length differences require their own calibrated mapping. |
| Apparent speed | Measured pitot airspeed in m/s at the matching sensor location, with documented calibration and time stamp. Ambient wind is a different signal. |
| Heading | Radians, positive clockwise when looking down toward the origin. Project the longitudinal axis into the local tether tangent plane. Cross-check reference axes and sign against independently logged position and attitude using the [geometry convention](data.jl). Retain and report discrepancies. An unresolved frame or sign mismatch makes the comparison inconclusive. |
| Operating state | Log traction phase, turn section and depower percentage separately. Use the flight operator's phase map fixed before scoring. Report the mapping to `pp-ro`, left, right and straight. Keep saturation and gusts in the score when sensors remain valid. |

Apply only calibration offsets fixed before the flight. Preserve native sample times. Reject an unmapped schema, duplicate or reversed time stamps, unverified synchronization or cumulative grid drift. Split on cycle and phase boundaries, invalid required samples and gaps of one or more missing ticks. Within each segment require both each time increment and elapsed time from the first row to agree with the 0.1 s grid to within `1e-5` s. Keep a log of gaps, exclusions and discarded fragments. Do not interpolate, smooth or tune timing from correlations with heading.

Within each uninterrupted valid traction segment calculate the wrapped increment at the end of each interval. For index $k\ge 2$ set $d_k=\psi_k-\psi_{k-1}$ and $y_k=\operatorname{atan2}(\sin d_k,\cos d_k)/0.1$ in rad/s. The first rate is unavailable. Flag increments above $0.9\pi$ in wrapped magnitude. If the sampling assumption of less than half a turn per interval cannot be defended, withhold a transfer conclusion.

Keep segments with at least 31 rows so all horizons are defined. Use a fresh ten-row history for each segment. Score simulation from row 11 and horizon $h$ from row $10+h$ for $h$ in 1, 5, 10 and 20. Require at least 90% of all logged traction ticks in the 64-cycle window to be scored in simulation, counting missing ticks and warm-up against coverage. Require at least one scored segment per cycle. Otherwise report the exclusion ledger and descriptive results only.

## Keep measured inputs distinct from forecasts

For the primary score, supply `simulate` only with the input sequence and a detached ten-row prefix. In a dry run verify that perturbing later output samples leaves simulated values identical. At forecast origin $k-h$, only measurements through that instant are available. The equation for row $k$ needs $v_k$ and steering up to $s_{k-1}$. Even a one-step replay therefore uses a speed measurement unavailable at the origin. For longer horizons it also uses future realized steering. Label every such result **conditional replay**. A forecast study would need separately frozen input forecasts or known schedules and a fresh evaluation.

Store every prediction with its cycle, segment, raw index and validity flag. A nonfinite estimate or magnitude above `1e6` rad/s assigns infinite loss to that entire model–cycle–horizon combination. Record the first bad index and finite prefix. Never clip, restart inside a segment or remove the failed row. A failed primary candidate precludes success. If the primary comparator fails, report its failure and withhold the relative comparison. Secondary failures stay visible without changing the primary pair.

## Primary endpoint and decision

For each cycle pool squared simulation errors over the eligible samples of all its segments, then take one square root. With $R_{m,c}$ denoting that RMSE for model $m$ and cycle $c$, use the equal-cycle mean

$$
\Delta=\frac{1}{64}\sum_{c=1}^{64}(R_{\mathrm{NFIR},c}-R_{\mathrm{FIR},c}).
$$

For complete finite pairs, in chronological order, run the following calculation. The bootstrap draws overlapping, non-circular blocks of consecutive paired differences, concatenating samples to the original length.

```julia
using NonlinearIdentification
@assert length(nfir) == length(fir) == 64
ci = paired_bootstrap(nfir, fir; block=5, draws=10_000, seed=39587, level=0.95)
passes = ci.upper < -0.005 && sum(nfir) / length(nfir) <= 0.20
```

Only claim a practically useful reduction **on this flight** if the data and failure checks pass, the primary 95% upper endpoint is below −0.005 rad/s and candidate mean cycle RMSE is at most 0.20 rad/s. The proposed margin is below half the improvement observed in development. The absolute ceiling guards against an apparently large gain when both equations perform poorly. Neither threshold is an approved engineering tolerance. Report a missed criterion even if the point estimate favors NFIR.

Report the paired point estimate, both interval limits, each model's per-cycle errors, win and tie counts, and the same interval for blocks of 3 and 10 cycles. Show the difference sequence and first-half versus second-half means. Discuss changes with block length, temporal drift or longer dependence as limitations of the interval. Keep the five-cycle result primary. Additional diagnostics include bias, MAE, 95th absolute-error percentile, lag-one residual correlation, integrated circular heading error, operating ranges and errors by turn direction and training-defined speed thirds. Report denominators. These are exploratory checks.

### Why plan 64 cycles?

For planning only, suppose the true decrease is 0.010 rad/s, the minimum useful decrease is 0.005 rad/s, and the paired cycle SD is 0.010 rad/s. A normal approximation with a two-sided 95% interval and 80% power gives $[(1.96+0.84)\times0.010/0.005]^2\approx31.4$ independent pairs. Doubling the rounded 32 pairs allows an illustrative design effect of two. These are assumed planning values. With stronger serial dependence, missing data or nonstationary wind, 64 cycles can provide much less information. This calculation does not establish power for the bootstrap or the joint decision. One launch supplies only one independent flight.

## Evidence to retain

Keep the signed-off protocol, data manifest and permissions, calibration and timing records, exact environment, source revision, fitted-model hashes, raw-to-scored row map, exclusion counts, predicted vectors, all failure logs and bootstrap results together. Have a second reader recompute all cycle RMSEs and the mean difference from exported vectors, agreeing within absolute `1e-10` rad/s for Float64. Record discrepancies before interpreting the study. A subsequent model revision needs a different untouched flight.

The development measurements are from M. Schelbergen et al., TU Delft and [Kitepower B.V.](https://thekitepower.com/), [8 October 2019](https://doi.org/10.4121/19376174), CC BY 4.0. See the [original credit and transformations](ATTRIBUTION.md). Obtain separate permission and attribution for the new recording.
