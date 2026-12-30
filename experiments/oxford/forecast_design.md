# A cell voltage forecast on the logger clock

**Numerical protocol. The separate gate controls all data access.** This refines the
[original registration](README.md) using only the file ID1_1 schema,
time vector and discharge convention documented at `99bd5ec`.
No outcome comparison has been made. Check the [gate](../oxford_gate.toml)
before any inspection. No later stage inherits permission from an earlier
one.

## Estimand

For each logger decision time, predict the latest displayed terminal
voltage one second later. The secondary lead is 0.2 s. Define the display
as the last sample acquired at or before that tick. This is a forecast of
a sampled record. It is not the voltage at a precise physical instant.
Treat acquisition time as availability on this logger. Real sensor delay,
filter phase and communications delay are unknown. No claim about
online delivery on a vehicle follows.

The first two cell IDs supply all ten training drives. ID3–5 supply
15 untouched test records. Preserve each repetition and all failures.
The published schedule repeats, so the baseline suite must include a
training trajectory as well as dynamical models. Do not select or align
a trajectory using the test response.

## Eligibility before fitting

Use only the 25 registered MATLAB files. Independently parse `data.time`
(seconds), `current` (A into the cell), `voltage` (V), and `step_index`.
No power, state-of-charge, temperature, calibration parameters, future
commands or step information may enter a model. Require equal-length real
column vectors, finite strictly increasing times starting at zero within
1 µs, no interval longer than 0.2 s, and exactly one transition from 16
to 17. Require a transition between 45 and 65 s and a step 17 span
of 29–31 s, consistent with the published nominal pulse duration.
Require finite currents with magnitude at most 120 A and all pulse
currents within 2 A of −68 A. The 120 A bound is a file consistency
check derived from the two 60 A cycler channels. It is no operating
recommendation. Require finite admitted voltages in (0, 6) V as a broad
unit check. Localize failures by record and rule only. Do not repair
timing, substitute trials or silently drop blocks.

Discard all training pulse voltages before any numeric check, export,
fit or profile construction. The pulse boundary is a label for exclusion
and stratified evaluation. The drive may itself contain brief intervals
near −68 A. The change concerns sustained duration, not necessarily
instantaneous input range.

## Decision times and common targets

Use ticks `j/5` seconds for integer `j≥1` through the last recorded time
in each run. For training stop at the last tick strictly before step 17.
Use native Float64 ordering, without nearest-neighbor look-ahead. For
each tick select the latest sample at or before the tick and reject an
age greater than 0.2 s. Save the selected source indices privately.
Cross-check `align_input` against binary search. Report age extrema and
the actual range of acquisition-time separations at each nominal lead.

Number ticks from 1. For both leads `h∈{1,5}` use targets `k=11:N`
and origins `o=k-h`. This gives five prior ticks even at the earliest
one-second origin. Reset at each run. Partition scores into drive
(target before pulse), transition (origin before pulse and target in
pulse), and sustained pulse (origin and target in pulse). Use the actual
recorded step of the selected source. Also report the entire pulse,
including transition, and the complete trajectory. Never use a later
pulse sample to initialize a prediction issued before it.

## Fixed contenders

- **Hold** predicts `y[o]`.
- **Secant** predicts `y[o]+h*(y[o]-y[o-5])/5`.
- **Profile** adds to `y[o]` the equal-weight mean training change
  `y[k]-y[o]` at the same tick pair. Beyond the common training drive
  clamp each profile index to the minimum training length. The change
  then becomes zero after both indices exceed the common support.
  No test-time phase fitting.
- **Affine** regresses `y[k]` on a constant, `y[o]`, `y[o-1]`, `y[o-5]`,
  `i[o]`, `i[o-1]` and `i[o-5]`.
- **Quadratic** adds `i[o]^2`, `i[o]*y[o]` and `i[o]*i[o-1]`. These
  test immediate curvature, voltage-dependent response and interaction
  with recent load. They do not identify electrochemical mechanisms.

Fit the two lag models by unpenalized pooled least squares separately
for each lead, using all available training origins from 6 to `N-h`.
Require full numerical rank. Use `fitdirect` in Julia and an independently
constructed SVD regression in Python. No fitting, tuning or scaling on
test rows. Reuse the one-step laws for a separate conditional simulation
starting from the first six measured voltages, feeding back simulated
values thereafter with recorded currents. Compare with a constant at
sample 6 and with the training profile anchored at sample 6. Score
samples 11 onward. Report the first prediction outside (0,6) V or
nonfinite, stop that trajectory and assign infinite aggregate loss.
Never feed in a new measured voltage after a simulation failure.

## Decision and replay

Primary comparison is **all pulse targets including transition, h=5**.
For each held cell pool squared errors over its five repetitions before
taking the root. Require the registered strict RMSE improvement and no
higher p99 versus every comparator on each of the three held cells,
and no missed forecasts. Preserve ties as no strict win. Separately
report RMSE, signed bias (prediction minus measurement), type-7 p99 of
absolute error, counts, failures and extrema by run, phase and origin
offset `(o-6) mod h` as well as pooled. Empty strata are explicit.
A rolling value outside the open interval (0,6) V or a nonfinite
value is a missed forecast at that target. Any such miss by any
rolling method at either lead, including on the drive, vetoes a
positive conclusion. Count each method, lead and target once, using
the unsplit trajectory. Do not count overlapping strata twice.

The free replay does not determine the forecast decision. Its lead
code 0 indicates simulation from tick 6. Only for stratification,
use the edge from k−1 to k to separate the first pulse tick from
subsequent ones. The secant baseline applies only to rolling forecasts.
For either analysis, “sustained” means the origin is in the pulse.
Five more ticks are necessary for the oldest measured lag to be in
the pulse. Keep the first invalid attempt and its cause, then mask
all later requests. A failure at ticks 7–10 leaves no valid scored
values. Empty strata carry no estimate. An invalid or stopped target
makes RMSE, p99 and maximum absolute error infinite in every containing
stratum. Signed bias is then undefined. Report finite-subset extrema
separately for diagnosis.

### Development checks and freeze

Cross-check development forecasts by fitting on one training cell
and predicting the other, then reversing the roles. Use drive-only
ticks throughout. These ten traces test agreement and do not enter
selection. Fit the final model on all ten drives. Require the exact
same rank and coefficient-wise agreement within 1e-8 absolute plus
1e-8 relative, profile within 1e-12 V. Require byte-identical frozen
parameters on refitting each path in its pinned environment.
The first field of each saved trace is the lead, followed by method,
stop tick (zero if absent), cause and predictions for ticks 11 onward.
The Julia replay can compute a longer internal trajectory. Discard
everything after the first invalid attempt before any scoring.

The independent decoder never interprets the training pulse voltage
bytes as numbers. SciPy loads the struct in memory, then excludes that
suffix before voltage checks or export. Both verify the complete input
and clock. Admission is retrospective. No model uses the step label.

Before unsealing, require fabricated and development agreement on all
source indices, ranks, partitions, counts, failures and decisions.
Require absolute agreement within 1e-8 V on every finite forecast and
score, and 1e-6 V on recursive simulation and derived scores, allowing
accumulation across hundreds of iterations. Both limits are far smaller
than the published voltage precision. Disagreement blocks a claim.
Do not alter limits after exposure. Freeze both programs and development
results before a single held run. Repeated records on one cell are
dependent. Report cell-specific results without population intervals.
