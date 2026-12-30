# Actuator memory and conditional reference tests

Reproduce the two frozen comparisons with
`julia --project=. examples/dwell_control.jl`. This uses synthetic records
only. Linux package tests on Julia 1.11 and later also run the replay.
The shorter tests on every platform check the pilot multipliers, scalar
weighted projections, ties, group preservation and unique orbit maxima.

Evidence: **implemented**. Package tests check the scoring and replay the synthetic records. This page reports no rejection rates.

The matched study uses 64 independent pilot records per sensor schedule
(seed 20270123), then 512 fresh records (20270124). The rows show truth
and a +0.2 departure for memoryless actuation, then truth, +0.2 and the
RMS-matched departure at pole 0.75. The last row changes the alternative.
It cannot establish sensitivity at +0.2. The dwell study uses another
512 records per sensor schedule (20270125), paired across dwell widths.
Its slices are independent assignments, three-sample holds and 12/15
sample holds. Rows are truth and +0.2. In both tables columns denote
clip 1, clip 0.5, filtered, and the standardized maximum over clip 1
and filtered. Counts must reproduce the NumPy reference even where
detection is weak. These are fixed-vector diagnostics conditional on
a known assignment mechanism.

## Frozen next experiment — resets at equal acquisition cost

Evidence: **unresolved**. A design fixed before simulation. The [budget study](feedback_budget.md) reports the outcome.

Before simulating outcomes, fix the following design.

* Use 512 paired panels per sensor schedule with seed 20270126. Each
  arm acquires four windows of 1500 samples, retaining targets 85:1500
  of each window. Keep the existing high/low schedule, truth, clipping,
  pole 0.75, and the original +0.2 shift. Evaluate both independent
  assignments and full-step holds. No tuning on these panels.
* Feed identical independent reference draws and sensor innovations
  to both arms. Restart all physical and instrument states in the reset
  arm each window, initializing the sensor at its stationary variance.
  In the continuous arm propagate the plant, actuator, assignment-only
  filter and latent AR noise through all 6000 samples, including the
  last command of every window. Apply the scheduled sensor amplitude
  after the AR update. Do not equate elapsed field time with sample count.
* Choose one lag per arm from only the first 60 assignments and commands
  of the first window. Hold the 60 reference values at the start of
  **each** window fixed. Later commands depend on earlier assignments
  under continuity, so do not select from or condition on them.
* Apply the same orbit index 0:19 in every window. Each suffix rotates
  by 12 samples per index in the high block and 15 per low block.
  This diagonal cyclic group preserves both designs. Rebuild the
  assignment filter from the rotated history, retaining its state only
  in the continuous arm. Keep candidate residuals and block scales fixed
  across rotations. Assert the group action, structural residual identity,
  reset isolation, and agreement with direct concatenated replay.
* Primary statistic per rotation is the square of the pooled weighted
  moment divided by the pooled weighted instrument sum of squares. Use
  only the filtered squared assignment instrument, with inverse squared
  candidate scales computed separately within each window. Reject only
  for a unique observed maximum. Report null and shifted counts, paired
  power differences (reset minus continuous) and paired standard errors,
  RMS effects and saturation for every cell. Keep all failures visible.
  Require the empirical 2–8% null range and at least 80% detection
  separately in each cell before recommending further validation.
  This comparison cannot establish performance on physical equipment.
