# Feedback experiments and assignment tests

These experiments use synthetic data with known feedback. They show
why the clock, interventions and assignment law matter. For the fitted
equation and diagnostic assumptions start with
[Estimate a law under feedback](feedback.md).

Evidence: **synthetic evidence**. Each study simulates a known law. The scripts print the counts.

## Distinguish common bias from changing command errors

Evidence: **implemented**. The scripts print the counts, this section reports none.

Run `julia --project=. examples/bounded_feedback_offset.jl` and
`OPENBLAS_NUM_THREADS=1 python -B examples/bounded_feedback_offset.py`.
Both examples fit the same delayed models and use whole calibration
units. The bound B applies only to recorded commands. It must be
specified independently of the test results.

For each selected command lag, combine its linear and square terms
before taking extrema. A common bias changes the prediction by a
single quadratic. Evaluate its endpoints and any interior vertex.
With independently bounded errors at each sample, add the minima
and maxima across lags. This relies on absence of interactions. The
Julia example checks selected indices against the raw direct terms
and rejects unsupported dictionaries. Opposite signed terms may
cancel for common bias and reinforce for changing errors.

Each row represents B of 0.1, 0.5 or 2 in that order. The three
width columns use nominal, common-bias and sample-varying calibration.
The seven hit columns count complete test units out of 512.

| Column | Calibration or interval | Test error set |
|---|---|---|
| 1 | Nominal | None |
| 2 | Nominal | Common bias |
| 3 | Common bias | Common bias |
| 4 | Union over corrections to the received commands | Three common biases, −B, 0 and B |
| 5 | Same union | Every common bias in the interval |
| 6 | Common bias | Sample-varying |
| 7 | Sample-varying | Sample-varying |

The union uses the nominal radius around every forecast consistent
with the recorded commands and the common bias bound. For a quadratic,
the intersection of these ranges across possible logged biases needs
the endpoints and the clipped vertex as candidate window centers.
The three-point check can miss a failure. The simulations do not cover
actuator errors or changes in feedback caused by the corruption.


## Limit the number of logging changes

Evidence: **implemented**. The scripts print the counts, this section reports none.

The synthetic example `examples/feedback_bias_change.jl` uses the
same selected quadratic models. For a history of eight commands,
`JumpFeedback.jump_range(response, B, K)` allows at most K changes
between adjacent samples. Each segment shares one bias in [−B,B].
Minimize and maximize the sum of the lag contributions on each
segment before combining segments. The method is valid for sums of
individual lag polynomials without cross-products.

The replay matrices use the same order on both axes. Rows specify
the calibration assumption, columns specify the test assumption.
The four cases are constant, one change after any multiple of eight,
one change anywhere, and unrestricted changes. One unit contributes
one maximum across the 24 origins. The worst origin's error sequence
can be extended beyond its window by holding each end level fixed.

For the support experiment, keep a single arbitrary change and
B = 0.5 fixed in raw command units. Within each fold, transform the
bound by dividing by the training command scale. Multiply scores by
the training output scale before comparing units. The basis uses
standardized commands, including their squares. Fit preprocessing
and FROLS again for every fold. Use held-out training scores to
choose model size, then refit and calibrate separately. A narrow
band can come at the cost of poor forecasts on clean logs, so inspect
both metrics. The three selection rows are fixed three, selection
by worst-case error, and selection by clean error.

```sh
julia --project=. examples/feedback_bias_change.jl
OPENBLAS_NUM_THREADS=1 python -B examples/feedback_bias_change.py
OPENBLAS_NUM_THREADS=1 python -B examples/verify_jump_selection.py
```

The Julia selection replay uses the first 32 panels. The dense
Python script reports those panels and the full 256-panel study.

## Where to spend 19 additional experiments

Evidence: **synthetic evidence**. Two simulated plants with 256 panels each.

Screening missed its target. It was meant to narrow the bands by 2% and
narrowed them by 1.37% and 0.92%. On the second plant the bands also lost
more coverage than allowed. The scripts below show the comparison.

Run `julia --project=. examples/jump_budget.jl` for the first 32 panels
per plant or `OPENBLAS_NUM_THREADS=1 python -B examples/jump_budget.py`
for both 256-panel simulations. The same 59 independent units play
different roles in separate analyses. One unit always stays sealed
for evaluation. Fit on 20 units and use another 19 to screen an
alternative, or expand training to 39, or expand calibration to 38.
Calibration follows model selection in all arms.

Columns of the Julia choices matrix count command terms. In order,
the first two rules screen a guarded choice or fixed four. The next
three use larger calibration with guarded, fixed four and minimum
inner RMSE choices. The last three repeat these choices with larger
training. The guard allows mean inner RMSE up to 110% of the minimum
and chooses the lowest robust order statistic among eligible sizes.
The new budget comparison uses rank 19 of 20 or 36 of 39 for training
selection. Earlier replications retain their original rank 18 of 20.
These inner ranks are heuristics. Only the separate calibration ranks
(18 of 19 or 36 of 38) give split conformal bands under exchangeability.

The pilot accepts if at least 18 of 19 independent units have clean
RMSE at most 110% of the training-selected reference on the same unit.
Otherwise it returns the reference. This controls marginal excess error
under exchangeability. It gives no conditional guarantee for accepted
alternatives. Julia counts test violations relative to the common
20-unit reference. Python also reports the within-training comparison.

## Check the reference assignment before testing a structural equation

Evidence: **implemented**. The tests run this example on simulated data. Validity needs the assignment rule described below.

For an experiment with a randomized reference, retain the assignment
schedule as well as the applied command. These play different roles.
The command belongs in the structural equation. The independently
assigned reference supplies instruments. For a prespecified vector
of **all** coefficients, calculate the structural residual on the
same rows used by `fitiv`. The example checks the residual identity
against simulated noise and checks the alignment of the instrument
columns against `designmatrix`.

To test that vector, project its residual onto each proposed instrument
space and use the squared norm. Shift the entire assigned reference
within the boundaries allowed by the experiment. Rebuild the lags
and squared terms after each shift, including lags spanning a boundary.
Keep the observed commands, response and candidate residual fixed.
The fraction of scores at least as large as the observed score includes
the observed assignment. With 20 assignments only a unique maximum
rejects at 5%. An incomplete or rank-deficient orbit stops the example.

Validity requires that, under the candidate, the assignment conditional
on the residual is invariant under the chosen shifts. In the example
independent reference draws have a fixed variance within each block.
Sensor noise can be serially correlated. A whole-record shift can move
a high-excitation block into a quiet period and violate the design.
Even shifts within blocks need justification if excitation is adaptive,
the schedule is estimated from responses, or the reference log includes
sensor errors. Nonrejection can reflect weak excitation. This check
does not account for selecting coefficients on the same record.

```sh
julia --project=. examples/feedback_assignment.jl
OPENBLAS_NUM_THREADS=1 python -B examples/feedback_blocks.py
```

The four columns give rejection counts for the true and shifted vectors
using whole-record shifts, then the same two counts using within-block
shifts. The Gaussian comparison in the tests assumes known sensor
covariance and a stationary sensor. It is separate from the assignment
test. These are synthetic diagnostics for one fixed equation.

## Project the assignment test onto one coefficient

Evidence: **numerically verified**. Tests compare the Julia sets with endpoints from a separate Python script, on simulated records.

Run `julia --project=. examples/feedback_projection.jl`. This example
keeps the fixed structural equation and the same 20 assigned shifts.
At 5%, the only rejecting outcome is a unique maximum for the observed
assignment. For every other assignment form the difference of the
two squared projection scores. Each difference is quadratic in the
parameters. A candidate is retained when **any** difference is
nonpositive. Changing the number of shifts or the test level can
invalidate this union rule.

The example reports sets for the linear command coefficient. The
default minimizes each quadratic difference over the lagged output
and squared command coefficients using a Schur complement. A negative
curvature direction permits every command coefficient. A numerically
unresolved comparison conservatively returns the whole line with a
flag unless another comparison already certifies the whole line.
The `known=true` control fixes the other coefficients at their simulated
values. Empty sets and separated intervals are preserved. An unbounded
set can indicate weak excitation. This procedure assumes a fixed
model and an assignment scheme justified independently of the data.

For each shift, accumulate QR factors of the five instruments followed
by response, negative command, negative lagged output and negative
squared command. The first five rows of the final four columns of R
give the projected coordinates if the instrument rank is five. The
example rejects rank loss. Each nonfinal 300-sample block needs the
next measured output to close its last row. The next block must start
with that output. Only the final block omits this row. This supports
inference after recording, with a fixed array payload. The simulation
and dense verification still materialize the record.

Regenerate the independent reference endpoints with
`OPENBLAS_NUM_THREADS=1 python -B examples/feedback_fixtures.py`.
Each line contains interval endpoints in pairs or the word `empty`.

## When latency changes after the pilot

Evidence: **numerically verified**. Tests compare the Julia ranks with a table from a separate Python script, on simulated records.

Run `julia --project=. examples/feedback_latency.jl` or
`OPENBLAS_NUM_THREADS=1 python -B examples/feedback_latency.py`.
Add `--fixtures` to the Python command to regenerate the rank table.
Each row of that table starts with the selected delay. It then lists
three ranks at the true vector and three at the shifted vector.
In order, the rules use the pilot delay, the known suffix delay or
the maximum over 0 and 12 recomputed for each assignment.

Estimate latency on samples 1–60 using centered command and reference
correlations. The pilot uses no subsequent data. Restart lag history
at sample 61 without resetting the plant. Targets 85–1500 share
the same warm-up even if the selected delay is short. Condition on
the prefix and rotate the remaining 240 assignments in the first
block by multiples of 12. Rotate each later block by multiples of
15 using the same index. This requires the **remaining** draws to be
invariant under those transformations conditional on the prefix
and the structural disturbance. Arbitrary feedback policies for
assigning future references need separate justification.

For each complete candidate vector the example computes residual RMS
within each retained target block. Both instruments and residuals
are divided by that scale, floored at 1% of the overall candidate
RMS. A zero residual gives ties. These post-record scales stay fixed
over the orbit because the candidate residual is held fixed. They
are unsuitable for forecasting preprocessing. The quadratic projection
above assumes candidate-independent weights and cannot directly
invert these scores. The maximum over delays tests the vector and
does not identify the latency. Specify the delay set before testing.

## Separate actuator memory from instrument choice

Evidence: **synthetic evidence**. Detection rates on simulated records. Tests also compare the Julia ranks with a table from a separate Python script.

For a fixed structural equation, record both the requested command
and the actual plant input. In the example the applied input is
a first-order filter of the saturated command. If the equation uses
the applied input, substituting the request changes its residual
even at the true plant coefficients. The last two rows of the example
deliberately make this substitution as a negative control.

The instruments use only the randomized reference. Clip that
reference at 1 or 0.5 and square it, or filter it after clipping at
1 and then square it. Rebuild the filter from the original pilot
followed by the rotated suffix for every assignment. Resetting at
every block would change the statistic. When combining the first
and third statistics, standardize each over all rotations and take
their maximum at every rotation. A constant orbit contributes zero.
The ranking tests a fixed vector under the assumed assignment law.
It does not estimate an actuator limit or prove a sensor is calibrated.

This design is unsupported for finding a small change of the plant through a
slow actuator. With an actuator pole of 0.75, the filtered reference and one
window per record, it found the shift of +0.2 in only 37 of 512 synthetic
records with shared sensor noise and 54 of 512 with stationary noise. Keep it
to check a program. The
[evidence page](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/docs/closed_loop_evidence.md)
has all rates, and a
[longer design](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/docs/slow_actuator_results.md)
passed its own gates.

```sh
julia --project=. examples/feedback_saturation.jl
OPENBLAS_NUM_THREADS=1 python -B examples/feedback_memory.py
```

Rows give rejections at the true and shifted vectors first with the
applied input and then with the requested command. Columns give the
two static clips, filtered reference and standardized maximum. Use
`--fixtures` on the Python command to regenerate the test table.
Each row starts with the pilot delay and lists the ranks for each
candidate in turn. The first 128 rows compare squared references
with and without an intercept, the next 128 compare aggregates and
the last 64 compare the two signal paths with actuator memory.
