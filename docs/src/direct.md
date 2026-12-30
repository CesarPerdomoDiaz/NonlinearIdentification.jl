# Forecast without future inputs

Suppose a sensor samples every 0.1 seconds and you need its reading 0.3
seconds from now. The future actuator commands are unknown. Fit an equation
directly for the third sample ahead. It estimates one target from observed
history. It supplies neither an intervening trajectory nor the response to a
hypothetical new control sequence. For that task use a dynamic model and
[check what the forecast knows](forecasting.md).

Evidence: **implemented**. Tests cover these functions. The examples are synthetic, and building the manual checks their output.

## Inspect the data, then choose the equation

Evidence: **numerically verified**. The sensor is simulated without noise. The example compares the held-out forecasts with its exact output.

Here a synthetic sensor has a three-sample transport delay and a quadratic
response. Reserve the fourth run before comparing equations. Work in volts
and choose a practical margin of 0.005 V and a maximum mean error of 0.1 V
for the example. In the lab, set these from the measurement and decision
requirements before examining validation errors.

```jldoctest
julia> using NonlinearIdentification

julia> function sensor(i)
           u = sin.((1:90) .* (0.13 + 0.02i))
           y = [zeros(3); 0.6 .* u[1:end-3] .+ 0.2 .* u[1:end-3].^2]
           Experiment(y,u,0.1; id=i, yunits=["V"])
       end;

julia> train = sensor.(1:3);

julia> linear = NARX([U(1)]); quadratic = NARX([U(1), U(1)^2]);

julia> info = design_report(quadratic,train; horizon=3);

julia> (info.nrows, info.rank, info.nterms)
(261, 2, 2)

julia> r = compare_direct((; linear,quadratic),train; horizon=3, margin=0.005, max_loss=0.1);

julia> (r.best, r.chosen, r.refit_failure)
(:quadratic, :quadratic, nothing)

julia> trial = sensor(4); m = r.model;

julia> row = only(scorecard(m,trial));

julia> (row.evaluation, row.first_target, row.n, row.rmse < 1e-12)
(:direct, 4, 87, true)

julia> forecast(m,trial; origin=45).values == predict(m,trial).values[:,48]
true

julia> point = forecast(m,trial.y[:,end:end],trial.u[:,end:end]);

julia> (point.status, point.target - point.origin)
(:ok, 3)
```

At origin `o`, write `U(1)` for the input just observed, `Y(1)` for the
output just observed and `Y(2)` for the preceding output. For target
`k = o + 3`, the printed equation therefore uses `u[k-3]`. Zero-lag
inputs and innovations are disallowed. If a sensor arrives late, explicitly
delay that channel in the dictionary or align measurements by arrival time.
The sample grid alone cannot establish when a reading became available.

Use `fitdirect(quadratic,train; horizon=3)` when the structure is already
fixed. `fitdirect` and `compare_direct` use raw channels by default.
[`assess_direct`](@ref) standardizes them, so pass the same `preprocess` to
all three. See [Choose the coordinates](choosing_forecasts.md) for the effect. Fit a separate equation for each lead. `predict` updates the measured
history at each origin. `forecast(m, trial)` returns one prediction beyond the
last sample. The raw-array form accepts just the latest `m.warmup` measured
columns in training order, with indices local to that window. Check
`point.status` before using its values. For storage see [Saving an equation](persistence.md).

## Forecast when the sensor is behind the command clock

At origin 12, suppose input 12 is known but the last delivered output
is sample 10. Set `output_age=2`. For a three-step lead, the target
remains 15. A dictionary with `Y(3)` uses sample 10. One with `Y(1)`
would need sample 12.

```jldoctest
julia> using NonlinearIdentification

julia> d = Experiment(sin.(1.:40.),cos.(1.:40.),1.);

julia> stale = fitdirect(NARX([Y(3),U(1)]),d;horizon=3);

julia> current = fitdirect(NARX([Y(1),U(1)]),d;horizon=3);

julia> p = forecast(stale,d;origin=12,output_age=2);

julia> (p.status,p.target)
(:ok, 15)

julia> forecast(stale,d.y[:,1:10],d.u[:,1:12];output_age=2) == p
true

julia> forecast(current,d;origin=12,output_age=2).status
:unavailable
```

### Screen candidate equations before fitting

Set `output_age=2` in `fitdirect`, `compare_direct` or `assess_direct`
if the last two measurements will still be in transit at every origin.
The preflight rejects any declared `Y(1)` or `Y(2)`, including within
products, custom terms and forbidden columns. Remove unavailable terms
before creating the dictionary. A mixed comparison fails before selection
so the candidate list cannot silently change. An input read at the
origin remains admissible.

This check uses the one-step notation before shifting terms. It leaves
training targets, origin indices and validation windows unchanged.
The comparison records `output_age`. Fitted equations retain their
usual lag representation. Pass the actual age at each point forecast.
For chronological validation, the last training label at cutoff `c`
arrives at `c + output_age`. The first validation origin is
`c + warmup`. For example, with cutoff 7, age 4 and lead 2, the
first admissible origin is 11 and the first target is 13. An input-only
equation with one sample of history could otherwise use training labels
still in transit. The comparison rejects such a split. Set a common
`warmup` of at least 4 **before** fitting or use the delivery clock
below. A larger warmup also removes early training rows. No targets
are dropped automatically to repair a split. Grouped validation assumes
all training runs have already been received. For a live refit, supply
only records whose training labels have arrived. Variable delays and
gaps still require an explicit delivery replay.

### Supply the delivered history

With a record, the most recent two outputs are withheld before slicing
or scaling. For arrays, both histories start together and the output
array ends at the last delivered sample. With no delivered output an
input-only model can use an empty output vector for one channel and
an age equal to the input history length. No output placeholder is needed.

Pass the `values` from [`align_input`](@ref) directly as an input history.
A `missing` in any of the last `m.warmup` input columns withholds the
whole vector with reason `:unknown_input`. Resume after a full window of
known inputs. Keep the alignment status to distinguish stale, invalid and
undelivered samples. An empty output window contributes no precision.

A required output still in transit takes precedence and reports
`:output_not_delivered`. Both kinds of abstention return NaNs. Count them
and compare errors on matched targets. The output check covers nested terms.
It assumes a common contiguous output prefix. It cannot represent gaps
inside that prefix or infer arrival times. When physical channels have
different delays, restrict to their common delivered prefix or give the fast
channels as [several inputs](records.md#A-sensor-slower-than-the-inputs) of one row. Train only on labels already delivered
when evaluating online. The ordinary rolling `predict` backtest assumes
immediate delivery.

### Calibrate on a delivery clock

Evidence: **numerically verified**. Tests compare the scores, the interval and the forecasts at all five decisions with hand calculations. No coverage is shown.

Run `julia --project=. examples/fixed_output_latency.jl` for a hand-built
pressure example. The drive is current. Pressure arrives exactly one
sample after acquisition. At tick 5 only four pressure readings have
arrived. The controller wants pressure at tick 7, delivered at tick 8.

For this workflow, put each visit on the **delivery clock** before selection or
calibration. For a common fixed delay `a` and physical lead `h`, the
decision at physical tick `o` uses column `r = o - a`.

| Quantity | Value in the example |
|---|---|
| Output in column `r` | `y[r]`, the latest delivered pressure |
| Input in column `r` | `u[r+a]`, the drive at the decision |
| Timestamp in column `r` | Time of tick `r+a` |
| Horizon supplied to `calibrate_runs` | `h+a = 3` |
| Target index | `r + (h+a) = o+h = 7` |

Now `Y(1)` and `U(1)` read only values available at the same decision.
Use the same transformation for every training fold, the refit, whole
calibration visits and the live prefix given to `run_interval`. The
delay is already built into these columns. Applying `output_age` again
would discard an extra reading.

The planned log ends at tick 9. There are eight delivered outputs and
five eligible decisions, ticks 2 through 6. The first drive sample has
no paired delivery. Targets after tick 8 have yet to arrive. These
boundaries are fixed before inspecting any errors. The example selects
the joint equation on training units alone. Three separate calibration
units each contribute a maximum across two visits, approximately 1, 2
and 3 kPa. At level `3//4` the third score gives an interval of about
4–10 kPa around 7 kPa at the illustrated decision. These numbers check
the indexing and rank calculation and provide no empirical coverage
evidence.

Keep the physical lead, delivery delay, sample period and visit schedule
with the fitted model. The adapter assumes a complete ordered stream and
rejects mismatched prefix lengths. Verify receipt times independently.
Variable delays, gaps and channel-specific arrival times require an
explicit replay of what arrived at each decision and a failure policy
fixed before selection.

## When the data cannot separate terms

Evidence: **numerically verified**. The two columns are identical by construction, so the exact rank is one.

```jldoctest
julia> using NonlinearIdentification

julia> flat = Experiment(zeros(20),ones(20),0.1);

julia> report = design_report(NARX([U(1),U(1)^2]),flat; horizon=3);

julia> (report.rank, report.nterms, report.columns[1].constant, isinf(report.condition))
(1, 2, true, true)
```

A constant command makes these two columns identical. Collect runs at
different amplitudes if the equipment permits, or use a smaller dictionary.
Inspect `report.columns` for constant signals and the nearest other column
by absolute cosine. Check the singular spectrum too. Three or more columns
can be dependent even when no pair is parallel. The check normalizes column
lengths without centering. It does not test causality, feedback bias or
whether a particular mechanism is identifiable. Run it on training data.
Compute any learned preprocessing separately inside each training fold.

## Find observations that support a term

Evidence: **numerically verified**. Tests compare the leverages with the closed form for a straight line.

A full-rank matrix can depend on a single excitation event. Here the input
has one pulse. The target immediately following it has unit leverage.

```jldoctest
julia> using NonlinearIdentification

julia> d = Experiment(zeros(7),[0.,0.,1.,0.,0.,0.,0.],1.;id="pulse");

julia> report = design_report(NARX([constant(),U(1)]),d;leverage=true);

julia> influential = only(filter(x -> x.leverage > 0.99,report.rows));

julia> (influential.trial,influential.target,sum(x.leverage for x in report.rows) ≈ report.rank)
("pulse", 4, true)
```

Each value is a diagonal element of the least-squares projection matrix.
It ranges from zero to one up to roundoff. A value near one means the
fitted response there depends strongly on its own target in the fixed
linear regression. This is a property of the design, even when measured
outputs enter later rows as regressors. It does not by itself establish
that a measurement is wrong. Review the instrument log, repeat excitation
where possible and test sensitivity to leaving out complete runs.

Use the same dictionary, preprocessing and horizon as in the fit. The
reported target is local to the trial. For a fragment returned by
`split_gaps`, map it through the corresponding source range. Use the
dense design for this diagnostic. QR compression loses row identities.

## Will a new command expose an unidentified coefficient?

Evidence: **numerically verified**. Tests compare the row residuals with exact values for this equation and these commands.

With commands at ±1, the constant and squared input agree. Two equations
that differ by a multiple of `1 - u²` agree on every training row. At
zero input their forecasts can differ arbitrarily.

```jldoctest
julia> using NonlinearIdentification

julia> train = Experiment(zeros(8),repeat([-1.,1.],4),1.);

julia> check = Experiment(zeros(4),[-1.,0.,1.,0.],1.);

julia> s = NARX([constant(),U(1),U(1)^2]);

julia> r = design_report(s,train;probe=check,preprocess=:standardize);

julia> [x.target for x in r.probes if x.unseen_column || x.relative_residual > 1e-9]
1-element Vector{Int64}:
 3
```

The diagnostic projects each new row onto the retained right singular
vectors of the normalized training design. It divides the length of the
remaining component by the row length. A previously zero column has no
training scale. If it becomes active, check `unseen_column` first.

Use training runs and planned or development probes within each fold.
For output lags, supply measured histories or describe the assumptions
behind simulated outputs. Use the same horizon and terms as the model
being checked. A full-rank design spans every row, even dangerously far
outside the recorded range. Check physical ranges and prediction errors
separately. The threshold here is illustrative.

## How much do the training responses affect a proposed forecast?

Evidence: **numerically verified**. Tests compare probe leverages with the closed form and with a 256-bit solve.

Suppose the first five commands are 0 to 4 V and a future experiment
could require 12 V. A straight line is estimable at 12 V. How sensitive
would its fitted mean be to errors in the training responses?

```jldoctest
julia> using NonlinearIdentification

julia> train = Experiment(zeros(6), [0.,1.,2.,3.,4.,4.], 1.; uunits="V");

julia> plan = Experiment(zeros(3), [2.,12.,0.], 1.; uunits="V");

julia> info = design_report(NARX([constant(), U(1)]), train;
                            probe=plan, probe_leverage=true, blockrows=2);

julia> all(p -> p.relative_residual < 1e-12, info.probes)
true

julia> isapprox([p.leverage for p in info.probes], [0.2, 10.2]; atol=1e-12)
true
```

In this example both probe rows are in the training row space, yet
the leverage at 12 V is 51 times the value at 2 V. With a fixed full-rank
design, it equals the squared norm of the weights multiplying the training
responses. If those responses had independent equal-variance errors, the
variance of the fitted mean would equal this factor times their variance.
Overlapping forecasts, feedback, noisy regressors and data-dependent term
selection can invalidate that interpretation. Use the geometry to plan
excitation within safe operating limits. It supplies no forecast interval.

For the column-normalized training design `X = U Σ Vᵀ` and probe row `z`
in the same coordinates, the factor is `‖Σ⁻¹ Vᵀ zᵀ‖²`. This extends the
[hat matrix calculation](https://doi.org/10.1080/00031305.1978.10479237)
to a new row without forming normal equations. On training rows the
average is `rank/nrows`. Probe leverage can exceed one. If the training
columns lack full rank, this diagnostic conservatively returns `missing`
for every probe. Inspect [estimability](https://digitalcommons.unl.edu/r-journal/573/)
using the row-space residual instead. With positive `blockrows`, probe
processing uses one regressor row at a time. The returned report still
stores one entry per target.

## Choose a validation design

Evidence: **implemented**. Tests cover the folds, the tie rule and failed candidates. The Float32 figures are plain arithmetic.

- For independent runs, leave one out at a time. Use `groups` to hold out
  all runs from the same unit or session together. Other groups can be
  later in time. To test forward drift, reserve later runs separately.
- For one long record, use `split=:chronological, cutoffs=[400,600,800]`
  with a sufficiently long final segment. Each training prefix ends at a
  cutoff and validation extends to the next cutoff or record end. Each
  segment restarts with measured history. No training label crosses a split.
- All candidates get the longest required history. With history length
  `w` and horizon `h`, each segment starts scoring at `w+h`. Folds have
  equal weight. Within each fold, average the per-output RMSE divided by
  fixed scales, then average the records equally. Specify `scales` for
  unlike output units. `weighting=:records` changes the fit within a fold.
- Pass simpler candidates first. `best` minimizes validation loss and
  `chosen` is the first acceptable candidate within the declared margin
  or numerical tie tolerance, whichever is larger. With `preprocess=:standardize`,
  the tolerance uses Float64 arithmetic, even for Float32 records. A large
  offset in the raw signal can otherwise make a meaningful error look like
  rounding. For example, a Float32 displacement of ±0.0078125 mm
  around 2048 mm is resolvable, yet `64eps(Float32) * 2048` alone
  allows 0.015625 mm. Check `best`, `chosen` and `tie_tolerance`
  together. Predeclare scaling or a physical acceptance limit before
  validation. Standardization cannot recover detail lost during acquisition.
  Use `margin` for differences that have no practical value. `max_loss` caps the
  mean score. `limit` caps the absolute value of each prediction. A failed
  fold gives infinite loss. Check `r.summary`, `r.history.quadratic.folds`
  and `r.refit_failure` if no model is returned. Both `r.summary` and
  `report.columns` are Tables.jl rows.
- After selection, evaluate the refit once on separate records. Mix direct
  and recursive equations in `scorecard` to match targets or use
  `align=:origins` for matched decision times. Inspect `mode` and
  `input_leads` before comparing. A replay using later measured commands
  has more information. A direct model cannot be used for free simulation.

## Reproduce the experiments

From the repository root, use a new output directory. The kite example
needs only the bundled development extract. The independent Python check
uses NumPy from `benchmarks/requirements-verifier.txt`.

```sh
julia --project=. examples/kite/direct.jl outputs/direct
python -B examples/kite/verify_direct.py outputs/direct
julia --project=. benchmarks/fetch.jl benchmarks/local-data tanks
julia --project=. examples/direct_tanks.jl benchmarks/local-data
```

The kite script fits on cycles 1–40, compares on previously explored
cycles 41–55 and exports predictions and the selected equation. To load
the custom term after including the script, pass
`registry=Dict(:steercurve => DirectKite.steercurve)` to `load_model`.
The tanks script uses the estimation record only. Both are development
examples. Their thresholds are illustrative and carry no safety guarantee.
