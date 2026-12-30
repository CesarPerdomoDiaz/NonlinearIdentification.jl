# Which forecast could I have issued?

A power meter reports watts (W) every 0.25 s. At row 6, 1.25 s into a
recording, an engineer needs the reading at row 8, time 1.75 s. The latest
measured voltage is 4 V. The next command is 3 V. The logger will eventually
show 5 V at row 7. **Which voltage could the engineer use at row 6?**

Evidence: **synthetic evidence**. An invented load without noise. The tests run the example of this page.

Run the synthetic example from the package root. It writes no files.

```sh
julia --startup-file=no --project=. examples/choosing_forecasts.jl
```

## Start with the decision time

Evidence: **synthetic evidence**. The exact answer is known.

The invented load is 1 Ω. Its meter reports power one sample late, so
`power[k] = voltage[k-1]^2` in these units. All logged rows through the
origin are delivered immediately. The one-step recursive equation uses
`U(1)^2`. At two steps it needs voltage at `o+1`, one sample beyond origin
`o`. The direct equation instead learns a two-step relationship from
measurements through `o`. Its dictionary's `U(1)` reads row `o` and prints
as lag 2 relative to the target.

| Calculation at row 6 | Information used | Reading predicted for row 8 |
|---|---|---|
| Recursive replay | Later recorded 5 V | 25 W |
| Scheduled scenario | Command of 3 V issued at row 6 | 9 W if delivered |
| Issued estimate | Hold the current 4 V for one step | 16 W |
| Direct two-step fit | Current 4 V and a relationship learned on earlier cycles | 15.5716 W |

The command is known. The voltage actually delivered can differ. The
scheduled calculation assumes the command reaches the load exactly.
The hold estimate is an explicit choice made by the example. Neither
quantity is filled in by the library.

```jldoctest
julia> using NonlinearIdentification

julia> Base.include(@__MODULE__, pkgdir(NonlinearIdentification, "examples", "choosing_forecasts.jl"));

julia> s = ChoosingForecasts.study(); o = s.o; k = o + 2;

julia> (s.d.timestamps[o], s.d.timestamps[k], s.d.u[1,o], s.d.u[1,o+1])
(1.25, 1.75, 4.0, 5.0)

julia> (only(input_requirements(s.recursive; horizon=2)).max_lead, only(input_requirements(s.direct)).max_lead)
(1, 0)

julia> access(p) = (p.mode, p.evidence, only(p.availability), only(p.input_leads));

julia> access(s.p.replay)
(:replay, :record, :measured, 1)

julia> access(s.p.scheduled)
(:forecast, :plan, :scheduled, 1)

julia> access(s.p.estimated)
(:forecast, :plan, :forecast, 1)

julia> access(s.p.direct)
(:forecast, :record, :measured, 0)

julia> watts(p) = round(Int, p.values[1,k]);

julia> (watts(s.p.replay), watts(s.p.scheduled), watts(s.p.estimated))
(25, 9, 16)

julia> (watts(s.q.replay), watts(s.q.scheduled), watts(s.q.estimated))
(4, 9, 16)

julia> s.p.direct.values[1,k] == s.q.direct.values[1,k]
true

julia> observed = ChoosingForecasts.cycle(2; n=o);

julia> issue = (origin=o, issued_at=observed.timestamps[o], values=[3.0]);

julia> plan = InputPlan([issue], observed.Ts; id=observed.id, source=:scheduled,
                        unames="voltage", uunits="V");

julia> path = forecast(s.recursive, observed, plan; horizon=2);

julia> (path.status, watts(path), forecast(s.direct, observed).target)
(:ok, 9, 8)
```

`s.q` changes later voltage readings to 2 V and later meter readings to
4 W, keeping the fitted models and both issued plans fixed. The replay
moves. The three forecasts at this origin stay fixed. Use the changed
log only to check information use. Score against the original measurements.
The last commands re-create a single issue without any later observations.

## Read the evidence before comparing errors

Evidence: **implemented**. The fields and checks named here are tested.

* `mode=:forecast` describes the calculation. Check `input_leads` **per
  channel**. Zero means no later value of that input is needed. It still
  matters when measurements through the origin were delivered. Check
  `input_requirements` on the fitted model for the retained lags.
* For a positive lead, `evidence=:record` uses the logged sequence.
  Setting `availability=:scheduled` on an `Experiment` cannot establish
  when those values were known. With `evidence=:plan`, check
  `p.availability[c]` for channel `c`. An `InputPlan` with
  `source=:forecast` supplies an estimate of that **input**. The caller
  supplies the values and issue times. A zero-lead channel consumes no
  future plan values even if a plan was supplied.
* For a real issue, retain the original command or estimate with its
  release time on the trial clock. Use seconds relative to a local origin.
  The first column of an issue is lead 1. In a fixed schedule the first
  column is trial row 1. Match trial ID, sample period, channel order and
  units. A positive `clock_tolerance` needs independent justification.
  Inspect `warnings`, `lateness` and `clock_tolerance` on the prediction.
* For one live decision, pass an `Experiment` ending at the last delivered
  row to `forecast(recursive, observed, plan; horizon=2)` for a path, or
  `forecast(direct, observed)` for one target. If outputs are delayed, the
  direct call accepts `output_age` in samples. Check `status` before use.
  For a rolling backtest use `predict`. Index by **target** `k=o+h`.
  `first_invalid` is the first lost target. `failed_step` can be earlier.
* `scorecard` with plans retains recursive replay rows alongside forecast
  rows. Match trials, units, targets and usable information. A low replay
  error with future measured inputs cannot establish accuracy at issue
  time. For recursive tuning set `objective=:horizon, horizon=2` and give
  the relevant `plans`. The `tune` default is free simulation.

## Choose the coordinates before choosing terms

Evidence: **synthetic evidence**. The script fits the invented load of this page.

The script also compares a square alone against a line with an intercept
on **one-step** development folds. With raw channels the square is exact.
With standardized channels the line wins this restricted comparison.
Writing `u = μ + σ z` gives `u² = μ² + 2μσ z + σ² z²`. Centering and
scaling the output also changes the intercept and coefficients. A lone
`z²` cannot express this relation. Include `constant(), U(1), U(1)^2`
to span the full quadratic in either coordinate system for ordinary least
squares. That argument does not guarantee identical regularized or sparse
fits.

`fitdirect` and `compare_direct` default to `preprocess=:none`.
`assess_direct` defaults to `preprocess=:standardize`. Set this keyword
explicitly in all three. For a noiseless `y[k] = 2u[k-1]^2` with a standard
deviation of 3.0, the lone candidate `U(1)^2` had a one-step loss of 4e-16
with the first default and 2.9 with the second. With standardization each training fold learns
its own transform. Pass physical measurements to the returned direct
model. Predictions, errors and `limit` remain in output units. The
separate `scales` keyword sets fixed loss divisors for selection.

Choose the horizon, information, groups, preprocessing and candidate
order on development data. Keep fragments of a run together. Use a
separate untouched group for assessment only after these choices are
fixed. The repeating synthetic cycles here illustrate mechanics and
provide no estimate of performance on a new installation.
