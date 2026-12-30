# What did the forecast know?

A recursive five-step forecast may need several inputs beyond the forecast
origin. The exact number depends on the equation's delays. In a recorded
experiment these inputs are in the file, so it is easy to score a "forecast"
that quietly read the future. This page checks what the equation needs
and when each input was available. If there is no plan for those inputs,
see [Forecast without future inputs](direct.md).

Evidence: **implemented**. Tests cover the input checks described here. The error comparison further down uses simulated data.

The complete example uses synthetic, dimensionless data. Run it with

```sh
julia --project=. examples/forecast_information.jl
```

## Ask the model what it needs

```jldoctest
julia> using NonlinearIdentification

julia> d = Experiment(zeros(6), [1.,2.,3.,4.,5.,6.], 1.0; id="rig");

julia> m = fitted(NARX([Y(1), U(1), U(2)^2]), d, [0.5, 1.0, 0.1]);

julia> need = only(input_requirements(m; horizon=3));

julia> (need.lags, need.max_lead, need.leads)
([1, 2], 2, [1, 2])
```

A term `U(1)` evaluated three steps ahead reads the input two samples after the
origin. `U(3)` would read only the past. In general, lag ``d`` at step ``h``
needs the input ``h-d`` samples after the origin.

## Replay or forecast

`predict(m, d; horizon=3)` replays the recorded inputs. This is a valid test of
the equation, conditional on the inputs. It is not evidence of forecasting
skill unless those inputs were known in advance.

To score a forecast, describe what was known with an [`InputPlan`](@ref). If the
complete command sequence was fixed before the experiment, say so explicitly:

```jldoctest plan; setup = :(using NonlinearIdentification; d = Experiment(zeros(6), [1.,2.,3.,4.,5.,6.], 1.0; id="rig"); m = fitted(NARX([Y(1), U(1), U(2)^2]), d, [0.5, 1.0, 0.1]))
julia> schedule = InputPlan(d.u, d.Ts; id="rig", issued_at=-Inf)
InputPlan for trial "rig", u1 (scheduled), fixed schedule of 6 samples

julia> predict(m, d; horizon=3, plan=schedule)
3-step prediction of trial "rig", 2 of 6 samples valid, status ok
  inputs: forecast, availability scheduled, evidence plan, samples read after origin 2
```

If inputs were forecast or re-planned during the run, give one issue per origin.
The values start one sample after the origin.

```jldoctest plan
julia> issues = [(origin=o, issued_at=d.timestamps[o], values=fill(d.u[1,o], 2)) for o in 2:5];

julia> held = InputPlan(issues, d.Ts; id="rig");

julia> round.(predict(m, d; horizon=3, plan=held).values[1,5:6]; digits=6)
2-element Vector{Float64}:
 4.125
 6.7

julia> round.(predict(m, d; horizon=3).values[1,5:6]; digits=6)
2-element Vector{Float64}:
 7.125
 9.9
```

Here the plan holds the last measured input constant. That is an assumption made
in this script. The package never fills a gap for you. These situations raise an
error:

- an origin without an issue, or a required lead without a value
- a value issued after the origin, even by the smallest representable time step
- a different trial ID, sample period, channel name, channel order or unit

A plan counts from the first sample of the record that has its ID. A piece that you cut from a later sample on
has another ID and needs a plan of its own.

A plan is still your statement about the experiment. The package checks that it
is complete and that its stated times do not follow the origin. It cannot check
that they are true.

When future inputs are needed, each origin uses the precision of its own
issue together with the model and observed record. A Float64 issue can
widen a Float32 calculation only at that origin. Keep each block in its
original type when constructing the issue list. A mixed rolling result
can store earlier Float32 predictions in a Float64 matrix without
recomputing them. A fixed schedule has one type for the entire schedule.

### Clocks

Evidence: **implemented**. Tests cover exact, late and tolerated issue times.

Issue times are compared exactly with the trial's timestamps. Take them from the
same clock, as in `d.timestamps[o]` above. Recomputing a time as `0.1 * (o - 1)`
can give a value that is later by one rounding step, and the plan is then
rejected.

For a memoryless model the first decision can have index zero. Its
deadline is exactly one stored sample period before the first timestamp.
For example, with first time `1.0` and period `0.1`, the Float64 release
`0.9` is late by `2.0^-55` seconds. Computing `1.0 - 0.1` in Float64
rounds away that difference. Supply the actual release time. For a
validation segment starting later in the record, local origin zero uses
the preceding measured timestamp from the parent record.

If the planner and the recorder have separate clocks with a known error, say so
with `clock_tolerance` in seconds:

```julia
InputPlan(issues, d.Ts; id="rig", clock_tolerance=1e-3)
```

The tolerance must stay below half a sample period. A release exactly at
the bound is accepted. A delay just beyond it is rejected even if the
displayed delay would round to the bound. Predictions and `scorecard` rows
report the `clock_tolerance` and largest accepted `lateness` in seconds,
with the warning `:late_inputs` if a late value was used. Keep both fields
with exported scores. Rows without a plan report zero for both.

Seconds since 1970 stored as Float64 resolve only about 0.24 µs. For sampling
faster than about 10 kHz, record times relative to a local origin.
Both recursive `forecast` and `simulate` check generated timestamps before
evaluating the model. A repeated, decreasing, nonfinite or off-grid step
raises `ArgumentError`. Rebase measurements and releases together in the
original clock precision. Adding a tick to a duplicate would change the
sampling interval.

## Forecast beyond the last sample

In operation there is no recorded future. Pass only what has been observed, and
the plan issued at that moment:

```jldoctest plan
julia> observed = Experiment([0.,1.,2.], [1.,2.,3.], 1.0; id="rig");

julia> plan = InputPlan([(origin=3, issued_at=2.0, values=[4., 5.])], 1.0; id="rig");

julia> round.(forecast(m, observed, plan; horizon=3).values[1,4:6]; digits=6)
3-element Vector{Float64}:
  4.4
  7.1
 10.15
```

## How much difference does it make?

Evidence: **synthetic evidence**. One new simulated trial with a white-noise input.

The example fits one equation and scores it on a new trial from the same 249
origins at every horizon. One column replays the recorded inputs. The other holds
the last measured input.

![RMSE by forecast horizon for recorded inputs and for the last input held constant](assets/forecast-information.svg)

| Steps ahead | Recorded inputs | Last input held |
|---:|---:|---:|
| 1 | 0.100 | 0.100 |
| 2 | 0.115 | 0.814 |
| 5 | 0.117 | 1.469 |
| 10 | 0.116 | 1.600 |

At one step the equation needs no future input and the two agree. From two steps
on, the replay error stays close to the simulated process noise of 0.1 while the
other grows to the variation of the output itself. The input in this example is
white noise, which makes holding it a poor assumption. The size of the gap is
specific to this example. The lesson is to report which of the two you computed.

## Compare models in one table

[`scorecard`](@ref) returns one row per model, trial, horizon and output. Every
row records its targets, sample count, input information and failures.

```julia
rows = scorecard(["linear" => m1, "nonlinear" => m2], trials; horizons=(1, 5), plans)
```

The default `align=:targets` scores the same target samples at all horizons and
includes a free simulation for recursive models only. `align=:origins` uses the same forecast origins
instead. Rows are ordinary named tuples, so `DataFrame(rows)` or any other
Tables.jl consumer works. Before comparing two numbers, check that `trial`,
`output`, `first_target`, `last_target` and `mode` agree. Errors in different
units must not be averaged.

[`tune`](@ref) accepts the same `plans` for its `:prediction` and `:horizon`
objectives.

## Read the evidence on any result

Every [`Prediction`](@ref) carries the same information.

| Field | Meaning |
|---|---|
| `mode` | `:replay` uses the supplied inputs as given. `:forecast` uses an issued plan or, for a direct model, measurements available through the origin. Check `evidence` and `input_leads`. |
| `input_leads` | Samples read after the origin, per input. All zero means that no future input was used. |
| `availability` | Declared source of each input, `:unknown` for a bare matrix |
| `evidence` | Support for that declaration: `:plan`, `:record`, `:history` or `:none` |
| `clock_tolerance`, `lateness` | Stored allowance and largest delay accepted because of it, in seconds |
| `warnings` | `:measured_inputs` or `:unknown_inputs` if such an input was read after the origin, `:late_inputs` if a late issue was tolerated |

The availability label of the training data never carries over to new inputs.

## What to check on a plot

With RecipesBase loaded, the prediction recipe draws measurements and
estimates on their own time grids. Small measurement jitter can make these
different. The title identifies the source of any required future inputs.
A cross marks the **measured value** of the first failed target. There is
no forecast value there. The label also identifies an earlier failed step
when one caused the failure. A lone valid prediction gets a marker so that
it is visible even without connecting lines.

For issue-time precision, origin indexing and multiple input channels, see
[Issued inputs, named channels and reproducible tuning](channel_order.md).
