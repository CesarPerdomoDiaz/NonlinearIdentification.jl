# Forecast

"The model predicts well" can mean three things. They differ in what the model is allowed to see.

| | Measured output up to | Inputs | Call |
|:--|:--|:--|:--|
| **One step ahead** | the previous sample | up to the previous sample | `predict(m, d)` |
| **`h` steps ahead** | `h` samples ago | also the later ones, if the equation needs them | `predict(m, d; horizon=h)` |
| **Free run** | the first few samples | all of them | `simulate(m, d)` |

```@setup forecast
using NonlinearIdentification, Random, Plots
```

```@example forecast
using NonlinearIdentification, Random

function heater(id, seed; n=300)                # power in, temperature above the room out
    rng = Xoshiro(seed)
    power = repeat(rand(rng, 0:0.25:1, n ÷ 15), inner=15)
    y = zeros(n)
    for k in 2:n
        y[k] = 0.9y[k-1] + 3power[k-1] + 0.2randn(rng)
    end
    Experiment(y, power, 1.0; id, ynames="temperature", yunits="K", unames="power")
end
train, test = heater("train", 1), heater("test", 2)
model = fit(NARX([constant(), Y(1), U(1)]), train)
```

## Which inputs does a forecast need?

```@example forecast
input_requirements(model; horizon=5)
```

To say what happens in five seconds, this equation needs the power of the next four seconds (`leads`). In a recording those values are there, so it is
easy to score a "forecast" that has read the future. The result says so:

```@example forecast
predict(model, test; horizon=5)
```

That is a fair test of the equation. Whether it is a forecast depends on you: did you know the power in advance?

## If the inputs are planned

Say what was known with an [`InputPlan`](@ref). Here the whole schedule was fixed before the run:

```@example forecast
plan = InputPlan(test.u, test.Ts; id=test.id, unames="power", issued_at=-Inf)
predict(model, test; horizon=5, plan)
```

If plans change on the way, give one for each moment, as `(origin=k, issued_at=time, values=[...])`. A plan that is missing or came too late
is an error and never filled in silently.

### Some inputs are planned, others are not

A plan needs a value for every input that the equation reads later. If you do not know one, decide what to assume and write it down. A common choice is that it stays as it is. For a room with a planned heater
and an outside temperature that nobody controls:

```julia
heater = [800.0, 800.0, 0.0, 0.0]                          # planned
outside = fill(d.u[2, k], 4)                               # the last reading, repeated
issue = (origin=k, issued_at=d.timestamps[k], values=[heater'; outside'])
plan = InputPlan([issue], d.Ts; id=d.id, unames=d.unames, uunits=d.uunits, source=[:scheduled, :forecast])
```

The error of the forecast then contains the error of your assumption, which is what you want to know.

## If nobody knows the later inputs

Then fit an equation that jumps straight to the target and uses only what is known at the start. That is a direct model, and `U(1)` means the
last known input:

```@example forecast
direct = fitdirect(NARX([constant(), Y(1), U(1)]), train; horizon=5)
```

```@example forecast
last_value = Model(NARX([Y(1)]), train, [1.0])
scorecard((; last_value, model, direct), test; horizons=5, simulation=false)
```

`model` looks much better, but it was told the later power. The honest number for an unplanned heater is that of `direct`.

```@setup forecast
s = Dict(r.model => r.rmse for r in scorecard((; last_value, model, direct), test; horizons=5, simulation=false))
@assert s["model"] < 0.7s["direct"] && s["direct"] < s["last_value"]
```

A delay in the process helps you. If an input needs five seconds to act, a forecast for five seconds ahead needs no later input at all.
For a direct model write the lags as seen from the start: a delay of `d` samples becomes `U(d - h + 1)` at `h` steps ahead. With `Y(1)` in the equation also
offer all lags up to `U(d)`.

[`compare_direct`](@ref) compares several direct models on held-out runs, and [`assess_direct`](@ref) adds a final test on a group of runs that you name.
[A messy log](@ref) shows it.

## The next value, live

[`forecast`](@ref) goes beyond the last sample of a record:

```@example forecast
now = Experiment(test, 1:100; id="test")          # all that is known at this moment
forecast(direct, now).values
```

```@example forecast
known_at_99 = (origin=100, issued_at=99.0, values=[1.0, 1.0, 0.5, 0.5])
coming = InputPlan([known_at_99], 1.0; id="test", unames="power")
path = forecast(model, now, coming; horizon=5)
path.values[1, 101:105]
```

If your *output* arrives late, for example two samples after it was measured, pass `output_age=2` to `fitdirect` and to `forecast`. A model that would need a
reading that is still on its way is then refused.

## If a forecast runs away

A nonlinear equation can leave the range of its data and diverge. Set `limit`, the largest value that makes sense, in `predict`, `simulate` or `forecast`. A path that
passes it stops there: its `status` is `:diverged`, and its error counts as infinite. The part before is not reported as a success.

!!! details "How well is this tested? (synthetic evidence)"
    The examples are simulated and run whenever this page is built. Tests check that no value after the start of a forecast can reach it.
