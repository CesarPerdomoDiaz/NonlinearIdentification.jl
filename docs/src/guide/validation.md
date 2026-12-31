# Test a model

A model that fits its own data proves little. What counts is a recording that had no say in any choice. This page shows how to
keep one, how to score a model on it, and what to look at besides the error.

The examples use the motor of [Your first model](@ref):

```@example val
using NonlinearIdentification, Random, Plots

function motor(id, seed; n=400)
    rng = Xoshiro(seed)
    throttle = repeat(rand(rng, 0:0.1:1, n ÷ 10), inner=10)
    speed = zeros(n)
    for k in 2:n
        speed[k] = 0.9speed[k-1] + 2throttle[k-1] - 0.05speed[k-1]^2
    end
    Experiment(speed + 0.05randn(rng, n), throttle, 0.1; id, ynames="speed", yunits="krpm",
               unames="throttle")
end
nothing # hide
```

## Hold back whole runs

Put complete runs aside before you look at the data, best from another day or another machine. Do not split one run at random:
neighbouring samples are almost equal, so a model would be tested on what it has just seen.

- `runs`: for fitting, trying and choosing, as often as you like.
- `test`: opened once, at the very end. If you change the model afterwards, you need a new test.

```@example val
runs = [motor("run $i", i) for i in 1:5]
test = motor("test", 99)
nothing # hide
```

## Choose among candidates

[`tune`](@ref) leaves out one run at a time, fits on the others and scores the one left out:

```@example val
linear = NARX(ylags=1:2, ulags=1:2)
library = NARX(ylags=1:2, ulags=1:2, basis=PolynomialBasis(2))
search = tune(["linear" => (linear, LeastSquares()),
               "three terms" => (library, FROLS(max_terms=3)),
               "all terms" => (library, LeastSquares())], runs)
```

All 15 terms of the library win by 0.1 % over the best three of them. That is no win. **If the losses are nearly the same, take the shorter equation**, and fit it to all runs:

```@example val
chosen = fit(library, runs, FROLS(max_terms=3))
```

If several runs belong to one machine or one day, say so with `groups=[...]`, one label per run. They are then left out together. With `refit=true` the search fits its winner to all runs
itself and returns it as `search.model`.

If you have one long recording instead of several runs, see [One long log](@ref).

The loss is the mean `rmse` of a free run on the runs left out. Take `objective=:prediction` for one step ahead, or `objective=:horizon, horizon=5` for five steps.
Choose the one that matches how you will use the model.

The loss of a winner is a little too good, because it won. Report the error on the test run instead.

## Score it

[`scorecard`](@ref) puts models, runs and horizons in one table. Always include the simplest forecast, which repeats the last value:

```@example val
last_value = Model(NARX([Y(1)]), runs, [1.0])
scorecard((; last_value, linear=fit(linear, runs), chosen), test; horizons=[1, 10])
```

- **Later inputs** says where the inputs after the start of a forecast came from. `recorded` means that the model read the measured inputs of the test run. That is
  a fair test of the equation, but not of a forecast. See [Forecast](@ref).
- The rows are ordinary named tuples. `DataFrame(scores)` and `filter(r -> r.horizon === 10, scores)` work.

A model that beats the last value only a little has not learned much.

## Look at what is left

If the model is complete, its one-step errors look like noise: they have no memory and nothing to do with the input. [`diagnostics`](@ref)
computes the correlations, and `band` is the limit that 95 % of them keep in a complete model:

```@example val
function leftover(model)
    r = only(diagnostics(predict(model, test), test; maxlag=10))
    bar(1:10, r.input[1, 2:11]; label="errors with input", xguide="Lag (samples)",
        ylims=(-0.5, 0.5), color=1, linewidth=0)
    hline!([r.band[2], -r.band[2]]; label="95 % band", color=:gray50, linestyle=:dash)
end
plot(plot(leftover(fit(linear, runs)); title="linear", titlefontsize=10),
     plot(leftover(chosen); title="chosen", titlefontsize=10); layout=(1, 2))
```

One bar slightly outside the band is no reason to worry. A clear pattern is: a term or a lag is missing. Noise in the *sensor* also leaves a pattern,
since it enters the lagged outputs. [Correct for a noisy sensor](@ref) deals with that.

## Is one model really better?

With several test runs, compare the errors run by run. [`paired_interval`](@ref) gives an interval for the mean difference:

```@example val
tests = [motor("test $i", 100 + i) for i in 1:8]
rmse(model) = [only(metrics(simulate(model, d), d)).rmse for d in tests]
paired_interval(rmse(chosen), rmse(fit(linear, runs)))
```

The interval lies below zero, so the first model is better on such runs. The level holds for one comparison that you planned beforehand, not
for the best of twenty. With fewer than ten runs, show every single difference too.

```@setup val
interval = paired_interval(rmse(chosen), rmse(fit(linear, runs)))
losses = [h.loss for h in search.history]
@assert interval.upper < 0 && search.best == 3 && losses[2] < 1.005losses[3] < 0.5losses[1]
```

## Before you publish a number

1. How many runs, machines and days are behind it?
2. Which choices were made with the test runs? The right answer is none.
3. What does the simplest forecast score on the same samples?
4. Were later inputs known, planned or recorded?
5. How many runs failed or were left out?

!!! details "How well is this tested? (synthetic evidence)"
    The examples are simulated and run whenever this page is built. For normal differences the interval of [`paired_interval`](@ref) covers the truth as often as it says, also
    with few pairs. For skewed ones it does so less often: 82 % instead of 95 % with 5 pairs from a lognormal distribution, 86.5 % with 20 (10,000 simulated repeats).
