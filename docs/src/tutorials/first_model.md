# Your first model

A motor turns a propeller. You recorded the throttle and the speed, ten times a second, and want an equation that predicts
the speed from the throttle. This page takes you from two recordings to a tested model in five steps.

We simulate the recordings here, because then we know the right answer and can check the result. The drag of the propeller
grows with the square of the speed. The package is not told that.

## 1. Put a recording into an `Experiment`

```@example motor
using NonlinearIdentification, Random, Plots

function motor(id, seed; n=400, noise=0.05)
    rng = Xoshiro(seed)
    throttle = repeat(rand(rng, 0:0.1:1, n ÷ 10), inner=10)  # a new setting every second
    speed = zeros(n)                                         # in 1000 rpm
    for k in 2:n
        speed[k] = 0.9speed[k-1] + 2throttle[k-1] - 0.05speed[k-1]^2
    end
    measured = speed + noise * randn(rng, n)                 # a noisy sensor
    Experiment(measured, throttle, 0.1; id, ynames="speed", unames="throttle")
end

train, test = motor("train", 1), motor("test", 2)
train
```

The output comes first, then the input, then the time between two samples in seconds. With your own data the call is
`Experiment(y, u, 0.1; id="run 1")`, where `y` and `u` are vectors. Give every run a different `id`.
[Load your recordings](@ref) shows tables, several channels and logs with gaps.

```@example motor
plot(train; size=(760, 360))
```

**Keep the second run out of everything that follows.** It is the test, and it only counts if no choice was made with it.

## 2. Offer a library of terms

The next speed can depend on the last speeds and the last throttle settings. We offer two samples of each, and all their
squares and products:

```@example motor
library = NARX(ylags=1:2, ulags=1:2, basis=PolynomialBasis(2))
```

That makes 15 candidates: a constant, `speed[k-1]`, `speed[k-2]`, `throttle[k-1]`, `throttle[k-1]*speed[k-2]` and so on.
Most of them will turn out to be useless. If you already know which terms you want, list them yourself, as
`NARX([Y(1), U(1), Y(1)^2])`.

## 3. Keep the terms that matter

[`FROLS`](@ref) adds one term after another, each time the one that explains most of what is still unexplained:

```@example motor
model = fit(library, train, FROLS(max_terms=3))
```

These are the three terms that made the data, with coefficients close to the true 0.9, 2 and −0.05. The steps of the search:

```@example motor
selectionpath(model)
```

```@setup motor
found = Set(coefnames(model))
@assert found == Set(["speed[k-1]", "throttle[k-1]", "speed[k-1]^2"])
```

## 4. Let the equation run alone

Now the test run. [`simulate`](@ref) gets its first two readings to start from. After that it sees only the
throttle and feeds on its own output, for 40 seconds.

```@example motor
alone = simulate(model, test)
plot(alone, test; yguide="Speed (1000 rpm)")
```

```@example motor
metrics(alone, test)
```

The typical error (`rmse`) is 0.05, as large as the noise of the sensor. `fit` is 100 for a perfect prediction and 0 for one that is no better than the mean speed. A free run is a hard test,
because a wrong equation drifts away.

## 5. Compare with something simpler

A model earns its place only if it beats simpler ones. The simplest forecast repeats the last reading, which is a model
with one known coefficient. The second one is a linear model with the same lags:

```@example motor
last_value = Model(NARX([Y(1)]), train, [1.0])
linear = fit(NARX(ylags=1:2, ulags=1:2), train)

scorecard((; last_value, linear, model), test)
```

The square of the speed makes the difference in the free run. Repeating the last value is useless there, since it never moves.

One step ahead all three look good, because the last reading is already close. Our model is even a little *worse* there than in the free run: each of these forecasts starts from a noisy reading.

```@setup motor
scores = scorecard((; last_value, linear, model), test)
free = Dict(r.model => r.rmse for r in scores if r.evaluation === :simulation)
@assert free["model"] < 0.06 < 3free["model"] < free["linear"] < free["last_value"]
```

### How many terms?

We asked for three terms because we knew the answer. With real data, let the package compare several numbers on runs that
the fit has not seen. [`tune`](@ref) fits on all runs but one, scores the one left out, and repeats that for each run:

```@example motor
runs = [motor("run $i", 10 + i) for i in 1:4]
search = tune([(library, FROLS(max_terms=n)) for n in 1:6], runs)
```

`loss` is the mean `rmse` over the runs that were left out. Among candidates with almost the same loss, take the smallest one.

### What if the sensor is noisier?

A plain fit takes the measured past as exact, and noise pulls its coefficients away from the truth. Here are four runs with six times as much noise:

```@example motor
loud = [motor("loud $i", 20 + i; noise=0.3) for i in 1:4]
fit(library, loud, FROLS(max_terms=3))
```

The terms are right, but 2.2 and −0.059 are not 2 and −0.05. Two changes correct this. `elags` adds noise terms to the library, and [`ELS`](@ref) can fit them:

```@example motor
with_noise = NARX(ylags=1:2, ulags=1:2, elags=1:2, basis=PolynomialBasis(2))
corrected = fit(with_noise, loud, ELS(selector=FROLS(max_terms=3)))
```

```@setup motor
@assert isapprox(coef(corrected)[1:3], [0.9, 2, -0.05]; rtol=0.05) && coefnames(corrected)[2] == "throttle[k-1]" && coef(fit(library, loud, FROLS(max_terms=3)))[2] > 2.15
```

[Correct for a noisy sensor](@ref) shows when this matters most.

## Where to go next

- Real data, with a surprise or two: [What turns a kite?](@ref)
- A log with gaps, late packets and three machines: [A messy log](@ref)
- The ideas behind the words lag, free run and excitation: [How it works](@ref)
- Your own data: [Load your recordings](@ref), then [Choose the terms](@ref)

!!! details "How well is this tested? (synthetic evidence)"
    One simulated motor, whose true equation is known. The examples are no lucky draws: tests repeat them with other runs.
