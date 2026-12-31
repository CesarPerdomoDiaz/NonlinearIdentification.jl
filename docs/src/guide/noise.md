# Correct for a noisy sensor

A plain fit takes the measured past as exact. If the sensor is noisy, that is wrong, and the fit makes the process look faster than it is.
More data does not help. This page shows the effect and the cure.

```@setup noise
using NonlinearIdentification, Random, Plots, Statistics
```

## The problem

A process that keeps 80 % of its last value, measured with a noisy sensor:

```@example noise
using NonlinearIdentification, Random

function sensor(seed; n=2000)
    rng = Xoshiro(seed)
    u, x = randn(rng, n), zeros(n)
    for k in 2:n
        x[k] = 0.8x[k-1] + u[k-1]
    end
    Experiment(x + 0.8randn(rng, n), u, 1.0; id="run $seed")
end
d = sensor(1)

fit(NARX([Y(1), U(1)]), d)
```

The coefficient of `y1[k-1]` should be 0.8. It is too small, and it stays too small with a million samples, because the noise of the last reading is part of the regressor.

## The cure

Add the last error of the model as a term, `E(1)`, and fit with [`ELS`](@ref) (extended least squares):

```@example noise
result = fit(NARX([Y(1), U(1), E(1)]), d, ELS())
```

Now it is right, and the table has standard errors. Over many recordings:

```@example noise
seeds = 1:60
plain = [coef(fit(NARX([Y(1), U(1)]), sensor(s)))[1] for s in seeds]
corrected = [coef(fit(NARX([Y(1), U(1), E(1)]), sensor(s), ELS()))[1] for s in seeds]
histogram(plain; label="least squares", bins=0.6:0.005:0.85, linewidth=0, xguide="Estimated coefficient of y1[k-1]")   # hide
histogram!(corrected; label="with noise term", bins=0.6:0.005:0.85, linewidth=0)                    # hide
vline!([0.8]; label="truth", color=:black, linestyle=:dash)                                         # hide
```

```@setup noise
@assert mean(plain) < 0.75 && abs(mean(corrected) - 0.8) < 0.002
```

## Find the terms at the same time

If you do not know the other terms either, offer a library with noise terms, `elags`, and let [`FROLS`](@ref) choose among the others. The example is a mass on a spring that gets stiffer
the more it is stretched. The noise of the position sensor is less than 2 % of the movement:

```@example noise
function spring(id, seed; n=600, noise=0.005)
    rng = Xoshiro(seed)
    force = repeat(2 .* rand(rng, n ÷ 5) .- 1, inner=5)
    x, v, position = 0.0, 0.0, zeros(n)
    for k in 1:n
        position[k] = x
        for _ in 1:20                                          # 0.05 s in small steps
            v += 0.0025 * (6force[k] - 0.6v - 9x - 30x^3)
            x += 0.0025v
        end
    end
    measured = position + noise * randn(rng, n)
    Experiment(measured, force, 0.05; id, ynames="position", unames="force")
end
runs, test = [spring("run $i", i) for i in 1:4], spring("test", 9)

library = NARX(ylags=1:2, ulags=1:2, elags=1:2, basis=PolynomialBasis(3))
candidates = ["$n terms" => (library, ELS(selector=FROLS(max_terms=n))) for n in 3:8]
search = tune(candidates, runs; refit=true)
```

Now the same search without noise terms, and both winners alone on the test run:

```@example noise
without = NARX(ylags=1:2, ulags=1:2, basis=PolynomialBasis(3))
plain_candidates = ["$n terms" => (without, FROLS(max_terms=n)) for n in 3:8]
plain_search = tune(plain_candidates, runs; refit=true)

part = Experiment(test, 1:300)
plot(part.timestamps, part.y[1, :]; label="measured", color=:gray60)
plot!(simulate(plain_search, part); label="without noise terms", color=2)
plot!(simulate(search, part); label="with noise terms", color=1, yguide="Position")
```

```@example noise
error_of(result) = only(metrics(simulate(result, test), test)).rmse
(with_noise_terms = error_of(search), without = error_of(plain_search))
```

```@setup noise
@assert error_of(search) < 0.01 && error_of(plain_search) > 0.05
```

The noise itself is 0.005, so the first equation is nearly perfect. The second one is no good. Nothing warned of it, and one step ahead it looks fine, with a fifth of the error of the last value. In eight repeats of this example its error was
10 to 39 times that of the first one. **So with a noisy sensor try `elags`.** The price is time: such a search takes seconds to minutes.

**It can fail too, and no warning tells you.** We found two cases:

- **Far more readings than the signal needs.** If the signal hardly moves between two readings, the noise hides what the equation has to see. With ten times as many readings for each swing of this spring the error was 41 to 90 % of the
  spread of the position in all five repeats. With every tenth reading of the same runs it was 1 to 7 %. So also try every fifth or tenth reading, `[Experiment(d, 1:10:length(d)) for d in runs]`, and keep what predicts best alone.
- **A controller.** If the input answers the output, the free run is the wrong judge. In 3 of 12 simulated loops the search lost a term that the equation needs. With `tune(...; objective=:prediction)` all 12 did well. See [Use recordings from a control loop](@ref).

## Which noise terms?

Replace every `Y` in the equation by `Y` minus the noise and multiply out. The rules that follow from this:

| The equation has | Add |
|:--|:--|
| `Y(1)` and `Y(2)` | `E(1)` and `E(2)`, or `elags=1:2` in a library |
| `U(1)*Y(1)` | also `U(1)*E(1)` |
| `Y(1)^2` | also `Y(1)*E(1)` and `E(1)^2` |

This is for noise of the *sensor*. A disturbance inside the process that changes slowly needs more lags of `Y` and `U` instead, see [Say how sure you are](@ref).

If one is missing, a part of the error stays, without a warning. The products matter if the noise is large. `elags` adds the plain terms only, so write the products by hand.

## Read the result

The result stands in for a model, so `predict(result, d)`, `simulate(result, d)` and `save_model(path, result)` work. Look at two fields first:

- `result.converged`. If it is `false`, using the result is an error. Try fewer noise lags or a longer record.
- `result.warnings`. The three that matter most:

| Warning | What to do |
|:--|:--|
| `:undetermined_coefficients` | The model has more lags than the data can pin down. Its predictions are fine, its coefficients mean nothing. Take one lag less of `Y`, `U` and `E`. |
| `:possible_noninvertibility` | The noise terms can blow up on another record. Do not predict with them. The other coefficients are still the corrected ones. |
| `:start_follows_input` | Many short runs with an input that repeats itself. The standard errors are too small. Use one long run. |

[Warnings and what to do](@ref) lists the others.

**After a gap the first forecasts are worse.** The noise terms need the last errors, and at the start of every recording and after every gap these are unknown and taken as zero. The effect dies out after a while, a long
while if the process is slow. Score a model with `start`, as in `metrics(p, d; start=50)`, and do not trust the first forecasts after a gap.

## How good are the standard errors?

In simulations with 57 kinds of recordings, intervals of ±1.96 standard errors held the true coefficients of the process in 92.5 to 97 % of the fits. In a single
short experiment (a step, a ramp, a cold start) it was only 88.8 to 93.4 %, so treat them as a little too narrow there. They fail with many short runs and an input
that repeats itself, and with many gaps under a PI controller. The first case has a warning, the second often has none.

They also assume that you fixed the terms beforehand. After a search among many models they are too small.

## Other ways

- **Fit the free run instead.** `refine(model, runs)` changes the coefficients until the free run fits best. With noise only in the sensor this is right as well. With noise *inside the process* it is wrong if the
  equation is not linear or if a controller ran, and it says nothing about it. See the table in [Use recordings from a control loop](@ref).
- **Use instruments.** If a controller ran and its set point was recorded, see [Use recordings from a control loop](@ref).

If the noise terms carry `:possible_noninvertibility`, predict with the other terms alone: `Model(NARX(terms), d, coefficients)` with the terms and coefficients that are no `E` terms.

`ELS` needs a single output. With several, fit one at a time and pass the others as inputs.

!!! details "How well is this tested? (synthetic evidence)"
    Simulated recordings with known coefficients: 57 kinds with 1,000 repeats each. The conditions were written down before the count and met, except for a stricter form of one
    of them. The numbers are on the page
    [Innovations](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/innovations.md#how-well-are-the-coefficients-determined) of the branch `research`.
    No recording of a real machine has tested this yet.
