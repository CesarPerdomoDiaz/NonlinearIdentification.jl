# Correct for a noisy sensor

A plain fit takes the measured past as exact. If the sensor is noisy, that is wrong, and the fit makes the process look faster than it is.
More data does not help. This page shows the effect and the cure.

```@setup noise
using NonlinearIdentification, Random, Plots, Statistics
```

## The problem

A process with a pole at 0.8, measured with a noisy sensor:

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
histogram(plain; label="least squares", bins=0.6:0.005:0.85, linewidth=0, xguide="Estimated pole")   # hide
histogram!(corrected; label="with noise term", bins=0.6:0.005:0.85, linewidth=0)                    # hide
vline!([0.8]; label="truth", color=:black, linestyle=:dash)                                         # hide
```

```@setup noise
@assert mean(plain) < 0.75 && abs(mean(corrected) - 0.8) < 0.002
```

A noisy sensor needs as many `E` lags as the equation has `Y` lags: with `Y(1)` and `Y(2)` add `E(1)` and `E(2)`.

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

## How good are the standard errors?

In simulations with 57 kinds of recordings, intervals of ±1.96 standard errors held the true coefficients of the process in 92.5 to 97 % of the fits. In a single
short experiment (a step, a ramp, a cold start) it was only 88.8 to 93.4 %, so treat them as a little too narrow there. They fail with many short runs and an input
that repeats itself, and with many gaps under a PI controller. The first case has a warning, the second often has none.

They also assume that you fixed the terms beforehand. After a search among many models they are too small.

## Other ways

- **Fit the free run instead.** `refine(model, runs)` changes the coefficients until the free run fits best. With noise only in the sensor and no controller this
  is right as well. With noise inside the process it is wrong.
- **Use instruments.** If a controller ran and its set point was recorded, see [Use recordings from a control loop](@ref).

`ELS` needs a single output. With several, fit one at a time and pass the others as inputs.

!!! details "Evidence: synthetic evidence"
    Simulated recordings with known coefficients: 57 kinds with 1,000 repeats each. The conditions were written down before the count and met, except for a stricter form of one
    of them. The numbers are on the page
    [Innovations](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/innovations.md#how-well-are-the-coefficients-determined) of the branch `research`.
    No recording of a real machine has tested this yet.
