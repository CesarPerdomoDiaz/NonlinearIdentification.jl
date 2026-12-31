# Find a curve and a memory

Many systems are bent at one place only. A valve opens late and is fully open early, and what follows is a slow, linear process. Or the process is linear, and the sensor behind it saturates. Such a system consists of
a **curve** without memory and a linear **memory**. This page finds both from a recording. You do not need to know the shape of the curve.

| | The books call it | Example |
|:--|:--|:--|
| `curve=:before` | Hammerstein model | a valve or an actuator that drives a slow process |
| `curve=:after` | Wiener model | a slow process that is seen by a sensor with a bent characteristic |

## Fit it

A valve lets hot water into a tank. Nothing happens up to 20 % of the command, and from 80 % on the valve is fully open:

```@example blocks
using NonlinearIdentification, Random

opening(command) = clamp((command - 0.2) / 0.6, 0, 1)

function tank(id, seed; n=1500)
    rng = Xoshiro(seed)
    valve = repeat(rand(rng, n ÷ 10), inner=10)             # a new command every ten samples
    warm = zeros(n)
    for k in 2:n
        warm[k] = 0.9warm[k-1] + 0.1 * 30opening(valve[k-1])
    end
    Experiment(warm + 0.3randn(rng, n), valve, 1.0; id, ynames="warming", yunits="K", unames="valve")
end
train, test = tank("train", 1), tank("test", 2)

model = fit(Blocks(ulags=1:80, curve=:before), train)
```

`ulags=1:80` lets the output remember 80 samples. The table shows the curve at five points. `plot` draws it with a band of two likely errors, and the memory beside it:

```@example blocks
using Plots
plot(model)
plot!(command -> 30opening(command), 0, 1; subplot=1, color=:black, linestyle=:dash)      # the truth
```

```@setup blocks
@assert only(metrics(simulate(model, test), test)).rmse < 0.36 && isempty(model.series[1].warnings)
@assert maximum(abs(r.output - 30opening(r.input)) for r in curve(model)) < 1.5
```

## Read it

**The curve** is where the output settles if the input stays constant. [`curve`](@ref) returns it as a table, or for the inputs that you ask for:

```@example blocks
curve(model, [0.1, 0.5, 0.9])      # true: 0, 15 and 30 K
```

Read it from right to left, and you know which command gives the output that you want.

**The memory** says how the output gets there. `kernel(model)` returns it, one number for each lag, and the numbers add up to one.

Both come with a likely error: `error` in the table of the curve, one standard deviation, and `model.series[1].uncertainty` for the memory, relative to its size.

On a new run the model works like an equation:

```@example blocks
metrics(simulate(model, test), test)
```

The error is as large as the noise of the sensor, 0.3 K.

## Before or after?

If you do not know where the curve is, let runs decide that the fit has not seen. An equation and a [Volterra series](@ref "Describe a system by its response") can take part:

```@example blocks
runs = tank.(["run 1", "run 2", "run 3"], 11:13)
candidates = [
    "curve before" => Blocks(ulags=1:80, curve=:before),
    "curve after" => Blocks(ulags=1:80, curve=:after),
    "series" => Volterra(ulags=1:80, degree=2),
]
tune(candidates, runs)
```

```@setup blocks
@assert tune(candidates, runs).best == 1
```

The wrong place gives a larger error, and usually the warning `:dependent_errors`. If both places are about equally good, the curve is nearly straight in the range of the recording, or the input moves so slowly that the memory hardly matters.

## What the recording must offer

- **Many different inputs over the whole range.** Between the levels that the input had, the curve is a guess, and its likely error does not say so. Eight levels or more are enough for a smooth curve. If a wide stretch is missing, the warning `:few_levels` usually comes.
- **Enough samples where the curve is steep.** Behind a dead zone the output says nothing while the input is small.
- **An input that changes often,** also within the time that the system remembers.
- **No controller that computes the input from the output,** unless a set point moves the input a lot. See [Use recordings from a control loop](@ref).

How many samples? In simulated fits with four curves (a gentle saturation, a hard stop, a dead zone and a bent line), 60 lags and noise of 15 %, the typical errors were

| Samples | Input and noise | Memory off by | Curve off by | True curve within two likely errors | Right place better on a new run |
|--:|:--|:--|:--|:--|:--|
| 1,500 | quick input, independent noise | 4 % | 2 % | 92 to 95 % of the points | 40 of 40 |
| 1,500 | slow input, or slow noise, or both | 2 to 6 % | 2 to 7 % | 92 to 98 % | 120 of 120 |
| 250 | quick input, independent noise | 7 % | 4 to 6 % | 93 to 94 % | 40 of 40 |
| 250 | slow input, or slow noise, or both | 5 to 16 % | 7 to 44 % | 53 to 93 % | 101 of 120 |

**So a short recording with a slow input or slow noise is not enough.** All fits with slow noise but one carried a warning, but only 9 of the 40 short ones with a slow input and independent noise. In 256 more fits with 1,500 samples and eight kinds of
inputs no warning came without need.

## Warnings

They are the same as those of a Volterra series, see [Warnings and what to do](@ref). Some of them mean something more here:

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:dependent_errors` | The curve is at the other place, or there is more than one curve, or the noise changes slowly. | Try the other place, then [`Volterra`](@ref). |
| `:few_levels` | There is a wide stretch of inputs that the curve hardly saw. | Trust the curve where the input was. |
| `:weak_excitation` | The memory or the curve is uncertain, or fewer than 100 samples lie where the curve is steep. | A longer recording, with more samples in the steep part. |
| `:not_converged` | The curve and the memory had not settled after 100 rounds. | Compare with the other place and with a longer recording. |

## When not to use it

- **If there are two curves,** for example a valve in front and a bent sensor behind. The fit puts everything into one.
- **If the curve depends on the way that led there:** play, hysteresis, a relay. In simulated tests the fit missed a fifth to a third of the output behind a gear with play and more than half behind a relay, nearly always with `:dependent_errors`.
- **If the speed of the system depends on the level.** A full tank that empties faster than an empty one is no curve beside a linear memory. Take a [`NARX`](@ref).
- **If several inputs act.** The model takes one. Take a [`NARX`](@ref) or a [`Volterra`](@ref) series.
- **If the curve jumps or is nearly vertical.** The fit draws a steep but smooth curve there, and its likely error is too small around the jump. Behind the memory a jump also spoils the memory, by a fifth or more in simulated tests. A
  warning comes often, but not always.
- **If you know the formula of the curve.** Then [`fitmap`](@ref) estimates its parameters, see [Fit your own law](@ref).
- **To forecast without later inputs.** Like a Volterra series it reads the inputs up to the forecast, and it never looks at the measured output.

**One failure that we know often has no warning:** a slow part that hides in the noise. In a simulated system 30 % of the gain acted slowly, over 200 samples. With quick random inputs and 10 % noise the fit found three quarters of
the steady output and reported an error of 1 %. Hold the input for long times now and then and take more lags, or compare the curve with the output after a long pause.

A few wild readings of the output can also bend the curve. Take them out before the fit, for example by setting them to `NaN` and cutting the log with [`split_gaps`](@ref), with `min_samples` larger than the number of lags. Every cut costs as many samples as the memory is long.

If the numbers of the memory add up to about zero, as in a sensor that shows only changes, the recording cannot tell the size of the curve and the size of the memory apart, nor their signs. Then `model.series[1].steady` is `false`, and
the printed model says so. The curve has the right shape, perhaps upside down.

!!! details "How well is this tested? (synthetic evidence)"
    All examples are simulated, with known curves and memories. The table counts 320 fits with 5 repeats for each of 64 cases. A test compares the
    prediction with a sum written by hand, and the curve with the output that a constant input leads to.
    No recording of a real machine has tested this yet.
