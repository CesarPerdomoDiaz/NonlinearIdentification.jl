# Describe a system by its response

Some systems have no short equation that you know of, but they have a clear response: push the input for a moment, and the output rises and dies away. Two pushes close together do more, or less,
than the sum of both. A **Volterra series** measures exactly that. Its *kernel 1* is the response to one push, and its *kernel 2* says what two pushes add if they meet. No equation is needed, and no choice of terms.

## Fit it

Dye runs through three tanks, one after the other. A pump doses it into the first, and a light sensor watches the last. The sensor saturates: twice the dye takes less than twice the light.

```@example response
using NonlinearIdentification, Random

function dye(id, seed; n=1500)
    rng = Xoshiro(seed)
    pump = repeat(rand(rng, n ÷ 5), inner=5)               # a new setting every five samples
    tank, light = zeros(3), zeros(n)
    for k in 2:n
        tank += 0.2 .* ([pump[k-1]; tank[1:2]] - tank)     # each tank flows into the next
        light[k] = 1 - exp(-1.5tank[3])                    # what the sensor shows
    end
    Experiment(light + 0.01randn(rng, n), pump, 1.0; id, ynames="light", unames="pump")
end
train, test = dye("train", 1), dye("test", 2)

model = fit(Volterra(ulags=1:60, degree=2), train)
```

`ulags=1:60` lets the output remember 60 samples, and `degree=2` allows products of two inputs. That makes 1,890 numbers, from 1,500 noisy samples. Least squares cannot do that. The fit can, because
it expects kernels that die out and change little from one lag to the next. How fast they do so, and how much of the output is noise, it finds in the recording itself. You set nothing.

On a new run the model works like an equation:

```@example response
metrics(simulate(model, test), test)
```

The error is 0.01, as large as the noise of the sensor.

```@setup response
@assert only(metrics(simulate(model, test), test)).rmse < 0.011 && isempty(model.series[1].warnings)
```

## Read the kernels

```@example response
using Plots
plot(model)
```

On the left, one push of the pump shows most after ten samples, and after 40 it is nearly gone. On the right, two pushes that meet add less than their sum: blue is below zero, because the sensor saturates.

[`kernel`](@ref) returns the numbers as arrays, here for a look at the gain. The sum of kernel 1 is the gain: how much the output changes in the long run for a small change of the input, per unit. It depends on where you are:

```@example response
gain(level) = sum(kernel(model, 1; around=level))
[(pump=level, found=round(gain(level); digits=2), truth=round(1.5exp(-1.5level); digits=2)) for level in (0.2, 0.5, 0.8)]
```

The gain falls as the sensor saturates. With `degree=2` it falls in a straight line, and the true one bends, so the middle of the range is right and the ends are only roughly so.

A series is always written around some level of the input. By default this is its mean in the fit, `model.ucenter`, where the data know most. `around=0` gives the form that textbooks use. If the input
never came near zero, that is an extrapolation, and a warning says so.

With several inputs `kernel(model, 2; inputs=(1, 2))` is the response to a push of input 1 that meets one of input 2.

```@setup response
@assert abs(gain(0.2) - 1.5exp(-0.3)) < 0.2 && abs(gain(0.5) - 1.5exp(-0.75)) < 0.05 && abs(gain(0.8) - 1.5exp(-1.2)) < 0.1
```

## Choose the memory and the degree

**Memory:** take it longer than you think the system remembers. The fit finds out where the kernels end, so extra lags cost time but hardly any accuracy. If it is too short, a warning says so. If you know a dead time, start behind it, as
in `ulags=20:100`.

**Degree:** compare on runs that were held back, as with equations. A specification alone is a candidate, and so is an equation:

```@example response
runs = dye.(["run 1", "run 2", "run 3"], 11:13)
candidates = [
    "straight" => Volterra(ulags=1:60, degree=1),
    "with squares" => Volterra(ulags=1:60, degree=2),
    "equation" => (NARX(ylags=1:3, ulags=1:3), LeastSquares()),
]
tune(candidates, runs)
```

```@setup response
@assert tune(candidates, runs).best == 2
```

`degree=3` follows curves that bend both ways, such as a saturation on both sides. It takes two to three times as long and wants more data.

## How sure are the kernels?

The printed model shows the *likely error* of each kernel, relative to its size. In a program it is `model.series[1].uncertainty`. In 48 simulated fits
with noise that is independent from sample to sample the true error was at most 1.3 times this number. In 48 more, with noise that changes slowly, it was more than 1.5 times this number for kernel 2 in 12 fits, and 2.7 times in the worst. It assumes that the system *is* such a series, so it knows nothing of what the series cannot express.

A kernel can be uncertain and the model still predict well. Slow inputs do not show the fine shape of the kernels, and for other slow inputs that shape does not matter.

What helps, in this order:

- **An input that changes often and irregularly, with many different levels.** Random steps are good. With two levels, on and off, no fit can see a square, because the square of 0 or 1 is the same number.
- **An input that covers the range where you will use the model.**
- **More samples.** Four times as many about halve the error.

## Warnings

They are printed with the model and stand in `model.series[1].warnings`:

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:short_memory` | Inputs from before the first lag still act, or the output never forgets. | A longer range of `ulags`. If the series would need more than 2,000 lags, [`downsample`](@ref) first. For an output that never forgets, take a [`NARX`](@ref). |
| `:dependent_errors` | What the model misses follows a pattern. | A longer memory or a higher degree. If both do not help, the system is no such series, see below. |
| `:weak_excitation` | The input moves in too few ways to show the kernels. | Move it more often and more irregularly. Do not read the kernels. |
| `:few_levels` | The input has too few levels for this degree. | More levels, or a lower degree. |
| `:rough_kernel` | The kernels jump from lag to lag, more than the smooth functions can follow. | Fewer lags, or `SmoothDecay(functions=(200, 40, 10))`. If only a few single lags act, a [`NARX`](@ref) with [`FROLS`](@ref) finds them. |

## When not to use it

- **If a short equation does the job.** An equation has a few numbers that you can read and check against physics. It also learns from the last measured output, so its next-step forecast can correct for disturbances. This model never looks at the output.
- **If the system never forgets.** The level of a tank without a drain is the sum of everything that went in. The same holds for a position driven by a speed.
- **If the past decides which way it goes:** play in a gear, magnetic hysteresis, a relay, two positions of rest. In simulated tests with play and with a relay the series missed 27 and 78 % of the output, with the warning `:dependent_errors`.
- **If the curve has a sharp corner**, such as a dead zone or a hard stop. Powers of degree 3 follow it only roughly.
- **Outside the range of the fit.** Powers grow fast. One model of a saturation had a `fit` of 98 within its range and of 0 at twice the input. The prediction then carries `:outside_range`.
- **If it rings.** Kernel 1 can follow a resonance. Kernel 2 is then too fine for the smooth functions: it was off by a third for a system that swings 2.4 times until a third is left, and not found at all for one that swings 8 times.
  Both came with `:rough_kernel`.

To forecast `h` samples ahead it needs the inputs of these samples, unless its lags begin there: `Volterra(ulags=h:60)` forecasts from what is known now.

## Two names

A **Wiener series** is the same series, sorted differently: its parts are independent of each other if the input is white noise. The older methods needed that input. This fit does not, so the package has no
separate Wiener series.

The method is that of Birpoutsoukis, Marconato, Lataire and Schoukens, [Regularized nonparametric Volterra kernel estimation](https://doi.org/10.1016/j.automatica.2017.04.014), 2017. Two things differ. The kernels
are sums of a few smooth functions, so that long memories take seconds. And products that form *before* the memory get functions of their own, because a curve at the input puts its whole kernel on the diagonal.

!!! details "How well is this tested? (synthetic evidence)"
    All examples are simulated, with known kernels. The estimate of kernel 1 was compared with an independently written calculation, and the sums over the kernels with the predictions of the model. The 96 fits had 1,500 samples and noise of 20 % of the output:
    a curve behind or before a slow process, two kinds of inputs, two kinds of noise, and 12 repeats of each. No recording of a real machine has tested this yet.
