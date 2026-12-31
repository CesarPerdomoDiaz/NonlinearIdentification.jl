# Describe a system by its response

Some systems have no short equation that you know of, but they have a clear response: push the input for a moment, and the output rises and dies away. Two pushes close together do more, or less,
than the sum of both. A **Volterra series** describes exactly that. Its *kernel 1* is the response to one small push, and its *kernel 2* says how much two pushes that meet differ from their sum. No equation is needed, and no choice of terms.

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
plot(model; right_margin=14Plots.mm)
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

With several inputs `kernel(model, 2; inputs=(1, 2))` belongs to a push of input 1 that meets one of input 2. The docstring of [`kernel`](@ref) has the formula.

```@setup response
@assert abs(gain(0.2) - 1.5exp(-0.3)) < 0.2 && abs(gain(0.5) - 1.5exp(-0.75)) < 0.05 && abs(gain(0.8) - 1.5exp(-1.2)) < 0.1
```

## Choose the memory and the degree

**Memory:** take it longer than you think the system remembers. The fit finds out where the kernels end, so extra lags at the end cost time but hardly any accuracy. If the memory is too short, a warning usually says so. If the output
starts to react only after a dead time, begin behind it, as in `ulags=20:100`. Empty lags at the beginning make kernel 2 much less accurate.

**Degree:** compare on runs that were held back, as with equations. An equation can take part too:

```@example response
runs = dye.(["run 1", "run 2", "run 3"], 11:13)
candidates = [
    "straight" => Volterra(ulags=1:60, degree=1),
    "with squares" => Volterra(ulags=1:60, degree=2),
    "equation" => (NARX(ylags=1:3, ulags=1:3, elags=1:3), ELS()),
]
tune(candidates, runs)
```

```@setup response
@assert tune(candidates, runs).best == 2
```

`degree=3` follows curves that bend both ways, such as a saturation on both sides. It takes two to four times as long. Every further input makes the fit slower too. With 1,500 samples and 100 lags, one input took 2 seconds and four took 4,
or 10 with `degree=3`.

## How sure are the kernels?

The printed model shows the *likely error* of each kernel, relative to its size. In a program it is `model.series[1].uncertainty`. How far can you trust it? In simulated fits
with 1,500 samples it depended on the input and the noise:

| Input | Noise | The true error of a kernel was more than 1.5 times this number in |
|:--|:--|:--|
| changes quickly, or every five or ten samples | independent from sample to sample | 4 of 546 fits, 2 times at worst |
| changes slowly (neighbouring samples correlate by 0.9 or more) | independent from sample to sample | 41 of 348 fits, 5 times at worst. Always kernel 2, and 16 of the 41 had no warning |
| any | changes slowly | 21 of 144 fits, 3.4 times at worst. All of them carried `:dependent_errors` |

So do not read kernel 2 if the input changes slowly.

The number belongs to all inputs together, and the kernel of a weak input can be further off. It also assumes that the system *is* such a series, so it knows nothing of what the series cannot express.

A kernel can be uncertain and the model still predict well. Slow inputs do not show the fine shape of the kernels, and for other slow inputs that shape does not matter.

What helps, in this order:

- **An input that changes often and irregularly, with many different levels.** Random steps are good. With two levels, on and off, no fit can see a square, because the square of 0 or 1 is the same number.
- **An input that covers the range where you will use the model.**
- **More samples.** At best, four times as many halve the error.

## Warnings

They are printed with the model and stand in `model.series[1].warnings`:

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:dependent_errors` | Neighbouring errors are alike. Either the noise changes slowly, or the runs have different levels, or the model misses something: older inputs, a higher degree, or a system that is no such series. | Try a longer memory and a higher degree. If the unexplained part stays large, see the next section. If you know that the noise is slow and no controller was at work, the kernels are fine, but their likely error is too small. |
| `:late_start` | Inputs that are more recent than the first lag act on the output. | Begin `ulags` earlier. If you left them out on purpose, for a forecast, ignore the warning. |
| `:short_memory` | Inputs older than the last lag still act, or the output never forgets, or it drifts. | A longer range of `ulags`. If it takes more than 2,000 lags, [`downsample`](@ref) first. For an output that never forgets, take a [`NARX`](@ref). Subtract a drift that you know. |
| `:feedback` | The errors foretell *later* inputs. A controller computes the input from the output, or the input of the same instant acts. Rarely, much noise on the measured input looks the same. | See [Use recordings from a control loop](@ref). The kernels can only be right if something else, such as a set point, moved the input a lot. |
| `:weak_excitation` | The recording does not show the kernels well. The input moves in too few ways, or the range of lags begins with a long dead time. | Move the input more often and more irregularly, begin `ulags` behind the dead time. Do not read the kernels. |
| `:few_levels` | The input has too few levels for this degree. | More levels. As long as the input keeps to the same levels, the model still predicts. |
| `:rough_kernel` | Kernel 2 or 3 may be finer than its smooth functions. | Do not read it. If only a few single lags act, a [`NARX`](@ref) with [`FROLS`](@ref) finds them. |
| `:variation_ignored` | An input or output moves so little beside its level that it was treated as constant. | Subtract the level before you store or convert the signal. |

## When not to use it

- **If a short equation does the job.** An equation has a few numbers that you can read and check against physics. It also learns from the last measured output, so its next-step forecast can correct for disturbances. This model never looks at the output.
- **If the system never forgets.** The level of a tank without a drain is the sum of everything that went in. The same holds for a position driven by a speed.
- **If a controller computes the input from the output** and nothing else moves it. The fit then finds the controller instead of the system, with the wrong sign. If a set point moves the input a lot, kernel 1 can be right:
  it was off by more than 30 % in one of 135 simulated loops with slow noise of the simplest kind, and more often with other noise. The warning `:feedback` came in every loop that was wrong. Never begin `ulags` at 0 there: the kernels were always wrong, and often without `:feedback`.
- **If the past decides which way it goes:** play in a gear, magnetic hysteresis, a relay, two positions of rest. In simulated tests with play and with a relay the series missed 25 to 40 % and more than 80 % of the output.
- **If the curve has a sharp corner**, such as a dead zone or a hard stop. With `degree=3` it missed a quarter of the output behind a dead zone. If there is only one such curve, [find a curve and a memory](@ref "Find a curve and a memory").
- **Outside the range of the fit.** Powers grow fast. One model of a saturation had a `fit` of 98 within its range, and of 18, 6 and −4 at twice the input in three repeats. The prediction then carries `:outside_range`.
- **If it rings.** Kernel 1 can follow a resonance. Kernel 2 is then too fine for the smooth functions if the curve lies behind the memory: it was off by a third for a system that swings 2.4 times until a third is left, and not found at all
  for one that swings 8 times. Both came with `:rough_kernel`.
- **If the input is measured with much noise, or the system changes** during the recording. Noise on the input makes the kernels too small, with a third of its spread by about a tenth. A gain that doubles half way comes out as something
  between the two.

**One failure that we know has no warning:** a slow part that hides in the noise. In a simulated system 30 % of the gain acted slowly, over 200 samples. With quick random inputs, 10 % noise and 1,500 samples the fit found three quarters of the gain and
reported an error of 1 to 2 %. A longer memory helped only together with more samples. Hold the input for long times now and then, which shows such a part and brings a warning.

To forecast `h` samples ahead the model needs the inputs of these samples. `Volterra(ulags=h:60)` does without them and forecasts from what is known now. It is less accurate, because the last inputs count too, and it warns with `:late_start`.

## Two names

A **Wiener series** is the same series, sorted differently: its parts are uncorrelated if the input is Gaussian white noise. The older methods needed that input. This fit does not, so the package has no
separate Wiener series.

The idea to expect kernels that are smooth and die out comes from Birpoutsoukis, Marconato, Lataire and Schoukens,
[Regularized nonparametric Volterra kernel estimation](https://doi.org/10.1016/j.automatica.2017.04.014), 2017. This version is not theirs in detail. A kernel is a sum of a few smooth functions, and kernel 2 of their products, so long memories stay
affordable: 1,000 lags and 5,000 samples took 20 seconds. Products that form *before* the memory get functions of their own, because a curve at the input puts its whole kernel on the diagonal. And neighbouring errors may be alike.

!!! details "How well is this tested? (synthetic evidence)"
    All examples are simulated, with known kernels. The estimate was compared with an independently written calculation, and the sums over the kernels with the predictions of the model. The 1,038 fits in the table had noise of 10 or 20 % of the
    output, seven kinds of memory, a curve behind or before it, and 8 or 30 repeats of each. Of the 546 in the first row 4 carried a warning without need.
    No recording of a real machine has tested this yet.
