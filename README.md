<p align="center">
  <img src="docs/src/assets/logo.svg" width="112" alt="Logo of NonlinearIdentification.jl">
</p>
<h1 align="center">NonlinearIdentification.jl</h1>
<p align="center"><strong>Find the equation behind your measurements, and see how far it can predict on its own.</strong></p>
<p align="center">
  <a href="https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/"><img src="https://img.shields.io/badge/docs-dev-blue.svg" alt="Documentation"></a>
  <a href="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/actions/workflows/CI.yml?query=branch%3Amain"><img src="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/actions/workflows/CI.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://github.com/JuliaTesting/Aqua.jl"><img src="https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg" alt="Aqua QA"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

You recorded what goes into a machine or a process and what comes out of it. NonlinearIdentification.jl turns such recordings into a short
equation that you can read. It offers many possible delays, products and powers, keeps the few that matter (a NARX model), and then lets the
equation predict a recording that it has never seen.

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/overview-dark.svg"><img src="docs/src/assets/overview.svg" alt="Three steps. Record the throttle and the noisy speed of a motor. Find the equation, with 3 of 15 possible terms. Let it predict a new run alone, where it lies on top of the measured speed."></picture>
</p>

## Example

A motor turns a propeller. The drag grows with the square of the speed, but the package does not know that. It gets 40 seconds of noisy
readings and a library of 15 possible terms.

```julia
using NonlinearIdentification, Random

# A simulated motor with a propeller. Its drag grows with the square of the speed.
function motor(id, seed; n=400)
    rng = Xoshiro(seed)
    throttle = repeat(rand(rng, 0:0.1:1, n ÷ 10), inner=10)     # a new setting every second
    speed = zeros(n)                                            # in 1000 rpm
    for k in 2:n
        speed[k] = 0.9speed[k-1] + 2throttle[k-1] - 0.05speed[k-1]^2
    end
    Experiment(speed + 0.05randn(rng, n), throttle, 0.1; id, ynames="speed", unames="throttle")
end
train, test = motor("train", 1), motor("test", 2)

# Offer 15 terms: two lags of speed and throttle, their squares and products. Keep the best three.
library = NARX(ylags=1:2, ulags=1:2, basis=PolynomialBasis(2))
model = fit(library, train, FROLS(max_terms=3))
```

```text
Model with 3 terms, sampled every 0.1 s (coefficients rounded)
  speed[k] = 0.8987 * speed[k-1] + 1.992 * throttle[k-1] - 0.04928 * speed[k-1]^2
```

These are the three terms that made the data, with coefficients close to the true 0.9, 2 and −0.05. Now a new run. After the first readings
the equation sees the throttle and never again the speed:

```julia
alone = simulate(model, test)
metrics(alone, test)            # typical error 0.05, as large as the noise of the sensor
```

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/motor-dark.svg"><img src="docs/src/assets/motor.svg" alt="The found equation lies on top of the measured speed for 40 seconds. A linear model with the same lags misses the high and the low speeds."></picture>
</p>

Is your sensor noisier? Then add [noise terms](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/noise/) with `elags`. In
[this example](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/noise/#Find-the-terms-at-the-same-time) they cut the error to a fifteenth.

## What it can do

<table>
  <tr>
    <td width="280" valign="top"><a href="https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/lags/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-delay-dark.svg"><img width="270" src="docs/src/assets/card-delay.svg" alt="Prediction error of six possible delays. Only one of them fits."></picture></a><br><b>Find a delay.</b> Every candidate is scored on sessions that the fit has not seen.</td>
    <td width="280" valign="top"><a href="https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/forecasts/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-forecast-dark.svg"><img width="270" src="docs/src/assets/card-forecast.svg" alt="The forecast error grows if the future input is not known."></picture></a><br><b>Forecast.</b> Each score says which future inputs it relied on.</td>
    <td width="280" valign="top"><a href="https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/tutorials/pump_log/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-gaps-dark.svg"><img width="270" src="docs/src/assets/card-gaps.svg" alt="Measured pressure and its forecast, interrupted by a late packet and a stop of the logger."></picture></a><br><b>Use real logs.</b> With gaps, late packets, restarts and several machines.</td>
  </tr>
  <tr>
    <td width="280" valign="top"><a href="https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/noise/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-noise-dark.svg"><img width="270" src="docs/src/assets/card-noise.svg" alt="Estimates of a pole from 40 noisy records. Least squares misses the true value, the fit with a noise model finds it."></picture></a><br><b>Correct for sensor noise.</b> It pulls a plain fit away from the truth.</td>
    <td width="280" valign="top"><a href="https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/physical_laws/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-law-dark.svg"><img width="270" src="docs/src/assets/card-law.svg" alt="Response of a saturating actuator, with the fitted curve through the points."></picture></a><br><b>Fit your own law.</b> Estimate parameters inside a function that you write.</td>
    <td width="280" valign="top"><a href="https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/streaming/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-live-dark.svg"><img width="270" src="docs/src/assets/card-live.svg" alt="The gain of a plant drops and the running fit follows it."></picture></a><br><b>Follow a running process.</b> Update the fit with every sample.</td>
  </tr>
</table>

Two kinds of models need no equation. One finds [a curve and a memory](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/blocks/), such as the characteristic of a valve and the slow process behind it.
The other, a [Volterra series](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/guide/response/), describes a system by its response to one push of the input, and to two that meet.

It works with [DataFrames.jl](https://github.com/JuliaData/DataFrames.jl) and other tables, [Plots.jl](https://github.com/JuliaPlots/Plots.jl) and
[ControlSystemIdentification.jl](https://github.com/baggepinnen/ControlSystemIdentification.jl), and it loads in under a second.

## Installation

With [Julia](https://julialang.org/downloads/) 1.10 or later:

```julia
using Pkg
Pkg.add(url="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl")
```

Julia then compiles the package once, which takes two to three minutes.

## Documentation

**[Read the manual](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/)**, for example

- [Your first model](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/tutorials/first_model/), in five steps
- [What turns a kite?](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/tutorials/kite/), a law from a real flight recording
- [Is it the right tool?](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/#Is-it-the-right-tool?), and which package to take instead

## Other tests

The motor is an easy case. We also tried the package on recordings of batteries, motors, water tanks, a steering mirror and a kite, and on many
simulated systems. Some of these tests succeeded. The voltage of 140 new battery cells, for example, was forecast with an error of 2.5 mV,
against 11 mV for a fitted resistance and 39 mV for repeating the last reading. Others did not. On five public benchmarks with short lags, published linear models beat our
equations in all nine tests.
**[Read all of them carefully](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/results/)** before you rely on the package for something similar.

## Status and validation

The package is young, and names may still change. We have not validated every model yet. We are bringing this tool into our own research, so
we will validate it little by little, and we welcome the community to do the same. Try it on your own hardware and your own recordings, and
[tell us how it went](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=validation.md), also if it failed.

## Contributing

Bug reports, ideas, new methods and results from real systems are all welcome. [Contributing](CONTRIBUTING.md) shows where to start.

## Author and license

NonlinearIdentification.jl is developed by César Perdomo Díaz and released under the [MIT license](LICENSE). The flight recording in the manual is
under CC BY 4.0, see [rights and attribution](NOTICE.md). If you use the package in your research, please [cite it](CITATION.bib).
