<p align="center">
  <img src="docs/src/assets/logo.svg" width="112" alt="Logo of NonlinearIdentification.jl">
</p>
<h1 align="center">NonlinearIdentification.jl</h1>
<p align="center"><strong>Find the equation behind your measurements, and see how far it can predict on its own.</strong></p>
<p align="center">
  <a href="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/actions/workflows/ci.yml"><img src="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/actions/workflows/ci.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="docs/src/index.md"><img src="https://img.shields.io/badge/docs-manual-blue.svg" alt="Manual"></a>
  <a href="https://github.com/JuliaTesting/Aqua.jl"><img src="https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg" alt="Aqua QA"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

> [!NOTE]
> This branch holds the studies, benchmarks and protocols, together with the version of the package that they used. It stays as it is.
> The package itself is on the branch [`main`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl), and this is its
> [manual](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/).

NonlinearIdentification.jl turns recordings of a machine or a process into short equations that you can read. You give it the inputs
and outputs that you measured. It picks the few terms that matter among many possible delays, products and powers, and fits them (a NARX
model). Then it lets the equation predict a recording that it has never seen.

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/overview-dark.svg"><img src="docs/src/assets/overview.svg" alt="Three steps. Record the throttle and the noisy speed of a motor. Find the equation, with 3 of 15 possible terms. Let it predict a new run alone, where it lies on top of the measured speed."></picture>
</p>

Evidence: **implemented**. Tests exercise everything that is named here. The pictures show simulated data, so the true answer is known.

## Capabilities

<table>
  <tr>
    <td width="280" valign="top"><a href="docs/src/delays.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-delay-dark.svg"><img width="270" src="docs/src/assets/card-delay.svg" alt="Prediction error of six possible delays. Only one of them fits."></picture></a><br><b>Find a delay.</b> Every candidate is scored on sessions that the fit has not seen.</td>
    <td width="280" valign="top"><a href="docs/src/forecasting.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-forecast-dark.svg"><img width="270" src="docs/src/assets/card-forecast.svg" alt="The forecast error grows if the future input is not known."></picture></a><br><b>Forecast honestly.</b> Each score says which future inputs it relied on.</td>
    <td width="280" valign="top"><a href="docs/src/field_workflow.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-gaps-dark.svg"><img width="270" src="docs/src/assets/card-gaps.svg" alt="Measured pressure and its forecast, interrupted by a late packet and a stop of the logger."></picture></a><br><b>Use real logs.</b> Gaps, late packets, drifting clocks and several machines are reported, not hidden.</td>
  </tr>
  <tr>
    <td width="280" valign="top"><a href="docs/src/innovations.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-noise-dark.svg"><img width="270" src="docs/src/assets/card-noise.svg" alt="Estimates of a pole from 40 noisy records. Least squares misses the true value, the fit with a noise model finds it."></picture></a><br><b>Correct for sensor noise.</b> Noise pulls a plain fit away from the truth. A model of the noise brings it back.</td>
    <td width="280" valign="top"><a href="docs/src/optimization.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-law-dark.svg"><img width="270" src="docs/src/assets/card-law.svg" alt="Response of a saturating actuator, with the fitted curve through the points."></picture></a><br><b>Fit your own law.</b> Estimate physical parameters inside a function that you write.</td>
    <td width="280" valign="top"><a href="docs/src/streaming.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/card-live-dark.svg"><img width="270" src="docs/src/assets/card-live.svg" alt="The gain of a plant drops and the running fit follows it."></picture></a><br><b>Follow a running process.</b> Update the fit with every sample, without storing the history.</td>
  </tr>
</table>

It also compares models on whole runs, days or machines that were held back, fits recordings made [under a controller](docs/src/feedback.md),
puts [bands around forecasts](docs/src/grouped.md), and [saves a model](docs/src/persistence.md) as a text file. The core needs only Julia's
standard libraries. Tables.jl, Plots.jl and ControlSystemIdentification.jl work with it if you have them.

## Installation

You need Julia 1.10 or later, which you can [download here](https://julialang.org/downloads/).

```julia
using Pkg
Pkg.add(url="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl.git")
```

The first `using` compiles the package, which takes a minute or two.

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
println(equation(model; sigdigits=3))

# A new run. After the first readings the equation sees the throttle and never again the speed.
alone = simulate(model, test.u; history=prefix(test, model.warmup))
println("typical error ", round(only(metrics(alone, test)).rmse; digits=2))
```

```text
speed[k] = 0.899 * speed[k-1] + 1.99 * throttle[k-1] - 0.0493 * speed[k-1]^2
typical error 0.05
```

These are the three terms that made the data, with coefficients close to the true 0.9, 2 and −0.05. On the new run the equation is off by as
much as the sensor noise, and no more. A linear model with the same lags misses the high and the low speeds:

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/motor-dark.svg"><img src="docs/src/assets/motor.svg" alt="The found equation lies on top of the measured speed for 40 seconds. A linear model misses the extremes."></picture>
</p>

Evidence: **synthetic evidence**. One simulated motor, whose true equation is known.

Try the [five-minute tutorial](docs/src/five_minutes.md) next, or [a pump with gaps, late packets and three rigs](docs/src/field_workflow.md).

## Documentation

- [Manual](docs/src/index.md), with a page for every topic
- [Identification basics](docs/src/introduction.md), the mathematics step by step
- [Examples](examples), short programs that run without any download
- [Which Julia package for which task](docs/ecosystem.md), also where another one suits better

## Other tests

The motor is an easy case. We also tried the package on recordings of batteries, motors, water tanks, a steering mirror and a kite, and on many
simulated systems. Some of these tests succeeded and others did not. **[Read all of them carefully](docs/RESULTS.md)** before you rely on the
package for something similar.

## Status and validation

The package is young, and names may still change. We have not validated every model yet. We are bringing this tool into our own research, so
we will validate it little by little, and we welcome the community to do the same. Try it on your own hardware and your own recordings, and
[tell us how it went](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=validation.md), also if it failed.

## Contributing

Bug reports, ideas, new methods and results from real systems are all welcome. [Contributing](CONTRIBUTING.md) shows where to start.

## Author and license

NonlinearIdentification.jl is developed by César Perdomo Díaz and released under the [MIT license](LICENSE). The flight data in
`examples/kite` and what was derived from them are under CC BY 4.0, see [rights and attribution](NOTICE.md). If you use the package in your
research, please [cite it](CITATION.bib) together with the commit that you used.
