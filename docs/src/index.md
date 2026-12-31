# NonlinearIdentification.jl

**Find the equation behind your measurements, and see how far it can predict on its own.**

You recorded what goes into a machine or a process and what comes out of it. This package turns such recordings into a
short equation that you can read. It offers many possible delays, products and powers, keeps the few that matter (a NARX
model), and then lets the equation predict a recording that it has never seen.

![Three steps. Record the throttle and the noisy speed of a motor. Find the equation, with 3 of 15 possible terms. Let it predict a new run alone.](assets/overview.svg)
![Three steps. Record the throttle and the noisy speed of a motor. Find the equation, with 3 of 15 possible terms. Let it predict a new run alone.](assets/overview-dark.svg)

## Installation

The package is not in the Julia registry yet. With Julia 1.10 or later, install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl")
```

Julia then compiles the package once, which takes two to three minutes.

## A first look

Two simulated runs of a motor. The first one is for the fit, the second one for the test.

```@setup home
using NonlinearIdentification, Random
function motor(id, seed; n=400)
    rng = Xoshiro(seed)
    throttle = repeat(rand(rng, 0:0.1:1, n ÷ 10), inner=10)
    speed = zeros(n)
    for k in 2:n
        speed[k] = 0.9speed[k-1] + 2throttle[k-1] - 0.05speed[k-1]^2
    end
    Experiment(speed + 0.05randn(rng, n), throttle, 0.1; id, ynames="speed", unames="throttle")
end
train, test = motor("train", 1), motor("test", 2)
```

```@example home
library = NARX(ylags=1:2, ulags=1:2, basis=PolynomialBasis(2))  # 15 possible terms
model = fit(library, train, FROLS(max_terms=3))                 # keep the best three
```

```@example home
alone = simulate(model, test)      # sees the throttle of the new run, but not the speed
metrics(alone, test)
```

The typical error, `rmse`, is 0.05 and as large as the noise of the simulated sensor. A `fit` of 100 would be perfect. [Your first model](@ref) explains every step.

## What it can do

| ![Prediction error of six possible delays. Only one of them fits.](assets/card-delay.svg)![Prediction error of six possible delays. Only one of them fits.](assets/card-delay-dark.svg) | ![The forecast error grows if the future input is not known.](assets/card-forecast.svg)![The forecast error grows if the future input is not known.](assets/card-forecast-dark.svg) | ![Measured pressure and its forecast, interrupted by a late packet and a stop of the logger.](assets/card-gaps.svg)![Measured pressure and its forecast, interrupted by a late packet and a stop of the logger.](assets/card-gaps-dark.svg) |
|:--|:--|:--|
| **[Find lags and delays](@ref)** on runs that the fit has not seen. | **[Forecast](@ref)** and know which future inputs a score relied on. | **[Load your recordings](@ref)** with gaps, late packets and several machines. |
| ![Estimates of a pole from 40 noisy records. Least squares misses the true value, the fit with a noise model finds it.](assets/card-noise.svg)![Estimates of a pole from 40 noisy records. Least squares misses the true value, the fit with a noise model finds it.](assets/card-noise-dark.svg) | ![Response of a saturating actuator, with the fitted curve through the points.](assets/card-law.svg)![Response of a saturating actuator, with the fitted curve through the points.](assets/card-law-dark.svg) | ![The gain of a plant drops and the running fit follows it.](assets/card-live.svg)![The gain of a plant drops and the running fit follows it.](assets/card-live-dark.svg) |
| **[Correct for a noisy sensor](@ref)**, which pulls a plain fit away from the truth. | **[Fit your own law](@ref)** with physical parameters inside a function that you write. | **[Follow a running process](@ref)** without storing its history. |

Two kinds of models need no equation. One [finds a curve and a memory](@ref "Find a curve and a memory"), such as the characteristic of a valve and the slow process behind it. The other
[describes a system by its response](@ref "Describe a system by its response"), as a Volterra series with kernels that you can draw.

It also handles recordings made [under a controller](@ref "Use recordings from a control loop"), puts
[bands around forecasts](@ref "Say how sure you are") and [saves a model](@ref "Save, plot and connect") as a text file.

## Is it the right tool?

| You want | Take |
|:--|:--|
| a short nonlinear equation from input-output recordings, in discrete time | this package |
| the shape of a curve, such as a saturation, before or behind a linear process | this package, [`Blocks`](@ref) |
| the response of a nonlinear system without an equation, as a Volterra series | this package, [`Volterra`](@ref) |
| a linear model, a state-space model, frequency responses or a controller | [ControlSystemIdentification.jl](https://github.com/baggepinnen/ControlSystemIdentification.jl) and [ControlSystems.jl](https://github.com/JuliaControl/ControlSystems.jl) |
| a differential equation, or states that no sensor measures | [DataDrivenDiffEq.jl](https://docs.sciml.ai/DataDrivenDiffEq/stable/) or [ModelingToolkit.jl](https://docs.sciml.ai/ModelingToolkit/stable/) |
| any formula between columns of a table, without time | [SymbolicRegression.jl](https://github.com/MilesCranmer/SymbolicRegression.jl) |
| the smallest forecast error, whatever the model looks like inside | a neural network or boosted trees, for example with [MLJ.jl](https://github.com/JuliaAI/MLJ.jl) |

In Python, [SysIdentPy](https://sysidentpy.org/) does similar work and has been around for longer.

## How far can you trust it?

The package is young, names may still change, and we have not validated every model yet. We are bringing it into our own
research and will validate it little by little. You are welcome to do the same with your own hardware and to
[tell us how it went](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=validation.md), also if it failed.
[Other tests](@ref) lists what was tried so far, successful or not. Read the rows that are close to your own case before you rely on a model.

## Citing

If the package helps your research, please [cite it](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/CITATION.bib) together with the version that you used.

!!! details "How well is this tested? (synthetic evidence)"
    The motor and the pictures are simulated, so the true answer is known. The levels are explained in [Other tests](@ref "What the levels mean").
