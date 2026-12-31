# Save, plot and connect

## Save a model

```@example connect
using NonlinearIdentification, Plots

channels = (ynames="speed", yunits="m/s", unames="throttle")
d = Experiment([0.0, 1.0, 2.5, 1.25], [1.0, 2.0, 0.0, 1.0], 0.1; channels...)
model = fit(NARX([Y(1), U(1)]), d)

file = joinpath(mktempdir(), "speed.toml")
save_model(file, model)
print(read(file, String))
```

The file is text that you can read, compare and put under version control. It holds the equation, units and sample time, and no recorded data. The warnings of `ELS`, `fitiv` and `fitmap` belong to their result and are not in the file, so note them.
[`load_model`](@ref) returns the same model with the same digits:

```@example connect
load_model(file)
```

A function of your own is saved by name only, so that a file can never run code. Hand it over again when you load:
`load_model(file; registry=Dict(:sat => tanh))`.

!!! warning "The printed model is rounded"
    The console shows four digits. If you want to calculate with the equation elsewhere, take the numbers from the file, from `coef(model)` or from `equation(model)`. When terms nearly cancel, as in `1.897y[k-1] - 0.897y[k-2]`, four digits
    are not enough.

## Use a model without Julia

The TOML file has everything that another program needs. The folder
[`examples`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/main/examples) has a reader in plain Python that forecasts from such a file, for models of
products and powers.

## Tables

`Experiment` and [`split_gaps`](@ref) read any [Tables.jl](https://github.com/JuliaData/Tables.jl) source, for example a `DataFrame` or a CSV file, see [Load your recordings](@ref).
Everything goes the other way too: `DataFrame(scorecard(model, d))`, `DataFrame(prediction)` and `DataFrame(record)`.

## Plots

With [Plots.jl](https://docs.juliaplots.org/stable/), `plot(record)` draws every channel of a recording, and `plot(prediction, record)` a prediction over the measurement. `plot!(prediction)` adds another one:

```@example connect
u = sin.(0:0.1:20)
y = [0.0; accumulate((y, u) -> 0.5y + u, u[1:end-1])]
long = Experiment(y, u, 0.1; channels...)
plot(simulate(model, long), long; xguide="Time (s)")
```

## JuliaControl

With [ControlSystemIdentification.jl](https://github.com/baggepinnen/ControlSystemIdentification.jl) loaded, records convert both ways: `iddata(d)` and `Experiment(data; id="run 1")`. A linear model
becomes a transfer function by hand. For ``y_k = a\,y_{k-1} + b\,u_{k-1}`` it is

```julia
using ControlSystemsBase
a, b = coef(model)
P = tf([b], [1, -a], model.Ts)
```

The file [`examples/juliacontrol/compare.jl`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/examples/juliacontrol/compare.jl) compares a fit here with a state-space model there.

## Names that other packages use too

`fit`, `predict`, `coef`, `coefnames`, `stderror` and `vcov` are the functions of [StatsAPI.jl](https://github.com/JuliaStats/StatsAPI.jl), so there is no conflict with StatsBase.jl,
Distributions.jl or GLM.jl. [ControlSystemIdentification.jl](https://github.com/baggepinnen/ControlSystemIdentification.jl) has its own `simulate`. With both packages loaded, write `NonlinearIdentification.simulate`. If one of the short names `Y`, `U` or `E` is in your way, keep them out and use a prefix:

```julia
import NonlinearIdentification as NLI
NLI.fit(NLI.NARX([NLI.Y(1), NLI.U(1)]), d)
```

A `Model` is an equation and holds no data, so `nobs`, `r2`, `aic` and `residuals` do not work on it. Take `metrics(predict(model, d), d)` for its errors on a recording and [`innovations`](@ref)`(model, d)` for the
errors one by one.

!!! details "How well is this tested? (implemented)"
    Tests save and load models in both precisions, also in another Julia process and in Python, and use the package beside StatsBase.jl and ControlSystemIdentification.jl.
