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

The file is text that you can read, compare and put under version control. It holds the equation, units, sample time and warnings, and no recorded data.
[`load_model`](@ref) returns the same model with the same digits:

```@example connect
load_model(file)
```

A function of your own is saved by name only, so that a file can never run code. Hand it over again when you load:
`load_model(file; registry=Dict(:sat => tanh))`.

## Use a model without Julia

The TOML file has everything that another program needs. The folder
[`examples`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/main/examples) has a reader in plain Python that forecasts from such a file, for models of
products and powers.

## Tables

`Experiment` and [`split_gaps`](@ref) read any [Tables.jl](https://github.com/JuliaData/Tables.jl) source, for example a `DataFrame` or a CSV file, see [Load your recordings](@ref).
Scores go the other way: `DataFrame(scorecard(model, d))`.

## Plots

With [Plots.jl](https://docs.juliaplots.org/stable/), `plot(prediction, record)` draws a prediction over the measurement, one panel per output:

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

The file `examples/juliacontrol.jl` compares a fit here with a state-space model there.

## Names that other packages use too

`fit`, `predict`, `coef`, `coefnames`, `stderror` and `vcov` are the functions of [StatsAPI.jl](https://github.com/JuliaStats/StatsAPI.jl), so there is no conflict with StatsBase.jl,
Distributions.jl or GLM.jl. If one of the short names `Y`, `U` or `E` is in your way, keep them out and use a prefix:

```julia
import NonlinearIdentification as NLI
NLI.fit(NLI.NARX([NLI.Y(1), NLI.U(1)]), d)
```

!!! details "Evidence: implemented"
    Tests save and load models in both precisions, also in another Julia process and in Python, and use the package beside StatsBase.jl and ControlSystemIdentification.jl.
