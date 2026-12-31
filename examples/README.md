# Examples

The [tutorials of the manual](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/tutorials/first_model/) are the place to start. This folder holds two examples that need more than Julia and this package.

## `python_reader`: use a model without Julia

`export.jl` saves two models as text files, and `portable_model.py` forecasts from them with plain Python (3.11 or later, no packages). From the root of the repository:

```sh
julia --project=. examples/python_reader/export.jl export handoff
python examples/python_reader/portable_model.py handoff
```

The reader checks its forecasts against known values. It understands models of constants, lagged signals and their products, with or without scaling, and refuses all others.

## `juliacontrol`: next to a state-space model

`compare.jl` fits the same simulated actuator with this package and with the nonlinear state-space estimator of [ControlSystemIdentification.jl](https://github.com/baggepinnen/ControlSystemIdentification.jl):

```sh
julia --project=examples/juliacontrol -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=examples/juliacontrol examples/juliacontrol/compare.jl
```
