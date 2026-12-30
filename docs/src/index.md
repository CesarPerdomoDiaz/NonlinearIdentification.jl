# NonlinearIdentification.jl

NonlinearIdentification.jl fits interpretable discrete-time input–output
equations to experimental records. It then tests how far each equation can
predict without help from new measurements.

![Three steps: record a run, find the equation, let it predict a new run alone. Simulated motor.](assets/overview.svg)

That second step matters. A one-step predictor can look accurate because the
sensor supplies its most recent output. In a long simulation the model has to
produce that history itself. This package lets you check both claims with the
same model and the same samples.

Evidence: **implemented**. Tests exercise the features named here.

## Installation

Evidence: **implemented**. Time and disk use from `perf/first_use.jl` on a Ryzen 5 5500 with Windows 11 and Julia 1.13.5, while other programs ran. An idle computer is faster.

If the package is already installed, start `julia --startup-file=no --project=.`
in your analysis project and [run the packaged example offline](five_minutes.md).

Use Julia 1.10 or later and start it in an empty analysis project. The package is young and not in the Julia registry yet.
We have not validated every model yet. We are bringing it into our own research and will validate it little by little, and
[you are welcome](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/CONTRIBUTING.md) to do the same.
[Other tests](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/docs/RESULTS.md) lists what was tried so far, successful or not.

```julia
using Pkg
Pkg.add(url="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl.git")
```

The first `using` after an installation or update compiles the usual calls
once, which took a minute and a half and 63 MB on disk. Later sessions load in about
a second, and a first linear fit with its prediction and scores takes less than another. Other calls still compile on
first use, and a first fit of a `Float32` record for about half a minute.

[Use a separate project](trials.md) explains how to pin an exact commit for a
reproducible analysis. The core depends only on Julia's standard libraries.

## First fit

Evidence: **numerically verified**. The signal has no noise, and the example compares the fit with the known coefficients.

This example recovers the delayed, quadratic response of a sensor. It fits on
the first 80 samples and simulates the rest.

```jldoctest
julia> using NonlinearIdentification

julia> u = sin.((1:120) ./ 5);

julia> y = [0.0; 0.6 .* u[1:end-1] .+ 0.2 .* u[1:end-1].^2];

julia> train = Experiment(y[1:80], u[1:80], 0.1; id="train");

julia> test = Experiment(y[81:end], u[81:end], 0.1; id="test");

julia> terms = [U(1), U(1)^2, constant()]; spec = NARX(terms);

julia> r = design_report(spec, train); (r.rank, r.nterms)
(3, 3)

julia> m = fit(spec, train, FROLS(max_terms=2));

julia> join((terms[step.index] for step in selectionpath(m)), ", ")
"u1[k-1], u1[k-1]^2"

julia> only(m.equations).coefficients ≈ [0.6, 0.2]
true

julia> p = simulate(m, test.u; history=prefix(test, m.warmup));

julia> only(metrics(p, test)).rmse < 1e-10
true
```

Here the three candidate columns are independent and forward selection
drops the intercept. Use `equation(m)` to see the full fitted equation.
The [binary drive example](equations.md) shows how
to read `selectionpath(m)` when two candidates explain the data equally
well. The first test sample supplies lag history and is excluded from scoring.

## Next to a package with the same names

[StatsBase.jl](https://github.com/JuliaStats/StatsBase.jl) also exports `fit`,
`predict` and `fitted`. After two plain `using` lines
Julia reports these three names as undefined. Names that only one package
exports keep working.
Use a short prefix for this package:

```julia
import NonlinearIdentification as NLI

d = NLI.Experiment([0.0, 1.0, 2.5, 1.25], [1.0, 2.0, 0.0, 1.0], 0.1)
m = NLI.fit(NLI.NARX([NLI.Y(1), NLI.U(1)]), d)
NLI.predict(m, d)
```

Or choose which short names belong to this package. This also repairs a
session that already printed the error:

```julia
using NonlinearIdentification: fit, predict
```

`fitted` means something else here. In StatsBase.jl it returns the fitted
values of a model. Here it builds a model from known coefficients, and
`predict(m, d)` gives the one-step values.

## Where to go next

| Goal | Page |
|---|---|
| Compare two equations with a last-value baseline | [Five minutes to a checked forecast](five_minutes.md) |
| Understand the assumptions behind the workflow | [From samples to a dynamical model](introduction.md) |
| Follow a complete analysis with several recordings | [Fit several actuator runs](trials.md) |
| Search for a delay and recognize an uninformative input | [Which delay did we identify?](delays.md) |
| Decide between a known schedule, a replay and a direct model | [Which forecast could I have issued?](choosing_forecasts.md) |
| Forecast with only the inputs known at each origin | [What did the forecast know?](forecasting.md) |
| Interpret an archived single-flight study | [Flight experiment](flight.md) |
| Load data, find gaps and detect clock drift | [Import experiments](records.md) |
| Handle a late sensor and forecast two outputs | [Forecast pressure and flow from a pump log](field_workflow.md) |
| See which targets were dropped and why | [Read a forecast against the logger](field_diagnostics.md) |
| Save the analysis and verify it in a fresh process | [Replay the pump study](field_audit.md) |
| Standardize inside folds and check sampling uncertainty | [Working with experimental signals](experimental.md) |
| Hold out entire rigs during selection and assessment | [Reserve whole units and assess a frozen model](grouped.md) |
| Report coverage and nonissuance for missing visits | [Score complete units and report interruptions](calibration_safety.md) |
| Keep absent rigs in the coverage denominator | [Audit scheduled visits before calibration](visit_roster.md) |
| Cover multiple leads and outputs together | [One forecast band for a whole rig](joint_visit_bands.md) |
| Check whether a reference signal is a credible instrument | [Estimate a law under feedback](feedback.md) |
| Hold out a controller configuration and compare LS with IV | [Identify a plant from closed-loop logs](closed_loop_workflow.md) |
| Update a model from delayed measurements | [Fit a stream without storing its history](streaming.md) |
| Choose lags, dictionaries and an estimator | [Equations and term selection](equations.md) |
| Compare one-step prediction, forecasts and simulation | [Prediction and simulation](prediction.md) |
| Check excitation and predict without a future input plan | [Forecast without future inputs](direct.md) |
| Estimate parameters inside a physical law | [Fitting a physical equation](optimization.md) |
| Model correlated disturbances | [Fitting a model with innovations](innovations.md) |
| Tune a structure and compare it on fresh records | [Validation across experiments](validation.md) |
| Get standard errors for an equation fixed in advance | [Standard errors for a fixed equation](linear_inference.md) |
| Save a model and load it elsewhere | [Saving an equation](persistence.md) |

## Scope of inference

A fitted equation is conditional on the supplied signals, time base and chosen
model class. Excitation, unmeasured state, feedback and sampling delay can make
two different equations observationally indistinguishable. A usable predictor
alone cannot identify a causal mechanism.

All records share one sample grid. Coupled outputs are supported in
deterministic equations. Innovation terms and parametric maps currently need a
single output.

## Related packages

[ControlSystemIdentification.jl](https://github.com/JuliaControl/ControlSystemIdentification.jl)
identifies linear and structured nonlinear models and integrates with
ControlSystems.jl. Prefer it for transfer functions, state-space models and
controller design. [DataDrivenDiffEq.jl](https://docs.sciml.ai/DataDrivenDiffEq/stable/)
discovers equations from data, including differential equations.
[NarmaxLasso.jl](https://github.com/antonior92/NarmaxLasso.jl) is earlier Julia
work on penalized NARMAX estimation. It supports only Julia 0.6. [SysIdentPy](https://sysidentpy.org/) is a
mature NARMAX library for Python. The [matched Julia comparisons](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/comparisons/README.md)
exercise ControlSystemIdentification, CompressedSensing and DataDrivenSparse.
The [workflow guide](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/docs/ecosystem.md)
distinguishes solver checks from measured transfer results.
