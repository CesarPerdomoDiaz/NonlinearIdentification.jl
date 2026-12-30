# Saving an equation

Save a fitted equation when you want to run the same model on a new recording.
The portable file uses TOML, so a reader can inspect the lags and coefficients
without running Julia.

Evidence: **implemented**. Tests compare predictions before and after saving, also in a new Julia process.

Saving a model fitted with [`fitdirect`](@ref) wraps this information in a versioned
`NonlinearIdentification.Direct` document with its forecast horizon.
Loading checks each nested term against the origin, then restores a
[`DirectModel`](@ref). Older readers that know only the ordinary equation
format will reject this file. Keep custom basis functions and preprocessing
code alongside it. The comparison history is separate from the fitted model.

```jldoctest
julia> using NonlinearIdentification

julia> d = Experiment([0.,1.,0.4,0.2], [1.,0.,0.,0.], 0.1);

julia> m = fitted(NARX([Y(1), basis(:sat, tanh, U(1))]), d, [0.4, 1.3]);

julia> mktempdir() do folder
           path = joinpath(folder, "equation.toml")
           save_model(path, m)
           restored = load_model(path; registry=Dict(:sat => tanh))
           history = prefix(d, 1)
           a = simulate(m, d.u; history)
           b = simulate(restored, d.u; history)
           isequal(a.values, b.values)
       end
true
```

For a model built entirely from standard terms, use `load_model(path)`.
A custom basis requires an explicit mapping from each saved symbol to a
trusted function. For a fitted parametric map, provide the original function
whose first argument is the parameter tuple. The file supplies its estimated
parameter values. The loader never evaluates source in the file. The
registered functions run during prediction or simulation, so verify their
implementations and keep their versions with the experiment.

## Keep a calibrated band

Evidence: **implemented**. The example runs in the tests of the manual.

`save_model` stores an equation, not the result of [`calibrate_runs`](@ref). Save the model of the
band and write down its half-widths with what they stand for: level, rank, run length, horizon and
the calibration units. In a new session the forecast plus or minus the half-width is the band. Its
ends can differ from those of [`run_interval`](@ref) by rounding.

```jldoctest
julia> using NonlinearIdentification

julia> function bench(i)
           u = sin.((1:80) .* (0.13 + 0.002i))
           y = [0.; 0.; (1 + 0.02sin(i)) .* u[1:end-2]]
           Experiment(y, u, 0.1; id=i)
       end;

julia> b = calibrate_runs((; affine=NARX([constant(), U(1)])), bench.(1:6), bench.(7:25);
                          horizon=2, level=9//10);

julia> note = (; b.level, b.rank, b.samples, b.selection.horizon, b.widths, units=length(b.scores));

julia> mktempdir() do folder
           path = joinpath(folder, "model.toml")
           save_model(path, b.selection.model)
           p = forecast(load_model(path), bench(26); origin=12)
           q = run_interval(b, bench(26); origin=12)
           (p.values[1] - note.widths[1] ≈ q.lower[1], p.values[1] + note.widths[1] ≈ q.upper[1])
       end
(true, true)
```

The checks of [`run_interval`](@ref) are gone then: a run that was used for the calibration, or an origin
beyond the calibrated length, raises no error.

## What survives a round trip

Evidence: **implemented**. Tests save and reload models in both precisions and compare the stored fields.

Schema 1 stores the sample period, channel order, names, units, input
availability, permissions for current inputs and the full warm-up length.
It records a per-output expression tree, coefficients, selected candidate
indices, rank, condition estimate, stopping reason and any forward selection
trace. Float32 and Float64 retain their precision. A manually specified
or refined equation reports `rank == -1` and `isnan(condition)` because
its current design diagnostics are unknown. A computed rank of zero means
the design has no resolved direction. A rank-deficient design may have an
infinite condition estimate.

Unscaled direct models use wrapper version 1. Version 2 also preserves
physical units and all channel means and scales for a standardized fit.
In both cases the inner equation uses its own training coordinates.
Save the whole direct model to retain its horizon and preprocessing.
For instrumental variables, preserve the instruments and diagnostics
separately. For online estimation, saving a snapshot preserves the equation
but does not preserve the running QR factors. Record external scaling or
filtering separately, along with the full candidate dictionary, split IDs,
optimizer controls, convergence report and package versions. The model file
contains neither the measured series nor the initialization prefix.
Use the prefix of the new recording when replaying it.

Files use schema 1. An equation with an uncertain rank or an ill-conditioned
design, or one that ignored a variation when standardizing, also needs its
`rank_range` and `warnings`, and is written as schema 2.
Both load here. Readers from before December 2026 reject schema 2.

Loading rejects unknown schema versions and fields, inconsistent channels,
insufficient declared history, nonfinite coefficients and missing function
keys. The format limits files to 64 MiB, term trees to 32 levels and a
single function or product to 1,024 arguments. Keep a separate checksum or
signed manifest when the application requires integrity verification.

## Before relying on an export

Follow the [two-process handoff](model_handoff.md) to check a model
against an independent trajectory. Verify [channel order](channel_order.md)
and the horizon even when the file loads successfully. A deliberate edit
to coefficients should create a new model with `fitted` or `refine`.
For a forward-selection fit the loader checks the last step against the
retained coefficients, rank and condition. After `refine`, the selection
trace still describes the original fit. On loading an older refined model,
the reader validates the stored equation rank and condition and marks both
unknown. Keep the original model separately if you need its diagnostics.

A FROLS fit that stopped with `:numerical_failure` retains its last
accepted support and can be saved. Inspect this reason before using
the fit. Earlier readers reject this particular stopping reason. Imported
nonzero coefficients too small to survive conversion to the model's
precision are rejected. Saving a scaled equation checks that the transform
and model name the same channels. These checks do not authenticate a file.
