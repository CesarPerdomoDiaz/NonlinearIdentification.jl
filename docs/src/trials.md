# Fit several actuator runs

A scripted voltage drives an actuator at 20 Hz. Can an equation fitted on two
runs reproduce the position in a third run from the initial position alone?
This example generates synthetic CSV logs, includes a fourth run with clock
drift and starts a second Julia process to check the saved model. It uses
only Julia and the package's standard-library dependencies.

Evidence: **synthetic evidence**. Four simulated actuator runs. One is held out and one is rejected for clock drift.

## Use a separate project

For a first offline run, start in a checkout of the repository and choose a
new output directory.

```sh
julia --project=. examples/trials/run.jl outputs/trials
```

For a reproducible analysis, install the package into its own project at an
exact commit. Obtain the revision of the branch covered by this manual.

```sh
git ls-remote https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl.git refs/heads/main
```

Start Julia with `julia --startup-file=no --project=../trial-analysis`, where
`../trial-analysis` is an unused directory beside the checkout. Replace the
placeholder below with the full 40-character hash.

```julia
using Pkg
rev = "FULL_COMMIT_SHA"
Pkg.add(url="https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl.git", rev=rev)
using NonlinearIdentification
info = Pkg.dependencies()[Base.PkgId(NonlinearIdentification).uuid]
@assert info.git_revision == rev
```

Run the example scripts from a checkout of the same commit. Keep the analysis
`Project.toml` and `Manifest.toml`, the Julia version and the commit hash with
your results.

To work offline, replace the URL with the
absolute file URL of a full clone, such as
`file:///C:/research/NonlinearIdentification.jl` on Windows or
`file:///home/research/NonlinearIdentification.jl` on Linux. A ZIP download
contains no Git history and cannot be used this way.

Exit Julia and run the example from the checkout using the analysis project.

```sh
julia --startup-file=no --project=../trial-analysis examples/trials/run.jl ../trial-analysis/results
```

## Audit the clock before fitting

Evidence: **implemented**. Tests confirm that the run with the drifting clock is excluded.

The example uses a three-column numeric CSV with time in seconds, command
in volts and position in millimetres. Its small reader accepts this exact
schema. For arbitrary CSV quoting or missing-value conventions, use a CSV
reader in your analysis project and follow the [import guide](records.md).

```julia
audit = split_gaps(y, u, 0.05; timestamps=t, atol=49e-6, id="train-a",
                   unames=:command, uunits="V", availability=:scheduled,
                   ynames=:position, yunits="mm")
```

Repeat the call for each recording with its own `id` and time vector.
The example permits 49 microseconds of timestamp error. Each interval in
`train-b` exceeds the nominal period by just 2 microseconds. At
sample 26 the accumulated error reaches 50 microseconds. The first
`:clock_drift` entry for that run flags that sample. The study excludes
the entire affected run before fitting. Treating its short fragments as
independent trials could hide a clock mismatch. For a real rig, establish
the tolerance from timing precision and check the clock against an
independent reference before considering a correction.

## Compare the same 75 targets

Evidence: **synthetic evidence**. One simulated test run.

`examples/trials/run.jl` gives the fitter separate records for `train-a`
and `train-c`. Each contributes 79 lagged rows. The fourth record, `test`,
is reserved for evaluation. The one-sample delay was specified before the fit.

```julia
model = fit(NARX([Y(1), U(1), U(1)^2]), train, LeastSquares())
one_step = predict(model, d)
five_step = predict(model, d; horizon=5)
free = simulate(model, d.u; history=prefix(d, 1))
start = five_step.initialization + 1
[only(metrics(p, d; start)).rmse for p in (one_step, five_step, free)]
```

Here `d` is the test record. All scores cover targets 6 through 80. The
first five-step target is 6. The free run still begins at sample 2 and
receives no additional position measurements.

| Mode | Position available for target 6 | Commands used for target 6 | Example RMSE (mm) |
|---|---|---|---:|
| One step | Sample 5 | Sample 5 | 0.008611 |
| Five steps | Sample 1 | Samples 1–5 | 0.027889 |
| Free run | Sample 1 | Samples 1–5 | 0.026648 |

After target 6 the rolling forecast advances its measurement origin. The
free run retains its initial origin. The complete voltage schedule was fixed
before the first sample, so the five-step forecast can use commands 2–5 at
origin 1. In a feedback experiment those future commands might depend on
future measurements. Supplying the realized commands then gives a
conditional replay. Declare the fixed schedule with an [`InputPlan`](@ref) to
score a checked forecast, as in [What did the forecast know?](forecasting.md). The availability label records your assumption. It
cannot determine which inputs were truly available.

## Replay the equation

Evidence: **implemented**. A second process reloads the model and repeats the trajectory. It uses the same package.

The script writes `forecast/model.toml` and `forecast/forecast.toml`. The
second file contains the sample period, the initial position and the command
schedule. The fresh process loads just these two files and writes
`positions_mm.txt`, one simulated position for each sample from 2 through
80. The script checks the Euclidean difference against the original
trajectory with absolute tolerance `1e-12` mm. To repeat the reload, copy
the two TOML files into a new directory and pass that directory to
`examples/trials/reload.jl` in the same project.

Run `julia --project=. test/trials.jl` to check row boundaries, independent
numerical targets, clock rejection and which measurements can affect each
forecast. The [prediction guide](prediction.md) explains how failures and
initialization rows enter scoring.
