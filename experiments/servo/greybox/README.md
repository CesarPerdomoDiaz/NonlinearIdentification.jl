# Identifying friction under feedback

This opt-in comparison learns **one unknown scalar force law** inside a known spring–mass stage. The deployable simulation estimates the starting motion from position alone and regenerates the saturated controller commands from the planned reference. The separate replay uses measured future forces. All examples here are synthetic training fixtures.

Evidence: **implemented**. The tests use four synthetic training records. This page reports no assessment result.

- [Engineering walkthrough, development results and references](docs/servo_friction.md)
- [Registered protocol](docs/servo_friction_protocol.md)
- [Blind numerical and file contract](docs/servo_verifier.md)

**Nothing here draws an assessment unit or generates a key.** The [stage driver](../servo_batch/README.md) is separate. Consult the [study record](../README.md) for registration and exposure status.

## Reproduce the training check

Run in this directory with a Julia executable on PATH. The commands below load the repository root with a local depot. Set `$julia` directly if it is outside PATH. No registry access or installation is required.

```powershell
$julia = (Get-Command julia.exe).Source
$py = (Get-Command python.exe).Source
$pkg = (Resolve-Path '..\..\..').Path
$env:JULIA_LOAD_PATH = "$pkg;@;@stdlib"
$env:JULIA_DEPOT_PATH = Join-Path (Get-Location) 'depot'
$env:JULIA_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:JULIA_PKG_OFFLINE = 'true'
$env:TEMP = $env:TMP = (Get-Location).Path
& $julia --startup-file=no --project=. -O1 --compiled-modules=no test/servo_friction.jl
& $julia --startup-file=no --project=. -O1 --compiled-modules=no examples/servo_training.jl --export-training
& $py -B test/verify_servo_training.py
& $py -B test/servo_prefix.py
```

Omit `--export-training` for a printed report only. The flag writes development-only TSV files under `logs/training_inputs` and `logs/training_outputs`. Python uses only its standard library. In a package checkout use that checkout as the active project, keep the default load path and point `$py` at a Python 3 interpreter. The examples require only NonlinearIdentification and Julia standard libraries.

## Fit, freeze and issue

The following example works entirely with the development fixture. The modeling modules are independent of its simulator. Real deployment requires validating the clock, force calibration, controller, state initialization, assignment and mechanical assumptions for that application.

```julia
include("examples/servo_training.jl")
include("examples/servo_scores.jl")
X = ServoExchange
train = ServoTraining.training()
bytes = X.training_text(ServoTraining.observed(train))
training_sha = X.digest(bytes)
fit = X.calibrate(bytes; training_sha)
@show [(f.kind, f.status, f.best, f.info) for f in fit.fits]

# This illustration uses one of the calibration records again.
d = first(train)
origin = ServoFriction.Origin(d.y[1:7], d.u[1:7])
plan = X.plan_text(d.id, origin, ServoTraining.CTRL, d.r[8:end])
plan_sha = X.digest(plan)
issued = X.issue(fit.model, plan; training_sha, model_sha=fit.model_sha, plan_sha)
pin = (training=training_sha, model=fit.model_sha,
       plan=plan_sha, receipt=X.digest(issued))

# Only a scorer should receive later measurements and the force oracle.
report = ServoScores.score(fit.model, plan, issued, pin,
                           d.y[8:end], d.u[8:end]; truth=ServoTraining.truth)
@show [(x.method, x.status, x.metrics) for x in report]
```

An actual blinded comparison requires externally recorded commitments in the sequence specified by the protocol. Computing all hashes in a single process, as above, checks arithmetic and bytes only. For a verifier, release the standalone blind contract and authorized inputs first. Withhold Julia source, development results, the protocol's generating formula, primary fit outputs and targets as appropriate to the stage. A verifier can test its exchange reader on the development inputs separately.

## What is in which file

The reusable modules are `examples/servo_friction.jl` (plant and estimator), `examples/servo_exchange.jl` (observable training data and forecast receipts) and `examples/servo_scores.jl` (post-issuance diagnostics). `examples/servo_training.jl` is the only fixture generator. The Julia tests cover physics, fit, negative cases and the interface. The independent Python check verifies the development integrator, observed force clock and issued trajectories using a direct integral of each tabulated force and bisection on next position. It uses the frozen coefficients and checks both force-error grids. Independent refitting and blind verification remain separate steps. A prefix audit compares three state initializers using the same four records.

These exercises are opt-in. Work from a disposable copy so that test exports and compiled caches stay outside the source tree.
