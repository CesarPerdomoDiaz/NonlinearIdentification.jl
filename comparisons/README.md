# Reproducing an analysis across Julia packages

See [choosing a modelling workflow](../docs/ecosystem.md) for the scope of each comparison and where to take the result next.

Evidence: **numerically verified**. A separate constructor and evaluator check the noiseless shared design. The linked studies carry their own levels.

The [paired actuator study](../experiments/latent/results.md) compares ARX, NARX and JuliaControl PEM after a command frequency change.

| Question | Worked comparison |
|---|---|
| Can two loggers with a broken record, units and a shared calibration error be used together? | [From DataFrames and calibrated channels to a pressure equation](metrology/README.md) |
| Does a fitted thermal law behave the same in an ODE solver and a controller model? | [A physical map with SciML, Optimization and ControlSystemsBase](physical_map/README.md) |
| What changes if the same design goes to different estimators? | [One dictionary and five workflows](#a-two-input-experiment-across-five-julia-workflows) |

## A two-input experiment across five Julia workflows

Run from the package root. The fixture fixes the dictionary, fit rows and test rows. Only the companion route calls the package under test. Other routes use an independent matrix constructor and recursive evaluator.

## Quick arithmetic check

```sh
julia --project=. comparisons/offline.jl
julia --project=. comparisons/run.jl ../matched-local --offline
```

The first command runs standard-library dense least squares and an expensive oracle that solves every candidate extension afresh. The second runs the same oracle and the companion in separate processes. Offline mode explicitly marks the three external workflows as unrun.

## External solvers

Evidence: **implemented**. The three external routes run on one fixed, noiseless fixture.

The three projects pin direct dependencies separately to isolate solver constraints. Use a fresh project-specific depot for archival runs. Installation requires access to General and package artifacts or a populated cache.

```sh
julia --project=comparisons/control -e 'using Pkg; Pkg.instantiate()'
julia --project=comparisons/sparse -e 'using Pkg; Pkg.instantiate()'
julia --project=comparisons/forward -e 'using Pkg; Pkg.instantiate()'
julia --project=. comparisons/run.jl ../matched-all
```

The target directory must be new. Every route runs even if another fails. An error in any selected route makes the combined command return a failure. Keep the route logs, prediction CSVs, status file and generated manifests together. Logs report actual Julia, BLAS and comparator versions. Project pins alone do not record transitive versions. For an isolated check, run e.g. `julia --project=comparisons/sparse comparisons/sparse/run.jl`.

CompressedSensing 1.0.1 cannot be precompiled on current Julia versions because its dependency WoodburyFactorizations overwrites a `LinearAlgebra` method. Pkg reports this during installation. `comparisons/run.jl` therefore loads that route from source. To run it alone on Julia 1.11 or later, use `julia --compiled-modules=existing --project=comparisons/forward comparisons/forward/run.jl`. On Julia 1.10 use `--compiled-modules=no`.

| Route | What the existing implementation supplies | Remaining code in this example |
|---|---|---|
| JuliaControl | Multi-record ARX and lag construction with distinct orders for two inputs | Add cross-products, powers and intercept, fit the expanded matrix by dense LS and implement nonlinear simulation |
| SciML DataDrivenSparse | Sequential thresholded least squares with a fixed physical threshold of 0.05 and zero ridge | Embed each trial manually, transpose the design to features × observations and replay the fitted terms |
| CompressedSensing | Orthogonal least squares using the forward-regression method | Repeat support sizes one to five, difference successive support sets, reconstruct marginal error reduction and replay |
| Companion | Lag construction, named terms, selection path, prediction and simulation | Supply the terms and initialization, then check against the independent evaluator |
| Offline oracle | Standard-library matrix factorization | Build all regressors, refit every extension and replay each equation |

Train on the first two trials after dropping two observations *per trial*. The 457 design rows are in the order y1, y2, u1, u2, v1, u2×v1, y1×v1, y1×u1, u1², v1² and 1. The suffix is the lag in samples. No normalization, centering or automatic intercept is applied. The linear baseline uses the first five columns. The product u2×v1 is a custom interaction between different channels and different instants. The full model uses a common warm-up and all eleven candidates. The test rollout receives both input series and only two initial outputs from trial three. The 243 following samples determine one-step and simulated RMSE. The sparse threshold is specific to this noiseless fixture. A thresholded fit need not agree with greedy selection on real data.

## Conversion and user dynamics

Evidence: **numerically verified**. Both replays are compared with the exact noiseless response.

Use a local copy of the control environment to keep its checked-in project unchanged. These commands create a fresh environment and develop the package from the current checkout.

```sh
julia --project=. -e 'using Pkg; p=abspath("../matched-interop"); mkdir(p); cp("comparisons/control/Project.toml",joinpath(p,"Project.toml")); Pkg.activate(p); Pkg.develop(path="."); Pkg.instantiate()'
julia --project=../matched-interop comparisons/control/roundtrip.jl
julia --project=../matched-interop examples/juliacontrol.jl
```

The extension accepts time-domain `InputOutputData` with a known period. Convert each recording independently using `NI.Experiment(d; id="trial-1")`. When returning via `CSI.iddata(record)`, keep IDs, units, timestamps and availability in a separate table. JuliaControl carries the arrays and period. The extension avoids the orientation heuristic for short matrices. On import it trusts the orientation already stored in the JuliaControl object.

The example observes 1.4 times the latent state. The actuator saturates.
The equation estimates the gain in sensor units. JuliaControl's
`nonlinear_pem` estimates it in state units. Training and validation use
the same frequencies. Only the phase of the first sinusoid changes.
Both models start at the known zero reset and score samples 2–240 after
applying the sensor map. Neither uses subsequent validation outputs.
On Julia 1.13.5 their RMSEs were 3.93 × 10⁻¹⁶ and 2.03 × 10⁻¹⁴.
The filter covariances were chosen explicitly for this noiseless example.
The state can be recovered exactly by dividing the measurement by 1.4.
This checks coordinate conversion and replay. It cannot rank estimators
for noisy hidden states or new excitation bands.

## Optional source-level numerical audit

Evidence: **implemented**. The harness runs selected upstream methods. This page reports no result from it.

When package resolution is unavailable, individual upstream methods can be tested independently. The [source inventory](kernel_sources.toml) identifies each repository, release tag, file path and exact Git blob. Keep the third-party source cache outside this project. The following commands fetch publicly readable files, then run selected definitions after verifying every blob. Inspect the sources before running them. The second command also works with a cache prepared on a different host.

```sh
julia --startup-file=no --compiled-modules=no comparisons/fetch_kernel_sources.jl ../kernel-cache
julia --startup-file=no --compiled-modules=no --check-bounds=yes comparisons/source_kernels.jl ../kernel-cache ../kernel-results
```

The [source harness](source_kernels.jl) lists the exact line ranges. It extracts entire method or type definitions verbatim into the external cache and includes them in separate namespaces. It never rewrites an upstream expression or substitutes dummy dependencies. No upstream source is distributed here.

| Numerical scope | What runs | What remains for a full install |
|---|---|---|
| ControlSystemIdentification 2.14.0 | Original `toeplitz`, array overload of `getARXregressor` and `ls`. The harness stacks independent designs, adds six nonlinear and constant columns for the second fit and evaluates both models. | The `iddata` overload, transfer function construction, full multi-record `arx` dispatcher, package extension and state estimation. |
| CompressedSensing 1.0.1 | Complete `forward.jl`, original update types, residuals, support insertion, QR solve and column norms. Loads UpdatableQRFactorizations 1.0.0 from its full module source. | Top-level package imports, other solvers, optimization backends and package precompilation. |
| DataDrivenSparse 0.2.3 | Original STLSQ constructor, cache, active set, thresholding, LS update and convergence logic within the real `SparseLinearSolver` matrix and vector methods. Includes the original parent algorithm type from DataDrivenDiffEq, full StatsAPI 1.8.0 and UnPack 1.0.2. | High-level `DataDrivenCommonOptions`, symbolic problem construction, CommonSolve, other estimators and package initialization. |

For STLSQ, the harness passes the underlying solver its positional settings directly. It uses a single threshold of 0.05, zero ridge, absolute and relative tolerances of 1e−10, a limit of 100 iterations and the StatsAPI AICc selector. The single threshold prevents selection across thresholds. The harness imports the same `@unpack` macro directly from UnPack that Parameters re-exports. The companion package is excluded from all these method runs. An isolated numerical pass cannot establish package-level compatibility.

## Linux adapter check

Evidence: **numerically verified**. The references are the original data, the known parameters and the noiseless outputs.

On Julia 1.10.14 with ControlSystemIdentification 2.14.0 and LeastSquaresOptim 0.8.10, the trial adapter passed all 12 round-trip checks. The separate [nonlinear state-space example](../examples/juliacontrol.jl) recovered the two transition parameters 0.72 and 0.37. The original open-loop validation RMSE was 2.03e-14 over all 240 points including the reset. The current example excludes the reset from both scores. The matched JuliaControl ARX and expanded least-squares replays produced simulation RMSEs of 0.060665 and 5.93e-17 on the same 243 eligible samples. The expanded design includes the true generating terms.
