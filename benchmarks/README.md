# Experimental system identification

The [development refit audit](audit/README.md) reproduces the saved trajectories and documents a failed historical tolerance on the tanks FIR model.

See the [verified Julia results](reference/JULIA.md) and [independent control measurements](reference/README.md) for a first comparison.

Evidence: **implemented**. This page describes how to run and check the study. The result pages give the level of each score.

Run the following commands from the package root. The study treats every record as an independent trajectory. Its purpose is to compare models on the same samples. These are local research results. No submission has been made. The [benchmark site](https://www.nonlinearbenchmark.org/) also runs leaderboards for the F-16 vibration test, the parallel Wiener–Hammerstein system, the nano-drone and the coupled electric drives. The F-16 has [a study of its own](../experiments/f16/README.md). The next two were never used here. The [coupled drives study](../docs/COUPLED_DRIVES.md) scores rolling forecasts, not the free simulation of the leaderboard.

## Run the Julia studies

Use a clean checkout. Each run records the Git HEAD of the project and
the SHA-256 digests of the source files. A source archive records
`unavailable` for the commit, even if extracted inside another repository.
Check the source digests as well as HEAD when comparing two runs.

Use a Julia installation with its standard libraries, including the bundled zlib and 7-Zip wrappers. The default experiment does not need a package registry or a Python interpreter. The fetch step alone uses the network. The destination for each run must be new.

```sh
julia --project=. benchmarks/runtests.jl
julia --project=. benchmarks/fetch.jl benchmarks/local-data
julia --project=. benchmarks/runtests.jl benchmarks/local-data
julia --project=. benchmarks/run.jl benchmarks/local-data benchmarks/local-runs/trial01
```

The cache can be any read-only directory containing the files named in [sources.toml](sources.toml). Skip the fetch command if the cache is present. For a smaller job, add a space-separated subset of `silverbox tanks wiener_hammerstein emps mirror` to the fetch and run commands. Failures are retained per study and the process returns an error if any requested study failed. Invalid files are never replaced automatically. For example, the following uses only the local mirror material.

```sh
julia --project=. benchmarks/run.jl benchmarks/local-data benchmarks/local-runs/mirror01 mirror
```

Use the [optional forward comparison environment](../comparisons/forward/Project.toml) for an external solver. Save its generated manifest with the run. This route rebuilds the polynomial matrix independently, reduces the joint design and response by QR, then calls CompressedSensing.fr with the same term budget selected by simulation. The companion package does the subsequent recursive evaluation. Selection tolerances, parallel reductions and treatment of ill-conditioned columns may differ.

```sh
julia --project=comparisons/forward -e 'using Pkg; Pkg.instantiate()'
julia --compiled-modules=existing --project=. benchmarks/run.jl benchmarks/local-data benchmarks/local-runs/external01 --compressed
```

The extra flag loads CompressedSensing from source because it [cannot be precompiled](../comparisons/README.md#external-solvers). On Julia 1.10 use `--compiled-modules=no`.

For a separate numerical comparison using only [pinned solver source](../comparisons/README.md), prepare a writable source cache as described there. The following commands reuse the baseline run's data, dictionary, masks and simulation-selected budgets. The source route uses the companion design matrix and direct access to the tagged forward solver. Treat this as a numerical check. It cannot verify the complete upstream package environment.

```sh
julia --project=. comparisons/fetch_kernel_sources.jl benchmarks/local-data/kernel-cache
julia --project=. benchmarks/source_forward.jl benchmarks/local-data benchmarks/local-data/kernel-cache benchmarks/local-runs/trial01 benchmarks/local-runs/kernel02
python -B benchmarks/verify.py verify benchmarks/local-data benchmarks/local-runs/kernel02 --kernel-reference benchmarks/local-runs/trial01
```

Run the last command after setting up the independent verifier below. The uncompressed tall matrix encountered a memory failure in the tagged upstream solver's Givens rotation storage. For both optional paths, factor the training matrix with its response column appended. Passing the resulting upper triangular factor to the solver preserves the squared residual norm of every coefficient vector because the discarded orthogonal factor preserves Euclidean lengths. An explicit residual check compares the final coefficients on the original and reduced rows. All time-domain scores still use the full original evaluation records.

## Measure coverage and optimism on synthetic data

Three scripts generate their own data and need neither the cache nor the
network. Each takes about a minute or less. The published tables come from
Julia 1.13.5. Another version draws different numbers from the same seed and
agrees within simulation error.

| Script | Output |
|---|---|
| [paired_interval.jl](paired_interval.jl) | Coverage of `paired_bootstrap` in the [validation manual](../docs/src/validation.md). Use `exact`, `develop` or `confirm`. |
| [standard_errors.jl](standard_errors.jl) | Coverage of OLS and HAC standard errors in the [inference manual](../docs/src/linear_inference.md). |
| [selection_optimism.jl](selection_optimism.jl) | Loss of the winning candidate against its error on fresh records. |

```sh
julia --project=. benchmarks/paired_interval.jl confirm
julia --project=. benchmarks/standard_errors.jl
julia --project=. benchmarks/selection_optimism.jl
```

## Verify splits and scores independently

Evidence: **numerically verified**. The scores are recomputed with the upstream loader and metric.

[The upstream loader](https://github.com/MaartenSchoukens/nonlinear_benchmarks/tree/f9fb3883086870a27b31917ccde1f78c95d53cb2) is pinned by commit and by SHA-256 of each source file. Create an isolated CPython 3.13 environment for the verifier. On Windows activate its Scripts folder. Use the same interpreter for every command in this section.

```sh
python -m venv .venv-benchmark
# Activate the new environment before installing dependencies.
python -m pip install -r benchmarks/requirements-verifier.txt
python -B benchmarks/test_verify.py
python -B benchmarks/test_compare_linux.py
python -B benchmarks/verify.py fetch-code benchmarks/local-data
python -B benchmarks/verify.py reference benchmarks/local-data benchmarks/local-runs/controls01
python -B benchmarks/verify.py verify benchmarks/local-data benchmarks/local-runs/trial01
```

Use `--systems mirror` on the last command for a mirror-only Julia run. The separate `fetch-code` action requires HTTPS and refuses changed content. Offline, place the pinned upstream LICENSE, benchmarks.py, error_metrics.py and utilities.py in the cache's verifier directory. The script checks all four digests before import. It redirects the upstream file reads to verified local files, disables the download helper and supplies placeholders for its unused networking and progress-bar dependencies. For separate NPY files it builds an in-memory NPZ containing the same named arrays. The upstream splitting and RMSE functions run unchanged.

The verifier compares native SHA-256 digests of every input and output array as contiguous time-major Float64 values, record lengths and raw sample intervals. It reads stored predictions from Julia, checks their hashes and configuration digests, then rescales them to native units and calls the upstream RMSE. The tolerance is `1e-10 + 1e-9 * abs(reference)` in the reporting unit. Wrong divergence indices, missing rows, prefix mismatches or changed predictions fail the check. Independent solver fits are a separate comparison.

The verifier also checks the actual numerical cause of the cubic EMPS failure. For every finite sample it reconstructs the nine regression terms from the archived simulation history and measured inputs. Only the first 20 measured positions initialize the recursion. To account for cancellation, the local tolerance is 64 times Float64 machine epsilon times the larger of one and the sum of absolute contributions. At the first missing sample the reconstructed magnitude must exceed the declared limit of 1e12 mm. A Windows Julia 1.13.5 refit of the code at `0651d08`, a version from before this repository began, gave about 8.07e16 mm at sample 2,207. The divergent simulation retains infinite loss even when these consistency checks pass.

By default the Python verifier tests use temporary directories. To keep their synthetic fixtures for inspection or when a managed Windows host blocks temporary directories with restrictive ACLs, set `NID_TEST_ARTIFACTS` to a writable output directory. In PowerShell, use `$env:NID_TEST_ARTIFACTS = "outputs/verifier-fixtures"` for this session. Every test creates a unique subdirectory. No real measurements are needed.

### Compare a full refit with the Linux tables

Evidence: **implemented**. The Python checker compares two runs of the same package. It finds drift and does not show which run is right.

After independent rescoring, run the following command on a complete default seven-model run. Use a new filename for the optional report.

```sh
python -B benchmarks/compare_linux.py benchmarks/local-runs/trial01 --json outputs/linux-comparison.json
```

Create the parent output directory first if needed. The checker uses only Python 3.11+ standard libraries and the two [Linux reference tables](reference/linux/README.md). It matches all 420 component scores and 63 summaries by study, model, trial or test and channel. Units, data digests, sample masks, term counts and failure records must match where recorded. It rejects missing or duplicate rows and reports every finite RMSE difference above 1e-10 in the reporting unit. It requires the cubic EMPS failure at sample 2,207 after 2,186 scored samples. A change to this failure should prompt investigation.

The refit tolerance is `1e-10 + r * abs(Linux RMSE)`. The default relative factor is `1e-9`. The two archived platforms showed larger refit differences for Tanks FIR12 (about 3.66e-7 relative) and four EMPS models (at most 4.22e-8). For those cases the checker uses the next larger power of ten, respectively `1e-6` for Tanks FIR12 and `1e-7` for EMPS ARX, quadratic, prediction-selected and simulation-selected models. These are engineering regression thresholds derived from two historical builds. They do not measure scientific uncertainty. The tighter independent metric tolerance for identical prediction vectors remains unchanged. Model support identities and long-term stability require separate investigation.

Optional SysIdentPy checks need a second virtual environment because its NumPy bound differs. They match the four single-output systems, quadratic dictionary, unforced intercept, two lags per channel, ordinary LS, initialization and simulation-selected budget from the frozen Julia configuration. The first `n_init - 2` rows of each source are removed so the upstream two-lag guard gives the same effective mask. Only two history values are passed to free-run prediction. The mirror needs coupled outputs and grouped records and is excluded from this route.

```sh
python -m pip install -r benchmarks/requirements-sysidentpy.txt
python -B benchmarks/sysidentpy_check.py benchmarks/local-data benchmarks/local-runs/trial01 benchmarks/local-runs/sysident01
```

## What is compared

The static estimator is the mean after dropping each training prefix. The ARX baseline includes an intercept and two lags of every output and input. FIR12 uses an intercept and twelve input lags. The polynomial model adds pairwise products with replacement, including squares. The mirror limits the quadratic products to first lags while retaining both linear lags across all channels. These lag orders were fixed in advance. No order search was run, so the ranking of model families does not carry over to properly ordered models. FROLS uses the same dictionary and selects separately for each output. No terms are forced. All coefficients are estimated in the reporting units without fitting scalers. Input values keep their native units.

| System | Prefix | Samples scored per trial | Additional comparator |
|---|---:|---|---|
| Silverbox | 50 | 21,638 / 40,425 / 31,950 | ARX with cubic feedback |
| Cascaded tanks | 50 | 974 | Two output lags, six input lags, quadratic level and level times past input |
| Wiener–Hammerstein | 50 | 78,750 | FIR with 32 lags |
| EMPS | 20 | 24,821 | ARX plus all four cubic products of the previous two positions |
| Fine steering mirror | 100 | 8,092 per channel, realization and period | Coupled FIR with 24 lags |

Fit and evaluate the two FROLS budgets of 4 and 8 terms on a chronological 80/20 split inside the training signal. For the mirror, use the first three realizations for fitting and the remaining three for validation, keeping the two periods separate throughout. Choose the smaller budget on ties. The two objective functions are equally weighted means of per-record, per-channel prediction or simulation RMSE. If every configuration fails, retain the first candidate and flag that sweep. Refit the chosen configurations on all training data before scoring. The resulting fits can have different supports. No test score enters these decisions.

Silverbox uses the full multisine test first. The shorter arrow is a nested prefix of the longer test. Neither arrow enters training. The Tanks Val arrays are the test. Wiener–Hammerstein excludes raw samples 1 through 5,200 and all samples after 184,000. EMPS uses measured position `qm` and recorded input `vir` in a closed loop. The records do not confirm that `vir` is a calibrated force. Its first time increments differ by about 16 ns. We retain both upstream sample intervals in signals.csv, require every interval to be within 50 ns of 1 ms and use the nominal 1 kHz grid for lag indexing. No interpolation is applied. Mirror tests are six trajectories at each amplitude with three outputs each. Average the 18 component RMSEs after taking their individual square roots. The three amplitudes have separate fits.

## Evidence inside a run

Each study writes its validation losses, hashed specification, equations and fitted models before accessing test outputs for scoring. MAT files can physically contain both splits. Only training slices enter model construction. In simulation the input sequence is treated as supplied. No post-prefix output is provided. A second simulation changes every such output to an extreme finite value and checks for exact prediction and coefficient invariance. A separate call perturbs another prefix to detect retained history.

Predictions in `model__trial.f64` contain only the scored suffix, stored as little-endian Float64 values in time-major, channel-minor order in the reporting unit. The status flags divergence at the first nonfinite value or absolute magnitude exceeding 10¹² reporting units. The failed suffix is NaN, RMSE is infinite and the finite prefix length is recorded. Bias is simulated minus measured. Fit is 100 times one minus the Euclidean prediction error norm divided by the norm of the mean-centred observation, undefined for constant outputs. Residual diagnostics correlate measured minus simulated errors at the current time with earlier samples at lags 0 to 10. Times include compilation when applicable and the model fit cost repeats for each affected output. Avoid summing repeated fit costs. No randomization is used.

The [reference check](reference/README.md) records independent Python controls. Neither an exact winner nor an improvement over the supplied controls is required. Review [source attribution](SOURCES.md) before sharing any output.

## Published results

Evidence: **unresolved**. The published values were not recomputed and their units are inferred.

[Published linear models](reference/JULIA.md#published-reference-results) beat every selected model on all nine tests.
