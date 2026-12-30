# Fixed-support fitting cost and numerical drift

This optional script needs only Julia, this package and the standard library. Run it from a package root in a fresh process, with a new output directory and a label for the snapshot.

```sh
julia --threads=1 --startup-file=no --project=. -O1 --compiled-modules=no perf/blocked_cost.jl out-local local
```

The script sets BLAS to one thread. Use identical flags, data and backend when comparing versions. It excludes one warm-up per configuration, collects garbage once and times five subsequent calls to `fit` in rotating, alternating order. No input generation, reference solve, forecast or output writing is timed. All timed fits must reproduce the warmed coefficients. Both fits use `method=:auto`, row weights and a free intercept. The penalty is either zero or one in physical units.

Evidence: **implemented**. The script times fits on the computer that runs it. This page reports no result.

| Synthetic workload | Eligible rows | Terms | Block sizes besides dense |
| --- | ---: | ---: | --- |
| Stable ARX | 65,536 | 3 | 1, 512 |
| Quadratic NARX | 8,192 | 21 | 8, 64, 512 |

The stress case uses the orthogonal current and next values x and z of the repeating sequence [1,1,−1,−1]. Input `u=z−ρx` for `ρ=1−2⁻¹⁰` makes the exact equation `y[k]=ρ y[k−1]+u[k−1]`. With `δ=λ/n` the fitted pole is `ρ / ((1+δ)(1+ρ²+δ)−ρ²)`. Start at unit output and schedule 1,024 zero input steps. A small coefficient error can change stability. This is a deliberately difficult construction, and one-row blocks are a stress setting.

The other case uses the complete quadratic dictionary in two output lags, two lags of the first input and one lag of the second input. Nine coefficients are active. The deterministic two-input generator uses different bit sequences for estimation and evaluation. The true feedback has a uniform absolute coefficient sum at most 0.75. The reference independently forms the stored-precision features and solves the full augmented problem by Float64 QR. Its conditional simulation uses Float64 throughout.

## Reading the files

* `samples.csv` records each position, wall seconds, cumulative Julia allocation bytes, GC seconds and compilation time when available. `NaN` for the latter means the runtime did not expose a counter.
* `summary.csv` reports medians and ranges. `design_bytes` is the exact initial augmented design cap passed to `fit`. For p regressors it is `sizeof(T) (p+1) min(n,blockrows+p+1)` in blocked mode and `sizeof(T) (p+1) n` in dense mode. This cap excludes the carry, QR work, solver copies, input records and output objects. Allocation bytes are cumulative and do not estimate peak memory.
* Errors use the ratio of Euclidean norms. `coef_truth` compares with the physical generating equation, `coef_opt` with the independent equally penalized fit and `coef_dense` with the same-precision dense fit. `step_truth`, `forecast_truth` and `sim_truth` compare with the true synthetic trajectory. Forecast and simulation use the same measured prefix and scheduled inputs. The former receives an explicit plan and the latter the full input sequence.
* `sim_opt` compares recursive simulation with the independent fitted trajectory. `terminal_drift` and `max_drift` give absolute differences at the last step and over the trajectory. `eval_roundoff` compares with a Float64 roll-out of the returned coefficients. The pole columns apply only to the ARX case. Check `paths_finite` before interpreting any error.
* `run.toml` records Julia, the BLAS backend, thread settings, optimization level and source and script hashes.

The reference solves and diagnostics can allocate dense arrays outside the timed section. This is a local synthetic fit comparison. It has no throughput target, no acquisition or online updates and no physical validation.
