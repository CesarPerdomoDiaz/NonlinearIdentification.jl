# Measuring core runtime and numerical behavior

Run from the package root in a fresh Julia process. Supply a new directory
for each run to keep earlier measurements intact. The script uses the
standard library and sets BLAS to one thread for its process.

```sh
julia --threads=1 --startup-file=no --project=. perf/run.jl perf-results
```

For timing comparisons, use the same Julia build, CPU power settings and
thread configuration. Close other CPU-heavy work and repeat the entire
command with a fresh output directory. Machine load, the compilation cache,
OS scheduling, garbage collection and the installed BLAS can affect results.
The benchmark has no hardware-dependent speed threshold.

Evidence: **implemented**. The script reports times for the computer that runs it. They do not carry over to another device.

`julia --project=. perf/first_use.jl` measures the first `using`, the disk space of the
compiled package and the first calls of a session.

## Convergence and precision studies

Eight scripts repeat figures quoted in the manual. They use synthetic records
with fixed seeds.

```sh
julia --project=. --threads=4 perf/els_convergence.jl
julia --project=. perf/stored_design.jl
julia --project=. --threads=4 perf/ridge_rank.jl
julia --project=. --threads=4 perf/ridge_groups.jl
julia --project=. perf/false_convergence.jl
julia --project=. perf/identifiability_cutoff.jl
julia --project=. perf/offset_channels.jl
julia --project=. --threads=4 perf/slow_rate.jl
```

The first belongs to [extended least squares](../docs/src/innovations.md). Name
one or more parts to run only those, for example `table rounding`, and add
`Float32` for records in that type. The part `cost` measures time, so run it
alone. The second belongs to [rank and numerical range](../docs/src/linear_inference.md),
the third and fourth to [ridge fits that lost rank](../docs/src/equations.md). The next two
belong to [physical parameters](../docs/src/optimization.md), the seventh to
[small signals on a large offset](../docs/src/experimental.md) and the last to
[a small variation on a high level](../docs/src/equations.md).

`perf/ridge_fresh.jl` and `perf/ridge_short.jl` belong to a study of other ridge rules, all of them
refused. They compare two revisions on records with new sensor errors and with few
samples. Their headers give the commands. `perf/ridge_check.jl` compares two revisions on the
families that were designed to break those rules. Run it before any change of the ridge code.

`perf/rank_check.jl` compares the rank decisions of fits, of the design report and of `fitiv`
with a reference in 768-bit arithmetic. It ends with the exit code 1 if a rank that rounding of the
regressor values could change has no warning. Its header lists the parts, the arguments and what
is not covered.

`perf/route_agreement.jl` sends the same synthetic records through every way to fit them: dense, in blocks,
online, with each method, with record weights, with a ridge, through `FROLS` and through `fitiv`. It
compares gains, ranks, warnings, conditions and standard errors with an accurate solution and ends with the
exit code 1 at a fault. Run it after a change of a solver.

`perf/invariance.jl` checks that results do not depend on precision, units, order, clock or a further
output. It covers the public functions from the fit to `refine`.

## Workloads

Evidence: **implemented**. The script compares blocked with dense selection inside the same package and stops on a mismatch.

The script generates separate, noiseless records from a five-term scalar
recurrence with two exogenous input channels. Inputs use a local seeded
random generator. Records have different initial conditions. The polynomial
dictionary includes an intercept and all first- and second-degree terms.

| Case | Records | Samples per record | Output lags | Input lags | Eligible rows | Candidates |
|---|---:|---:|---|---|---:|---:|
| Small | 2 | 256 | 1–2 | 1–2 and 1 | 508 | 21 |
| Large | 6 | 4,096 | 1–3 | 1–4 and 1–4 | 24,552 | 78 |

The fitted five-term FROLS model is used for one-step prediction, rolling
ten-step prediction and simulation. Each measured evaluation call processes
all records. Simulation includes constructing a separate prefix for each.
The additional fixed-support fit retains every candidate. It solves a
different estimation problem. A blocked FROLS fit on the large case tests
the storage tradeoff and checks that the selected indices agree with dense
FROLS. The script fails if either coefficients or error-reduction ratios
differ by more than the stated absolute tolerance of 1e-10.

The simulation errors are in-sample numerical checks. These synthetic
trajectories do not measure performance on future experiments.

## Reading the files

- `samples.csv` records one first invocation and five subsequent invocations
  for each operation. Run zero includes any compilation triggered at that
  call site. A large case can reuse code already compiled for the small case.
  The import timer excludes starting Julia. It may include precompilation
  when the package cache is empty.
- `summary.csv` reports medians of the five subsequent calls, plus the first
  wall time and Julia's compilation timer where available. Each call uses
  the same runtime invocation wrapper. Allocation figures include its
  overhead. Bytes count cumulative Julia allocations across a call. Peak
  resident memory is a process-wide high-water mark since startup, including
  the compiler, libraries and earlier calls. It cannot isolate the extra
  memory attributable to a later operation. Native BLAS memory need not be
  counted by Julia's allocation counter.
- `audit.toml` contains run settings, machine information, checksums, model
  comparisons and guard results. The 1 MiB cap applies only to the initial
  augmented design. The cap excludes QR workspaces, projected regressors,
  model objects, input data and other allocations. A deliberately duplicated
  input tests the rank-deficiency flag and the minimum-norm solution.
- `inference.csv` compares compiler return-type inference with actual types
  for eight signatures covering Float32 and Float64. The simulation wrapper
  includes creation of the prefix. Exact return inference does not rule out
  internal dynamic dispatch, especially in custom scalar callbacks. The
  ambiguity and unbound-parameter checks cover the loaded package, with no
  optional extensions activated. They do not replace a broader package audit.

The benchmark is sensitive to the order in which the first calls are
compiled. To estimate package load and first-solve costs independently,
repeat the entire process and report the cache state.

`term_cost.jl` times fits, reports, selections and online samples of small
dictionaries, with functions and without. Its header says how to compare two
versions.
