# Numerical behavior of streaming QR

Two sensors can carry the same signal. A very long stream can then appear
to contain an extra independent direction through rounding alone. A fit
can give the two sensors enormous coefficients with opposite signs.
Check the numerical rank, condition estimate and sensitivity of forecasts
before interpreting individual gains. The [streaming guide](src/streaming.md)
covers the API and [direct forecasting](src/direct.md) covers delayed outputs.

Evidence: **numerically verified**. Ranks and coefficients were compared with analytic values on synthetic inputs.

## What the factor represents

Consider one deterministic equation with row `xᵢ`, response `yᵢ` and fixed
forgetting factor `0 < λ ≤ 1`. Number **eligible, accepted** targets only.
Without ridge the objective after target `m` is

```math
\min_\beta \sum_{i=1}^{m} \lambda^{m-i}(y_i-x_i\beta)^2.
```

An independent batch calculation multiplies each row and its response
by `λ^((m-i)/2)`. At each insertion the online calculation multiplies
the old augmented triangular factor by `sqrt(λ)`, appends `[xₘ yₘ]`
and eliminates the appended row by Givens rotations. Orthogonality gives

```math
R_m^{\mathsf{T}} R_m =
\lambda R_{m-1}^{\mathsf{T}} R_{m-1} +
[x_m\;\; y_m]^{\mathsf{T}}[x_m\;\; y_m]
```

in exact arithmetic. The solver works with the factor directly. A subset
keeps all rows of the selected columns and the response. A discarded
column can have moved information about another term into a later row.

This equivalence assumes identical feature values, precision, training
prefixes, weights, channel order and history boundaries. `OnlineQR` uses
Float64 and expects deterministic basis functions with fixed parameters.
Warm-up samples do not age the estimate. A history reset removes lags
while preserving fitted rows. A failed sample commits no equation. Earlier
accepted samples in a trial remain accepted. In a long run, very old weights
can underflow. Check that the recent weighted data still excite every term.

For asynchronous sensors, form inputs from values available at the decision
time and wait for a contiguous common prefix of delivered output labels.
Pass acquisition timestamps in order. A timestamp alone cannot establish
receipt. The [stream tests](../test/stream_safety.jl) reconstruct arrivals
independently, omit invalid and stale intervals, verify each tested direct
fit against weighted dense rows and check abstention when a required output
has yet to arrive.

## Why the implementation keeps a rounding correction

A rotation computes `r = hypot(a,b)`, `c = a/r` and `s = b/r`. Writing
`r` into the pivot but `c*a + s*b` into a duplicate column rounds the
same real quantity differently. Small differences can accumulate through
thousands of insertions. Identical rounding for the pivot alone also
leaves problems with translated and rescaled copies.

For a design entry represented by a high part `h` and a small correction
`l`, with incoming value `v`, the top and bottom values are

```math
h' + l' \simeq c h + s v + c l,\qquad
v' \simeq c v - s h - s l.
```

The [update](../src/online.jl) uses TwoSum to split a sum into its
rounded value and residual. For a rounded product `u = c*h`,
`fma(c,h,-u)` recovers the product residual within the available exponent
range. The top update combines both product residuals, the addition
residual and `c*l`, then splits the result again. Forgetting also scales
the correction and accounts for the product rounding. The pivot follows
the same top update as the other design entries. The rotation parameters
and the response column still have ordinary Float64 precision. The incoming row
had it too in the runs of this page. It has corrections of its own since `5cc1ca0`.

With `p` terms the augmented matrix has side `p+1`. Each design entry
`R[i,j]`, `i ≤ j ≤ p`, has one slot `R[j+1,i]` below the diagonal.
There are exactly `p(p+1)/2` such slots. Fitting reads the upper triangle
and the full, contiguous response column. Treat the raw buffers as
internal storage. The lower triangle contains corrections and must be
excluded from any independent check of the triangular objective.

If two nonzero entries yield a subnormal design pivot norm, the update
throws `EstimationError` with reason `:underflow`. A nonfinite norm or
factor raises `:overflow`. The next valid sample can be retried at the same
time. For a change of units, rebuild the state and replay consistently
rescaled data. Uniform scaling cannot cure every mixed-scale problem.
Changing individual column scales can change the minimum-norm solution or a
ridge penalty. It does not change the numerical rank, which is decided on
columns of unit length.

## Reproduce the checks

Use a fresh output directory from the package root. The script sets BLAS
to one thread. Use one Julia thread and keep the generated environment
record with the CSVs.

```sh
julia --threads=1 --startup-file=no --project=. -O1 test/stream_safety.jl
julia --threads=1 --startup-file=no --project=. -O1 perf/online_stability.jl qr-audit
```

The [audit script](../perf/online_stability.jl) uses synthetic inputs and
the Julia standard library. It preserves rank disagreements in its output.
### Integrated check at `463365d`

Evidence: **numerically verified**. Compared with analytic ranks. Some batch and online Float64 decisions at or next to the cutoff were still wrong. The allocated bytes are measurements on one computer.

On Windows x86-64, Julia 1.10.14 and 1.13.5 both recovered the analytic
rank in all 84 redundant-column fits below. The largest coefficient errors
were 6.89 × 10⁻¹⁵ or less for batch and 9.11 × 10⁻¹⁵ or less for online.
The two versions produced byte-identical cutoff and scaling tables.
The analytic rank rule is described below.

| Integrated solver | Wrong away from cutoff | Wrong at tie or adjacent value |
|---|---:|---:|
| Batch Float32 | 0 / 84 | 0 / 24 |
| Batch Float64 | 0 / 84 | 12 / 24 |
| Online Float64 | 0 / 60 | 14 / 20 |

All nine warmed loops kept the same reachable size and allocated zero
bytes during updates. A detached 128-term fit allocated 231,861–241,008
bytes. These measurements cover the particular dictionaries and update
paths here. The rank comparison still cautions against interpreting a
single cutoff decision as a physical property.

### Earlier implementation

The following observations used Windows x86-64, CPU target `znver3`,
ILP64 OpenBLAS, Julia 1.10.14 and 1.13.5. The 1.10.14 check also used
`--compiled-modules=no`. The measured source SHA-256 prefixes were
`063cb6b79bd6` for `online.jl` and `0126bed3ad9e` for `fitting.jl`.
Use `environment.txt` to compare full source hashes on a rerun.

### Redundant columns

Evidence: **numerically verified**. The reference is an analytic minimum-norm solution. Batch fits of the earlier implementation disagreed on rank in 2 to 7 of 12 cases.

`aliases.csv` contains 1,024, 8,192 and 65,536 samples. The three
columns are `[1, x, a+b*x]` with `(a,b)` equal to `(0,1)`, `(0,2)`,
`(0,3)` or `(1,1)`. The inputs are binary fractions so all four relations
are exactly representable. Solve first for the intercept `c` and slope
`g` on `[1,x]`. Every equivalent coefficient vector has the form
`[c-a*t, g-b*t, t]`. Minimizing its squared norm gives
`t = (a*c + b*g)/(1 + a² + b²)`. This independent reference avoids
asking a second nearly singular solver to decide the true rank.

Both runs gave the following counts. The block size is the requested
`blockrows` value. A block as long as the record uses the dense path.

| Fit | Forgetting | Rank disagreements | Largest absolute coefficient error |
|---|---:|---:|---:|
| Dense | 1 | 2 / 12 | 6.41e9 |
| Block 16 | 1 | 7 / 12 | 4.13e11 |
| Block 256 | 1 | 2 / 12 | 6.95e10 |
| Block 1,024 | 1 | 2 / 12 | 6.04e10 |
| Online | 1 | 0 / 12 | 8.88e−15 |
| Online | 0.999 | 0 / 12 | 2.00e−15 |
| Online | 0.97 | 0 / 12 | 9.99e−16 |

These are deterministic examples. The batch failures show why dense QR
alone can be an unreliable reference for a long rank-deficient design.

### Both sides of the rank cutoff

Evidence: **numerically verified**. Decisions were compared with an analytic rule. Batch fits of the earlier implementation also failed away from the tie, online fits only next to it.

The [least-squares rule](src/equations.md) keeps singular values strictly
above `p*eps(T)*σmax`. In `boundary.csv` the columns are `x+δz` and
`x−δz`, with target `z`. Sum and difference coordinates give orthogonal
columns `√2 x` and `√2 δz`. The `spread` pattern has equal norms.
In `separate`, `x = [1,-1,0,0]` and `z = [0,0,1,-1]` repeat. Each
nonzero value of `z` comes two samples later, so the ratio of weighted
singular values is `δ/λ`. The strict rank-two condition is `δ > 2 * eps(T) * λ`.
The script also checks the adjacent floating-point values where they
can be represented exactly in the generated columns.

| Decisions | Away from the tie and its neighbors | Tie or adjacent value |
|---|---:|---:|
| Batch Float32, dense and blocks 16 and 256 | 17 / 84 wrong | 18 / 24 wrong |
| Batch Float64, dense and blocks 16 and 256 | 23 / 84 wrong | 18 / 24 wrong |
| Online Float64, all three forgetting factors | 0 / 60 wrong | 14 / 20 wrong |

The two Julia versions produced identical boundary CSVs. Even a correct
rank decision can leave a poor prediction. For coefficients `b₁,b₂`,
the `common` column reports `b₁+b₂` and `weak` reports `δ(b₁−b₂)`.
The ideal values are `(0,1)` at rank two and `(0,0)` after truncation.
Away from the boundary group, the largest absolute discrepancy in either
online component was 0.125. Inspect sensitivity and get independent
excitation before interpreting a nearly dependent term. For a disputed
rank, preserve the original rows for a higher-precision check. Once a
compression has lost information, refactoring its output cannot generally
recover it.

### Signal range and memory

Evidence: **implemented**. One uniformly scaled regressor and nine memory cases. Peak memory and latency were not measured.

`scales.csv` uses 16 alternating inputs of magnitude `2^power` with gain 2.
The seven tested powers from −1022 through 1018 finished within 5e−16 of
that gain. At −1074 the second sample raised `:underflow`. At 1022 the
factor overflowed after four accepted samples. These checks cover one
uniformly scaled regressor.

For warm-up `w`, channel counts `ny,nu` and term counts `pᵢ`, let
`rᵢ = pᵢ+1`. At `463365d`, the commit of these runs, the estimator's numeric storage in bytes was

```math
8\left((w+1)(n_y+n_u)+\sum_i(2r_i^2+r_i)\right).
```

With `λ < 1` the state of `b9c240f`, six days later, also kept the largest value of each term, twice, and the mean and
spread of each output, which adds `16 Σᵢ rᵢ` bytes. The present state also keeps corrections of the row and the
precision of the channels. `OnlineQR` names the bytes that it needs if `max_bytes` is too small.
The two copies per equation allow all outputs to commit together.
Each dense update requires quadratic work in the number of terms.
`memory.csv` compares `Base.summarysize` before and after the measured
updates. It records the total bytes allocated by the warmed update loop
and one additional detached fit. Inputs, metadata, temporary solver
storage and snapshots are outside the numeric budget.

The scalar direct example retained 536 numeric bytes over 15,872 measured
updates. The 4, 16, 64 and 128 term vector examples retained 472, 4,888,
68,632 and 268,312 numeric bytes over 1,792 updates each without forgetting,
and, at `b9c240f`, 552, 5,160, 69,672 and 270,376 with `λ = 0.999`. All nine cases
had unchanged reachable sizes and zero measured update allocations on
both versions. A 128-term detached fit allocated about 231–247 kB.
Other callbacks, platforms and dictionaries can behave differently.
These checks measure neither peak memory nor latency. The separate
[paced protocol](paced_online.md) requires its own measurements for each
implementation being assessed.
