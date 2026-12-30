# Diagnose an instrumental-variable fit

Use `fitiv` for a fixed single-output equation when you can justify an
external source of excitation. In feedback, both the actuator and the
lagged measured output can share noise with the structural disturbance.
Keep the measured applied actuator and the independently assigned reference
as separate input channels. Document their units, clocks, delays and the
point in the loop at which each signal was recorded.

Evidence: **implemented**. Tests cover the solver and its diagnostics. They cannot show that an instrument is valid.

## When the current reference is available

Evidence: **numerically verified**. Constructed signals with a known gain of 2.

Consider the simultaneous equations `y = 2u + w` and `u = r - y/2`.
A supervisor assigns `r` before the current disturbance. The recorded
actuator is `u = r/2 - w/4`, so least squares on the actuator alone
is biased. With balanced orthogonal signs the sample moment equation
`dot(r, y - b*u) = 0` gives the structural gain exactly.

```jldoctest
julia> using NonlinearIdentification

julia> r = repeat([1.,1.,-1.,-1.],16); w = repeat([1.,-1.,1.,-1.],16);

julia> u = r/2 - w/4; d = Experiment(2u + w,permutedims(hcat(u,r)),0.1);

julia> spec = NARX([U(0,1)];contemporaneous=[1]);

julia> iv = fitiv(spec,d;instruments=[U(0,2)],contemporaneous_instruments=[2]);

julia> gain(m) = only(only(m.equations).coefficients);

julia> round.((gain(fit(spec,d)),gain(iv.model));digits=6)
(1.2, 2.0)
```

The two permissions are independent. Verify that timestamps correspond
to assignment and actual actuation, including any sample-and-hold delay.
A permission cannot establish independence. Using `w` itself as the
instrument here would yield −2 despite a nonzero first-stage correlation.
The example identifies a static equation from measured inputs. To use
it for forecasting, the actuator must also be known at issue time.

## A quick check before interpreting coefficients

Evidence: **synthetic evidence**. The share of needless warnings in step 5, counted on random designs by `perf/rank_check.jl`.

Suppose `runs` contains independent experiments with measured actuation on
channel 1 and the logged reference on channel 2. Here the reference enters
the estimator only as an instrument. Keep the original records for
`fitiv` and the two design reports, so they decide ranks by the sensor precision.
Create a separate Float64 copy for the QR check below. On large records start with a manageable subset.

```julia
using NonlinearIdentification
plant = NARX([Y(1), U(1), U(1)^2]; warmup=3)
z = [U(1,2), U(2,2), U(3,2), U(1,2)^2, constant()]
wide = map(runs) do d
    Experiment(Float64.(d.y), Float64.(d.u), d.Ts; id=d.id,
        timestamps=d.timestamps, atol=d.atol, availability=d.availability,
        ynames=d.ynames, unames=d.unames, yunits=d.yunits, uunits=d.uunits)
end
dx = design_report(plant, runs)
dz = design_report(NARX(z; warmup=3), runs)
dx.rank, dx.columns, dz.rank, dz.columns
v = fitiv(plant, runs; instruments=z, weighting=:rows)
v.nrows, v.warmup, v.rtol, v.instrument_rank
v.warnings, v.rank_range, v.instrument_rank_range
v.canonical_cosines, v.strength, v.projected_condition
equation(v.model)
```

Check the full instrument list, including its nonlinear terms. If a
binary reference switches between −1 and 1, its square duplicates the
constant. A delayed or heavily filtered actuator may respond to different
reference lags. Choose the timing from the acquisition design or independent
development records. Keep complete controllers or sessions out of tuning.

1. Inspect both dictionaries for zero or duplicated columns and record
   the working units. Use the same `weighting` in both calls.
   `design_report` scales weighted columns to unit norm and `fitiv` uses
   each column's largest absolute weighted observation. The ranks can
   differ near a cutoff.
2. Check the retained instrument rank against the number of regressors.
   Redundant instruments may be discarded. If the instrument space spans
   all rows, projection gives ordinary least squares and every cosine is one.
3. Inspect the smallest cosine and the whole spectrum. The square of
   `strength` gives the minimum fraction of uncentered regressor energy
   captured by the retained instrument space across regressor combinations.
   The intercept, if present, participates. A large offset or many
   instruments can hide weak variation.
4. Check `projected_condition`. It measures the spread of singular values
   after projection of the scaled regressors. In a one-regressor model
   any nonzero projection has condition one, however small its magnitude.
   A condition above `1/sqrt(eps(T))` gives the warning `:ill_conditioned`.
5. Do not interpret the coefficients if `v.warnings` contains
   `:rank_ambiguous`. Rounding of the values of the terms, or of a level that
   `standardize` removed, could then change a
   rank, or the bound is too cautious to exclude it.
   `v.rank_range` bounds the rank of the projected regressors and
   `v.instrument_rank_range` that of the instruments. The bounds are
   cautious. A weak link to the instruments in one direction and a small
   regressor in another can cause the warning although each is clear. In
   random designs with weak links, 280 of 6,876 had it, or the remark on
   rounding in the error, although every deciding value was farther than a
   factor 2 from its limit. That is 4.1 % (3.6 to 4.6 %). Such warnings
   come mostly with a smallest cosine near its limit `rtol`. In a separate check
   more than half of the clear designs within a factor 100 of it were warned, and far fewer above 10,000. The equation in
   `v.model` carries the coefficients and these warnings, but not the ranks
   and cosines. Read those from `v`.
6. On a held controller, score a first stage fitted only on development
   records. Compare each regressor prediction with a training-mean baseline
   and check whether any linear combination loses support. A controller
   change can change the first stage even when the plant stays fixed.

## Which threshold failed?

Let `p` and `q` count regressors and instruments. The default `rtol` is
`max(p,q) * eps(T)` for the working record precision. The same cutoff
governs the numerical ranks and the minimum canonical cosine. Increasing
it can remove instrument directions as well as reject a fit. The separate
`min_strength` keyword applies only to the smallest cosine.

| Observation | Interpretation and next step |
| --- | --- |
| `:unidentified` before projection | The regressor rank is below `p` or fewer than `p` instrument directions survived. The message names which, and the possible ranks if rounding of the values of the terms could decide. Check lags, terms and excitation. |
| `:weak_instruments` | The minimum cosine must exceed `rtol` and meet or exceed `min_strength`. Check the reference path and whether multiple regressors rely on a single direction. |
| `:rank_ambiguous` in `warnings` | The fit passed, but possibly within rounding of a limit. The bound is cautious. The same data in other units can be refused. Look for nearly equal regressors or instruments and drop one of each pair. |
| `:unidentified` after projection | The projected design fails the relative rank test even though its two input spaces passed. Examine the projected singular spectrum before interpreting separate coefficients. |
| `:underflow` or `:overflow` | Recheck engineering units, products and representability of the physical coefficients. A nonlinear feature already lost during evaluation cannot be recovered by scaling later. |

Choose a minimum acceptable strength independently of the assessment
outcomes. Report sensitivity to reasonable numerical cutoffs. Lowering
`rtol` does not add information. Even at `rtol=0`, directions unresolved
at the precision of the numerical replay cannot support a fit.

## Verify the first stage on a manageable subset

Use identical rows, weights, arithmetic and warm-up. Widen the sensor
samples before evaluating either dictionary. Converting a completed
Float32 matrix cannot undo a threshold decision. For a full-rank instrument
dictionary a direct check uses QR and an explicit fitted regressor matrix.
On a well-conditioned subset the following coefficients should agree
to rounding. A truncated instrument space must use the same retained
singular directions instead of a default QR rank decision.

```julia
using LinearAlgebra
x = designmatrix(plant, wide; weighting=v.weighting)
i = designmatrix(NARX(z; warmup=v.warmup), wide; weighting=v.weighting)
@assert x.rows == i.rows
@assert v.instrument_rank == size(i.X,2)
Q = Matrix(qr(i.X).Q)
fitted_X = Q * (Q' * x.X)
beta = fitted_X \ x.y
beta, only(v.model.equations).coefficients
```

When the instrument lag extends beyond the plant's warm-up, rebuild both
designs with `warmup=v.warmup`. For `:records`, each retained row of a
record with `m` eligible targets gets a factor `1/sqrt(m)` on the regressors,
instruments and response. Use exactly the same per-record boundaries.

## Why a numerical replay can be necessary

Write `X` and `Z` for the weighted, peak-scaled matrices, `Q` for the
retained orthonormal instrument basis, and `X = U S Vᵀ`. The fitted
regressor matrix is `Q D`, where `D = Qᵀ X`. The solver works in the
smaller coordinates `D` with response `Qᵀ y`. Its canonical cosines are
the singular values of `D V S⁻¹ = Qᵀ U`. This is the principal-angle
construction of [Björck and Golub](https://community.ams.org/journals/mcom/1973-27-123/S0025-5718-1973-0348991-3/S0025-5718-1973-0348991-3.pdf).

QR preserves inner products in exact arithmetic, but it can change column
peaks. The solver captures the original weighted peaks before any block
compression. A nearly zero dot product can still round away from zero.
For example, the columns `[1,1]` and `[1,-1]` are orthogonal. Adding a
small resolved component to the first column can produce a genuine,
statistically precarious direction.

Near numerical decisions the solver revisits the original weighted rows.
It streams a higher-precision triangular factor, uses one-sided Jacobi
rotations on small matrices and accumulates the cross products
`Zᵀ [X y]` as exact binary rationals before applying column scales.
For the retained right vectors and singular values of `Z`, premultiplying
these scaled products by `S_z⁻¹ V_zᵀ` gives both `D` and the projected
response in a single basis. See the [LAPACK
description of one-sided Jacobi](https://www.netlib.org/lapack/explore-html/d9/deb/group__gesvj_ga7aec05d2a1523bbeee77ece21b12187c.html)
for the numerical method. The replay has higher cost and finite precision.
The numerical window that triggers this work does not replace the chosen
rank or strength cutoff. Its base width is the larger of `sqrt(eps(T))`
and `8s * eps(T)`, where `s` is zero for a dense design and the ceiling
of the row count divided by the block size for a compressed design.
The angle check also accounts for the two retained condition numbers.
These are screening heuristics. The replay checks its own rounding
resolution, which depends on the active `BigFloat` precision and problem
dimensions. Leave the default round-to-nearest setting and use at least
128 bits of precision for this replay. If these conditions fail, the
solver raises `ArgumentError` without changing the environment. An
isolated small coefficient in an otherwise well-resolved
fit need not trigger replay unless restoring its units poses a risk.

Blocked fitting can first replay in rotated coordinates to separate
weak regressor or instrument columns. If a decision remains sensitive,
the higher-precision pass reads the original observations again.

A second cancellation is possible when combining projected response
coordinates. For example, rotating a two-column instrument basis can
turn an exact zero into a small rounding error, then restoring physical
units can magnify that error. If a coefficient is unresolved in the
replay, the solver checks the IV equations in exact rational arithmetic.
For a full-rank instrument basis these equations are
`Zᵀ Z λ + Zᵀ X β = Zᵀ y` and `(Zᵀ X)ᵀ λ = 0`, where `Z λ` is the
projected residual. An overidentified fit can require another pass.
When directions were dropped, the exact answer must satisfy all original
moments or use a subset verified to span the full instrument space.
Otherwise the fit stops with `:unidentified`. This prevents a numerical
rescue from quietly undoing the requested truncation.

Keep data fixed and supply deterministic, side-effect-free basis functions.
`fitiv` evaluates both dictionaries in Float64, even for Float32
measurements. A threshold sensor can change bins if its multiplication
rounds in Float32 during fitting and in Float64 during prediction.
Implement any physical quantization explicitly in the callback and
accept Float64 arguments. The default rank tolerance still uses the
source precision. `max_bytes` bounds the Float64 design buffer. Factorization and replay workspace
are additional. The triangular factor, cross products and occasional
exact system scale with the dictionary sizes. The blocked solver keeps
no second history of observations. Arbitrary-precision arithmetic can
cost substantially more time and total allocations than the usual path.

## Numerical identification and scientific validity

For a structural interpretation, justify a zero population cross-moment
between every instrument and the structural disturbance and sufficient
rank of the population instrument–regressor cross-moment. Sensor feedback
into the reference log, an omitted nonlinear term, common disturbances
or a direct path from reference to output can violate the moment condition.
See [Gilson and Van den Hof on feedback IV](https://publications.pvandenhof.nl/Paperfiles/Gilson%26vdHof_Automatica2005_final.pdf).

A sample cosine provides no universal statistical cutoff, effective F
statistic, confidence interval or proof of exogeneity. [Stock and Yogo](https://www.nber.org/papers/t0284)
study weak-instrument tests for specified linear IV settings. Their
critical values do not apply directly to these cosines. Serial dependence,
controller selection and nonlinear measurement error require separate
justification. Preserve failed fits and compare predictive performance
on held runs separately from structural claims.
