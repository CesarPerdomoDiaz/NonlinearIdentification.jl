# Standard errors for a fixed equation

Choose the regressors and forecast horizon before inference. Both
[`ols_uncertainty`](@ref) and [`hac_uncertainty`](@ref) estimate coefficient
uncertainty for an unweighted, unpenalized least-squares equation. Neither
function produces a prediction band, corrects endogenous regressors, nor
accounts for selecting a structure on the same observations.

Evidence: **implemented**. Tests cover both functions. A standard error is only as good as the assumptions below.

## Which observations can share a disturbance?

Evidence: **numerically verified**. The two variances of the example follow by hand from its 16 residuals.

* Use classical OLS standard errors for a fixed full-rank design with
  exogenous regressors and independent, equal-variance disturbances.
  The scale estimate is the residual norm divided by `sqrt(n-p)`, where
  `n` counts eligible rows and `p` counts columns.
* Use `hac_uncertainty(spec, trials; lags=0)` for the unadjusted HC0
  estimator of [White (1980)](https://doi.org/10.2307/1912934).
  This allows unequal variances under suitable exogeneity and independence
  conditions. It applies no `n/(n-p)` multiplier.
* For weakly dependent scores within independent records, `lags=L` includes
  within-record pairs at distances `j ≤ L` with weights `1 - j/(L+1)`.
  A score here is a regressor row times its fitted residual. With
  `horizon=h`, the design uses the corresponding direct forecast terms.
  Overlapping targets can induce dependence. Choose the bandwidth with the
  sampling mechanism in mind and check sensitivity. A fixed lag count alone
  gives no general consistency guarantee. See
  [Newey and West (1987), equation 5 and Theorem 2](https://users.ssc.wisc.edu/~behansen/718/NeweyWest1987.pdf).

The Bartlett sums restart at each record. If two visits to one rig share
an unobserved offset, the omitted cross-visit score pairs can matter even
when each record is long. Increasing `lags` never includes those pairs.
The same holds for the fragments of one run after gaps. If only a few readings
are missing, few pairs are lost. With many short fragments, as when every
fifth reading is missing, most of the dependence is lost. If neighbouring
scores tend to have the same sign, the standard errors are then too small.
Concatenating visits would introduce artificial neighbors and change lag
histories. Choose an analysis that represents the independent sampling
units. A label used for grouped validation does not change this covariance.
See [Cameron and Miller, sections II and VI](https://www.econ.ucdavis.edu/faculty/cameron/research/Cameron_Miller_JHR_2014_July_09.pdf)
on within-cluster dependence and few independent clusters.

For example, consider an intercept with four two-step residuals per
visit, `[1,2,2,1]` on both visits to rig A and their negatives on both
visits to rig B. With 16 rows each influence is the residual divided by
16. The lag-one Bartlett variance is `9/32`. Summing the influences within
each rig before squaring and adding gives `9/8`. This last calculation
illustrates cross-visit terms. Two rigs give little information about
sampling uncertainty, even when the visit count is large.

### What happens to a short record?

Evidence: **numerically verified**. Tests compare the moving windows with explicit sums over pairs of samples.

A two-sample run still contributes both diagonal terms and the two
lag-one cross products even if `lags=100`. The latter receive weight
`100/101`. Zero padding at the ends defines the weights. It creates
no observations. A one-sample run contributes only its diagonal term.

The implementation moves a window of width `L+1` across each record
and accumulates the outer products of the window sums, divided by
`L+1`. Two scores at distance `j ≤ L` appear together in `L+1-j`
windows. On a run of `r < L+1` samples, `L+2-r` successive windows
contain the entire run. The code counts that repeated sum once with
its full multiplicity. For `n` samples over all runs and `p` terms
this takes at most `2n` window updates and order `n p²` work, even
if many runs are much shorter than the bandwidth. The moving sums and
covariance sums retain the low parts of additions in Float64. The
lag-zero case uses a direct matrix product.

## From a standard error to an interval

Evidence: **synthetic evidence**. Coverage in simulations with known coefficients, 2,000 to 20,000 repetitions per row.

Multiply `stderr` by the quantile of Student's t with the returned `dof`, not
by 1.96. For a 95% interval use the 97.5% quantile, for example
`quantile(TDist(u.dof), 0.975)` with Distributions.jl. At `dof=8` it is 2.31.
With `ols_uncertainty` this is exact for a design fixed in advance and
independent normal disturbances of equal variance. No quantile makes
`hac_uncertainty` exact. Use the same one. If neighbouring scores are positively
correlated, as with overlapping targets, the covariance comes out too small in
short records, so read the result as a lower limit on the uncertainty. If they
are negatively correlated and `lags` is short, it can be too large instead. With
noise `e[k] - 0.5e[k-1]` the standard error was 1.2 to 2.2 times the true one.

Measured coverage of nominal 95% intervals on synthetic systems with known
coefficients:

| Case | t with `dof` | 1.96 | Mean error of the estimate |
|---|---:|---:|---:|
| OLS, 12 rows, 4 fixed columns | 94.9% [94.6, 95.2] | 91.3% | −0.003 |
| OLS, lagged output, pole 0.95, 60 rows | 90.3% [89.7, 90.9] | 89.5% | −0.039 |
| OLS, lagged output, pole 0.95, 1000 rows | 95.1% [94.1, 96.0] | 95.1% | −0.002 |
| HAC, ten steps ahead, pole 0.9, 5 runs of 100, `lags=0` | 51.9% [49.7, 54.0] | 51.8% | −0.038 |
| HAC, same data design, `lags=9` | 86.4% [84.8, 87.8] | 86.2% | −0.036 |
| HAC, same data design, `lags=30` | 87.2% [85.7, 88.6] | 87.2% | −0.031 |
| HAC, 5 runs of 1000, `lags=30` | 92.7% [91.4, 93.7] | 92.7% | −0.004 |
| HAC, 6 rigs with 4 visits and a shared offset, `lags=20` | 29.5% [27.5, 31.5] | 29.5% | +0.013 |
| One estimate per rig, same data design | 94.5% [93.4, 95.4] | 88.9% | −0.003 |

Brackets give the 95% simulation interval of the coverage, from 2,000 to
20,000 repetitions per row. The coefficient is that of an input column in the
first row, of the lagged output in the next six and the common offset in the
last two. The rows with a lagged output have a constant and a white input as strong as
the noise. With a weaker input the bias grows and the coverage falls below the table. Run `julia --project=. benchmarks/standard_errors.jl` with Julia
1.13.5 to regenerate the table, or add another seed as an argument.

* **Lagged outputs.** A regressor such as `Y(1)` depends on earlier
  disturbances, so the design is not fixed even when the noise is white. The
  estimated pole is then biased towards zero in short records. A standard
  error does not contain this bias. The ten-step rows with 5 runs of 100 show
  the same effect. It fades with longer records.
* **Overlapping targets.** Ten-step targets share nine shocks. `lags=0`
  ignores them and covers about half the time. Even with enough lags, 5 runs
  of 100 samples remain about 8 points short of the nominal level.
* **Repeated visits.** Here `hac_uncertainty` misses the offset that visits to
  one rig share. Fit one estimate per rig and use the spread between rigs.
  `paired_bootstrap(estimates, zeros(length(estimates)))` returns that
  interval, with one degree of freedom fewer than there are rigs.
  This needs records long enough for each estimate to be nearly unbiased. The
  bias of a lagged-output coefficient is the same on every rig, so more rigs make
  the interval shorter around the wrong value. For a pole of 0.9 and 30 samples
  per rig, coverage was 73% with 6 rigs and 6% with 20.

## Check leverage before interpreting a zero

Evidence: **numerically verified**. The example can be checked by hand.

A full-rank design can have a row with leverage one. Its fitted residual
is zero for every response. If that row alone identifies a coefficient,
HC0 can give zero standard error even with positive residual variance
elsewhere. See [Pötscher and Preinerstorfer, section 3 and footnote 7](https://doi.org/10.1017/S0266466623000269).

In this arithmetic example only the first input is nonzero. The fitted
coefficient is one. The seven remaining residuals are all one, and their
regressors are zero. Every HC0 score is therefore zero.

```jldoctest
julia> using NonlinearIdentification

julia> x = [1.; zeros(7)]; y = ones(8);

julia> o = ols_uncertainty(reshape(x,8,1),y);

julia> s = NARX([U(0)]; contemporaneous=[1]);

julia> h = hac_uncertainty(s,Experiment(y,x,1.); lags=0);

julia> (o.dof, only(o.stderr), only(h.stderr))
(7, 1.0, 0.0)
```

Avoid relying on asymptotic tests when a few rows or independent units
supply most of the information, the dependence across units is uncertain,
or the available series is too short to assess the relevant dependence.
Report the design, residuals, leverage and limitations. A zero score in
this example provides no evidence of exact knowledge of the coefficient.

## Rank, residuals and numerical range

Evidence: **numerically verified**. Standard errors after rounding were compared with those of the same synthetic design before it.

Both routines work in Float64. For the rank check every column is divided
by its length, as in `fit`. The design passes when its smallest singular
value then exceeds `rtol` times its largest. The default is stricter than
the one of `fit` for long records.

| Method | Default relative threshold |
|---|---|
| `fit` | `p * eps(T)` |
| `ols_uncertainty` and `hac_uncertainty` | the larger of `n * eps(Float64)` and `p * eps(T)` |

Here `T` is the precision in which the signals were recorded, or the matrix
stored. If matrix entries mix types, the coarsest one counts. Among signals that were recorded in unlike
precision it counts if `fit` would lose a rank, and the finest one otherwise. The check does not count the level that
[`standardize`](@ref) has subtracted, nor what rounding does in products, powers and functions, so read the
warnings of `fit` too. Rounding inside the calculation
can grow with the number of rows, but it happens in Float64. The term with
`p` covers the rounding of the stored regressors. That rounding is proportional to each
entry. On columns of unit length it moves each singular value by at
most `sqrt(p) * eps(T) / 2`, whatever the units and the length of the record.
Close to the threshold it can still change the weakest direction. The table
shows by how much.

Take two columns `x` and `x + g*z`, with `x` between 1 and 2 and `z` of unit
variance, and store them in Float32. The table compares the classical
standard errors with those of the design before rounding, over 10 records of
200 rows and 10 of 2,000.

| `g` | Error of the standard errors | Default |
|---|---|---|
| 1e-6 | 0.02% to 0.6% | accepted |
| 1e-7 | 6% to 15% | refused |
| 3e-8 | 34% to 48% | refused |
| 1e-8 | 60% to 70% | refused |

Units alone do not cause a refusal. The columns `1`, `P` and `P^2` with `P`
from 90 to 110 kPa in Pa are accepted in both precisions with 400, 2,000 and
100,000 rows. So were 3,000 random designs whose columns had units between
1e-15 and 1e15, and their standard errors agreed with those of the same
design without units within 1e-12.
`julia --project=. perf/stored_design.jl` repeats these checks. A Float32 design
converted with `Float64.(X)` before the call has lost the same digits, but the
function cannot know it. Pass `Float32.(X)` in that case.

A fit can return coefficients when inference rejects the design. Inspect the
singular values and the scientific meaning of the weak direction before
requesting any different tolerance. Reducing the threshold cannot create
information.

The calculation brings the columns to similar lengths with exact binary
shifts and uses refined singular directions. In weak directions a QR factorization of the
compensated, rotated and normalized columns supplies a basis for both
estimators. A compensated residual corrects the coefficients once.
Two projections remove residual components in the fitted column space.
The product and sum compensation follows
[Ogita, Rump and Oishi (2005)](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf).

These standard errors target the mathematical least-squares fit.
A rounded model can predict poorly in nearly dependent coordinates.
For columns `x` and `x + δz`, two large opposite slopes may lose their
small sum when stored. Subtracting large entries of the returned
covariance may also lose the variance of that sum. If the common slope
matters, use a well-conditioned equivalent basis such as `x` and `z`
when available and verify predictions directly.

## Resolving small residuals and scores

Evidence: **numerically verified**. Tests compare both standard errors with the closed forms.

A tiny nonzero HC0 error and an exactly zero one can look alike in
floating-point arithmetic. For a single regressor `x = [1; fill(d,8)]`
and response `y = [0; repeat([1,-1],4)]`, the slope is zero. The first
leverage is `1/(1+8d²)`. The OLS standard error is `1/sqrt(1+8d²)`
and the HC0 standard error is `sqrt(8)*abs(d)/(1+8d²)`. Setting
`d = 2.0^-52` makes the computed leverage round to one in Float64,
although the HC0 standard error is positive. Only `d = 0` gives zero
in this family. Both cases warrant the same caution about leverage.

## When to withhold the result

Evidence: **numerically verified**. Tests compare the results with exact rational arithmetic and provoke the refusals.

A rejected rank raises `ArgumentError`. Even a user-supplied `rtol=0`
can leave a tiny nonzero computed singular value for an exact alias.
Rank and weak-direction checks always precede the following calculations.

* For weak directions the code computes an orthonormal basis `Q` and
  coefficient vectors `R` such that `A*R = Q` for the working design
  `A` in exact arithmetic. It requires the compensated reconstruction
  error `norm(A*R - Q)` in Frobenius norm to be below 0.5. If `A*R`
  lost rank, it would vanish on some unit vector that `Q` maps to a
  unit vector. The resulting error would be at least one. The check
  leaves a factor of two for numerical error. Failing this check raises
  [`EstimationError`](@ref) with reason `:unsupported`.
* Let `u = eps(Float64)` and `κ` be the ratio of largest to smallest
  singular value. Use `t = max(sqrt(u), (n + p*κ)*u)` for the ordinary
  SVD and `t = max(sqrt(u), n*u)` after rebuilding weak directions by
  compensated rotation and QR. The condition term screens for leakage
  from the computed column space. The square-root floor requests a check
  when cancellation could cost half the working digits. This matters
  even for a single regressor. Moving its largest entry away from the
  first row can expose rounding in a small element of a singular vector.
  These triggers leave the rank test unchanged and provide no general
  relative error guarantee.
* A projected residual norm at most `t` times the initial compensated
  norm, or at most `(p*u)^2` times the response norm in the same units,
  triggers a check for interpolation. The second comparison helps when
  summing the low parts of the compensated residual has also lost digits.
  A fast check verifies exact products, additions, each fitted response
  and reversible scaling of the coefficients. It can certify simple
  exact fits even on long records.
* For HAC with nonzero residuals, a row of residual-weighted influences
  with norm at most `t` times the product of the unweighted row norm and
  residual norm requires verification. This includes an apparent zero.
  A one-column design with exactly one nonzero entry certifies a zero
  score directly because that row always fits.

When these checks leave the residual or a score unresolved, small
problems use exact integer and rational arithmetic on the stored Float64
data. Binary shifts remove column units. The code verifies the inverse of
the integer design's Gram matrix and recomputes the complete covariance,
including within-record Bartlett sums. Standard errors are rounded
directly from exact variances. This step leaves the caller's precision
unchanged. It cannot restore information already lost when the input was
formed, transformed or converted.

The exact solve is bounded. Let `b` be the number of 256-bit blocks
needed by the widest design column or response after factoring out a
common binary power separately for each vector. Use at least one block.
With `m` records and `L = 0` for OLS, the limits are

* `n ≤ 4096`,
* `p*b ≤ 8` and
* `(n + L*m)*(p*b)^2 ≤ 16384`.

These limits apply only to the exact solve. If verification needs more
work, the routine raises `:unsupported`. A perfect fit also requires all
coefficients to be exactly representable in the reported units. For
example, `x = fill(3.,8)` and `y = ones(8)` would require the exact
coefficient `1/3`, so the routines withhold the result. Check a
better-conditioned basis or use a separate higher-precision calculation
if needed.

Changing the basis or the response units can alter the screening
decision, the bit budget required or the representability of the result.
Equivalence also requires the stored transformed inputs to retain the
original information. With the same stored rows, columns and rank
tolerance, OLS and HAC share the same point estimate. In small designs
both check for poorly resolved HC0 scores. A noisy run can obscure a
precise difference between two other runs even in a well-conditioned
design. A further HAC covariance check retains the shared point.

A positive standard error below one Float64 spacing at the coefficient
triggers exact verification. For example, the mean of eight alternating
values `1.0` and `nextfloat(1.0)` lies halfway between representable
numbers. Even the nearest Float64 is more than one standard error away.
In this case the routine warns and returns the covariance computed
before rounding the estimate. Subtract 1 from the response first and
report the resulting offset separately. Adding 1 back in Float64 loses
it again. An avoidable error larger than one standard error fails
verification. This numerical check has no significance-test interpretation.

Standard errors are computed before restoring the scale of the covariance.
A positive diagonal variance that rounds to zero raises `:underflow` even
if the standard error alone would fit. An unrepresentable large result
raises `:overflow`. Rescale channels and repeat in suitable units. These
checks do not guarantee relative accuracy of tiny off-diagonal entries or
of every linear contrast.
