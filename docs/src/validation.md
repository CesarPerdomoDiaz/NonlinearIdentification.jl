# Validation across experiments

Reserve the final test before picking a delay, a dictionary, a term budget or a
regularization strength. Give `tune` only development records. A trial identifier
indicates an independent lag history. A group can put related records from the
same flight, machine or subject in one fold.

Evidence: **implemented**. Tests cover these functions. Error rates and coverage come from simulations and have their own line.

## Choose a structure

Evidence: **implemented**. Tests cover the folds, losses, ties and failed candidates on small synthetic records.

The following four records have different lengths and a known one-sample
delay. Two records share each acquisition group.

```jldoctest
julia> using NonlinearIdentification

julia> function record(i)
           u = [sin(1.7k + i) + 0.2cos(0.3k) for k in 1:(40+i)]
           Experiment([0.; 3 .* u[1:end-1]], u, 0.2; id="trial-$i")
       end;

julia> dev = record.(1:4);

julia> choices = [(NARX(Term[U(2)]), LeastSquares()),
                  (NARX(Term[U(1), U(2)]), FROLS(max_terms=1))];

julia> cv = tune(choices, dev; groups=[:a, :a, :b, :b]);

julia> (cv.best, cv.warmup, cv.history[2].frequency)
(2, 2, [[1.0, 0.0]])

julia> spec, solver = cv.chosen;

julia> m = fit(spec, dev, solver);

julia> unseen = record(5);

julia> p = simulate(m, unseen.u; history=prefix(unseen, cv.warmup));

julia> only(metrics(p, unseen)).rmse < 1e-10
true
```

`cv.chosen` is not yet fitted to all development records. The lines above do
that by hand. `tune(choices, dev; groups=[:a, :a, :b, :b], refit=true)` adds
that fit and stores it in `cv.model`. For ELS it stores the model itself, and
only if the iteration converged.

Printing `cv` shows every fold and is hard to read. This line gives the loss
and the warnings of each candidate:
`[(i, round(h.loss; sigdigits=3), h.estimator_warnings) for (i, h) in enumerate(cv.history)]`.
For the `rows` of a `scorecard` use
`[(r.model, r.trial, r.evaluation, r.horizon, round(r.rmse; sigdigits=3), r.status) for r in rows]`.

By default each record defines a separate group. When several records
come from the same equipment, check the label column before splitting.
For example, `5.0` and `"5"` can refer to the same rig. If any label is
floating point, `tune` and `compare_direct` require numeric labels throughout
and reject boolean flags or a mixture of positive and negative zero.
Equivalent numbers such as `5` and `5.0` stay together. Resolve aliases
from the acquisition log before passing `groups`.

A single continuous record supports expanding windows. For a record of
2,000 samples,
`tune(choices, d; split=:chronological, cutoffs=[1000, 1500])` trains on
samples 1–1,000 then 1–1,500. The corresponding validation segments are
1,001–1,500 and 1,501–2,000. Each segment starts a new lag history and
supplies its own initialization samples. Keep raw filters and transformations
inside each training fold. Passing a signal filtered across the split would
leak information before this package sees it.

The maximum configured lag across all candidates determines the common
warm-up. Supply `warmup` to increase it. In simulation the model sees the
record's input sequence and only this initial output prefix. The default
objective is free simulation. To find a delay use the one-step error instead, see
[which loss finds a delay](delays.md#Which-loss-finds-a-delay). `objective=:prediction` measures one-step error
and `objective=:horizon, horizon=5` scores the rolling five-step predictor
starting at sample `warmup + 5`. Inputs measured after the forecast origin
make these conditional replays. To score forecasts instead, pass one
[`InputPlan`](@ref) per trial with `plans`. See
[What did the forecast know?](forecasting.md).

Each fold averages output RMSE within a record, then averages over its
records. The candidate loss is the arithmetic mean across folds. Prespecify
`scales` in output order to divide each RMSE by a meaningful tolerance when
units differ. `weighting=:rows` or `:records` only affects training. An
unsuccessful ELS fit or divergent rollout invalidates the candidate. A tie
goes to the earliest candidate. `ties` lists every candidate within `tie_tolerance` of
the best loss. This allowance for rounding depends on the scored target
magnitudes and the working precision. Standardized direct fits use Float64
even if the original measurements use Float32. A tie gives no evidence of
statistical equivalence. If all fail, `best` and `chosen` are `nothing`.
A fold fails when its
records cannot support the estimator, for example because a forced input never
changes or a term is undefined for some sample. It keeps its `reason` and gives the candidate an infinite loss. Other
candidates continue. Inspect the fold history before refitting.

`cv.history[i].folds[j]` records the training and validation IDs, selected
dictionary indices, coefficients, convergence information and each record's
scores. The `frequency` vectors give the fraction of converged fits retaining
each dictionary term in declaration order, separately by output. Forced
terms enter every fit by construction. A stable error with frequent swaps
between adjacent delays suggests that several structures describe the data
similarly. Overlapping folds cannot establish independent selection
probabilities.

Inspect `fold.stops`, `fold.ranks` and `fold.conditions` in output order.
They describe the returned equations, including diagnostic iterates, and
are empty when fitting throws an estimation error. For ELS, also inspect
`fold.initial_stops` for the deterministic selector. A FROLS numerical
stop retains the last accepted support. It adds `:numerical_failure` to
`fold.warnings` and the candidate's `estimator_warnings`. Its forecasts
remain eligible for scoring. A finite loss can therefore carry a warning.

In `compare_direct`, `summary[i].numerical_failure_folds` counts affected
folds. The separate `failed_folds` count still tracks nonfinite loss.
Inspect `refit_stops` and `refit_warnings` for the chosen model. Its
full-data fit can stop for a different reason than any individual fold.

For an unattended assessment, decide before scoring whether a numerical
stop invalidates the chosen procedure. Set `numerical_stop=:withhold`
in [`assess_direct`](@ref) to skip holdout predictions after such a stop
in any selected fold or the final refit. Check for `status=:numerical_stop`.
The development comparison remains available and no fallback model is
chosen. The default `:retain` keeps the forecasts and warnings. Rank
deficiency in ordinary least squares is a separate diagnostic.

### Compare against the last value

Evidence: **synthetic evidence**. One simulated process, with one training record and one fresh record.

A model earns its place by beating a forecast that needs no fit. Holding the
last measured value is a model with one fixed coefficient, so it goes through
the same scoring on the same targets.

```jldoctest
julia> using NonlinearIdentification, Random

julia> function run(id, seed; n=400)
           rng = Xoshiro(seed); u = randn(rng, n); y = zeros(n)
           for k in 2:n
               y[k] = 0.9y[k-1] + 0.2u[k-1] + 0.05randn(rng)
           end
           Experiment(y, u, 0.1; id)
       end;

julia> train, fresh = run("train", 1), run("fresh", 2);

julia> hold = fitted(NARX([Y(1)]), train, [1.0]);

julia> spec = NARX([Y(1), U(1)]);

julia> errors(model, h) = [round(r.rmse; digits=2) for r in
           scorecard(["hold" => hold, "arx" => model], fresh; horizons=[h], simulation=false)];

julia> errors(fit(spec, train), 1)
2-element Vector{Float64}:
 0.2
 0.05

julia> errors(fitdirect(spec, train; horizon=5), 5)
2-element Vector{Float64}:
 0.38
 0.32
```

One step ahead the model is four times better than the hold. Five steps ahead it
is 17% better, because the next inputs are not known yet. Use a direct model from
[`fitdirect`](@ref) for this comparison beyond one step. It sees only
measurements up to the origin. The rolling prediction of an ordinary fit reads
the inputs measured after the origin. Here it would score 0.09 at five steps,
which is a replay and not a forecast.

Use one hold per output, `NARX([[Y(1,1)], [Y(1,2)]])` with coefficients
`[[1.0], [1.0]]` for two. Report the ratio of the two errors. If the fitted model
does not beat the hold at the horizon you need, it has no use there yet.

## Report trajectories and residuals

Evidence: **synthetic evidence**. The rates come from 4,000 simulated draws of one first-order process.

`metrics(p, d)` returns one summary per output in native measurement units.
The bias uses predicted minus measured. The 95th absolute-error percentile
uses linear interpolation between adjacent order statistics. Norm fit in
percent is `100 * (1 - norm(prediction - y) / norm(y - mean(y)))`. It can
be negative and is undefined for a constant observation. Set `start` to
compare rolling horizons on a common suffix. A diverged path yields infinite
RMSE, MAE and absolute p95, undefined bias and fit. Report `p.first_invalid`,
the requested sample count `n` and the length `nfinite` of the finite prefix.
Never report prefix error as the full-run score.

For conventional residual diagnostics use measurement minus prediction.
`diagnostics(p, d; maxlag=10)` estimates Pearson correlations on overlapping
scored pairs, centring both members over the overlap. It returns one row per
output, so read `only(diagnostics(p, d)).acf` for a single one. Index 1 is zero lag.
Column `k+1` compares the current residual with values `k` samples earlier.

| Field | Current quantity | Earlier quantity |
|---|---|---|
| `acf` | residual | residual |
| `squared_acf` | squared residual | squared residual |
| `input` | residual | input |
| `squared_input` | residual | squared input |
| `squared_residual` | squared residual | input |
| `squared_pair` | squared residual | squared input |
| `input_residual` | residual | residual times input, from lag one |

These include the five tests that
[Billings and Chen (1989)](https://doi.org/10.1080/00207178908953473) use for
polynomial NARMAX models. The paper also uses negative lags in three of them.
`diagnostics` reports lags from zero upwards only. `input_residual` can detect an
omitted term such as `U(1)*E(1)`, which the other fields can miss entirely. It
pairs both factors at the same lag, so it does not see `U(1)*E(2)`.

For one-step predictions `band` holds `1.96/√pairs` at each lag. With known
coefficients and independent innovations of constant variance, about one
correlation in twenty falls outside it from lag one on. At lag zero `acf` and
`squared_acf` equal one by definition. In a control loop that uses the present output, the input contains
the present innovation, so the fields with an input can leave the band at lag zero for a correct model too. Estimated coefficients change the rate:

| Correct first-order model, 1,000 scored samples | `acf` at lag one outside | `input` at lag one outside |
|---|---:|---:|
| Coefficients known | 4.6% | 4.9% |
| Scored on the training record | 0.9% | 0.0% |
| Fresh record, fitted on 1,000 other samples | 10.1% | 16.8% |
| Fresh record, fitted on 250 other samples | 21.6% | 38.3% |

These are synthetic rates from 4,000 draws of `examples/residual_band.jl`, with
standard errors below 1%. The process is `y[k] = 0.7y[k-1] + 0.5u[k-1] + e[k]`,
and its input and noise have unit variance. The `acf` rates depend on both
coefficients and on the noise. On a fresh record the error of the coefficients
leaves a small dependence on the regressors. A crossing there does not prove a
missing term, so compare its size with the effect that matters to you. Over all seven fields at
lags one to ten, the correct model crossed somewhere in 96% to 99% of the
records. Changing noise
variance and outliers invalidate the band. It is `missing` for simulations and
longer horizons, whose errors are serially dependent.

Input arrays have one row per channel. A constant segment or fewer than two
pairs yields `missing`, as does a failed trajectory. One-step innovations
and multi-step errors have distinct dependence structures. With feedback,
the controller can respond to disturbances in the output, so correlations
alone cannot identify causal direction.

### Residuals of a model with noise terms

Evidence: **synthetic evidence**. 1,000 simulated records of one process with two poles, from `examples/residual_band.jl`.

The innovations of a prediction start from zeros,
also on the training record, whose start the fit had estimated, and with slow zeros of the noise model that error lasts into the scored samples. It
pushes the residuals of a right model out of the band. Score from a later sample on, with `start`. On a fresh record the error of the fitted
coefficients adds a little. For the poles 0.9 and 0.6, white sensor noise and 2,000 samples:

| `acf` outside the band at lag | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Coefficients known | 16.7% | 15.6% | 13.6% | 13.0% | 12.6% |
| Coefficients known, `start=103` | 4.9% | 3.7% | 5.0% | 5.1% | 4.1% |
| `ELS`, scored on its training record | 9.5% | 13.0% | 13.1% | 11.3% | 11.8% |
| the same, `start=103` | 0.1% | 2.1% | 2.9% | 4.4% | 3.0% |
| `ELS`, fresh record, `start=103` | 13.1% | 8.4% | 9.5% | 6.0% | 6.9% |

So with a later `start` a right model leaves the band about as often as it should. On a fresh record it does so somewhat more often, most at lag one, so a
single crossing is no proof that a term is missing. One far beyond the band deserves a look.

### Check the physical interaction you suspect

Evidence: **synthetic evidence**. One simulated mixer without noise, with separate records for fitting, inspection and confirmation.

Two independent zero-mean inputs can leave the residual uncorrelated
with either channel and with either channel squared, even when their
product explains the entire missing signal. For example, suppose a
mixer responds to `x + z + x*z` one sample later. Independence and
symmetry make the product orthogonal to the separate input terms.
A time-white product also leaves no systematic autocorrelation.

Run `julia --project=. examples/interaction_audit.jl` from the checkout.
The example specifies the product before fitting. It uses separate
records for fitting, residual inspection and confirmation. On the
inspection record the largest absolute correlation in `acf`,
`squared_acf`, `input`, `squared_input` and `squared_residual` was
0.0163 or less. Only `squared_pair` showed that something is missing.
It was 0.60 at lag one for both inputs, with a band of 0.011, but it does
not name the product. Pairing the residual at sample
`k` with `x[k-1]*z[k-1]` gave a correlation above 0.9999.
On the third record the affine RMSE was about 0.334 and the model
including the product reproduced the noiseless signal to roundoff.
If you search many products after seeing residuals, treat the search
as model selection and reserve a new record for confirmation.

## Quantify uncertainty

Evidence: **synthetic evidence**. Simulated differences with a known mean. Coverage called exact is integrated without random numbers.

For a specification fixed in advance, `ols_uncertainty(spec, trials)` returns
the coefficients, their `stderr` and the matching `terms`. For a fixed matrix
of regressors `X`, use `ols_uncertainty(X, y)`. Both recompute
ordinary least squares via SVD. It estimates noise variance as residual
sum of squares divided by rows minus columns. For singular values `s` and
right singular vectors `V`, the covariance estimate is this variance times
`V * Diagonal(1 ./ s.^2) * V'`. The function rejects deficient rank and
nonpositive residual degrees of freedom. The standard errors assume a
prespecified exogenous design and independent equal-variance disturbances.
Selection, ridge shrinkage, endogenous feedback and correlated residuals
require separate inference.

For comparative performance, align two loss vectors by trial and call
`paired_bootstrap(candidate, baseline)`. Negative differences favor the
candidate for a lower-is-better loss. The result holds the mean difference
`estimate`, its interval from `lower` to `upper`, and the `stderr` and `dof`
behind it. With `block=1`, the setting for independent groups, this is the
paired Student-t interval. For records in time order that affect their
neighbours, a longer `block` takes the standard error from the spread of all
complete moving blocks. The number of overlapping blocks sets the scale and
the degrees of freedom. Fewer than two complete blocks raise an error.

`replicates` holds the mean differences after resampling blocks of pairs
with replacement, using equally probable starts with a full block available.
The final block is truncated to the observed length and no block wraps from
the final trial to the first. `draws` and `seed` affect the replicates only,
never the interval. Do not use percentiles of the replicates as an interval.
They cannot leave the range of the observed differences. For normal data and
`block=1` this alone rules out a 95% level with five or fewer pairs.

Measured coverage of the nominal 95% interval on synthetic differences:

| Pairs | Normal, `block=1` | Normal, `block=3` | Noisy candidate | Lognormal | Percentiles, normal |
|---:|---:|---:|---:|---:|---:|
| 2 | 95.0% | refused | 90.9% | 89.9% | 50.5% |
| 3 | 95.2% | refused | 86.6% | 83.6% | 74.4% |
| 5 | 94.8% | refused | 85.5% | 82.0% | 83.3% |
| 10 | 94.6% | 97.0% | 88.1% | 83.7% | 91.1% |
| 20 | 94.7% | 95.0% | 90.0% | 86.5% | 92.3% |
| 50 | 94.8% | 94.6% | 92.8% | 90.0% | 94.4% |

The last three columns use `block=1`. "Noisy candidate" is a difference of
two squared errors in which the candidate has twice the standard deviation
of the baseline. Each entry comes from 10,000 repetitions, with a 95%
simulation error of at most 0.8 points. The percentile column has 2,000
repetitions and an error of at most 2.2 points. Run
`julia --project=. benchmarks/paired_interval.jl confirm` with Julia 1.13.5
to repeat the study.
With `exact` instead of `confirm`, the script integrates the coverage for
normal differences without random numbers. It is at least the nominal level
for 2 to 50 pairs, every allowed block and levels of 80, 90, 95 and 99%.

Squared errors are often skewed, and the table shows the cost. In the noisy
and lognormal columns nearly every miss put the interval below the true
difference, which flatters the candidate. A candidate that fails badly once
in a while looks better than it is until such a failure is sampled. Plot or
list every paired difference next to the interval, above all with fewer than
about 20 groups.

The level holds for one comparison chosen before looking at the scores. With 5
candidates that are no better than the baseline and 10 pairs, the best-looking
one appeared significantly better in 8.2% of simulations, and with 20 candidates
in 18.6%, instead of 2.5%. `level=1-0.05/m` for m candidates brought this down
to 1.6% and 1.3%. A long block gives the first and last records less weight. If
these are five times noisier than 48 others, as start-up and shutdown can be,
the exact coverage falls from 95.7% at `block=1` to 90.3% at `block=5`. Run
the script with `limits` to repeat both results.

A block must also outlast the dependence between records. With 60 pairs and
a correlation of 0.6 between neighbours, decaying as `0.6^lag`, the exact
coverage is 67% at `block=1`, 88% at `block=5` and 92% at `block=10`. Check
the sensitivity to several block lengths. One flight still supports only
within-flight conclusions. Report instability counts separately, because an
interval on surviving runs alone conditions on success.

```@docs
metrics
diagnostics
tune
paired_bootstrap
ols_uncertainty
```
