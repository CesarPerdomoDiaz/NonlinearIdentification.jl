# Working with experimental signals

Start by asking what the estimate will be used for. Is the next command
known? Are the runs independent, or are they periods of one experiment?
Does feedback make the command depend on sensor noise? The answers determine
which observations and error estimates are appropriate.

Evidence: **implemented**. Tests cover scaling inside folds, group resampling and the serial covariance. The examples are synthetic.

Choose the next check to match the claim you plan to make.

| Decision | Evidence to examine |
|---|---|
| Can I estimate a particular coefficient? | Compare ranks, the normalized spectrum and probe leverage in [Forecast without future inputs](direct.md). |
| Will the selected forecast travel to another rig? | [Reserve whole units and assess a frozen model](grouped.md). |
| Can I issue a band if visits are missing? | [Score complete units and report interruptions](calibration_safety.md). |
| Does the controller react to measured disturbances? | [Estimate a law under feedback](feedback.md). |
| Are arrivals delayed? | [Fit a stream without storing its history](streaming.md). |

## Keep the assessment run out of preprocessing

Evidence: **implemented**. Tests confirm that changing a held-out run alters neither the scaling nor the coefficients of its fold.

For [imported experiments](records.md), keep channel order, units and
timestamps. Split at outages, clock resets and trial boundaries. Compute
any time-dependent features using only measurements available at the origin.
A centered smoothing filter can leak future observations even when applied
separately to each record.

Here four sensor runs share a quadratic response with a two-sample delay.
The large offset is in the recorded input. The limit of 20 applies to the
forecast in volts. Reserve run five before estimating any means.

```jldoctest
julia> using NonlinearIdentification

julia> function sensor(i)
           u = 5000 .+ sin.((1:80) .* (0.13+0.01i))
           x = u[1:end-2] .- 5000
           y = [10.;10.;10 .+ 0.6 .* x .+ 0.2 .* x.^2]
           Experiment(y,u,0.1;id=i,yunits=["V"],uunits=["mA"])
       end;

julia> train = sensor.(1:4); assessment = sensor(5);

julia> choices = (linear=NARX([constant(),U(1)]), quadratic=NARX([constant(),U(1),U(1)^2]));

julia> result = compare_direct(choices,train;horizon=2,preprocess=:standardize,limit=20.);

julia> (result.chosen, result.refit_failure)
(:quadratic, nothing)

julia> row = only(scorecard(result.model,assessment;limit=20.));

julia> (row.unit,row.rmse < 1e-10)
("V", true)

julia> stats = fit_scaling(train); z = standardize(stats,assessment);

julia> unstandardize(stats,z).y ≈ assessment.y
true
```

With `preprocess=:standardize`, the equation uses
`z = (measurement - center) / scale`. Statistics are pooled across all
samples of that fold's training trials. `weighting=:records` changes the
regression weights only. A constant channel maps to zero on the training set. So
does a channel whose whole range is at most 9.1e-13 of its largest value, or
9.5e-7 if any training record is in Float32 and 7.8e-3 if one is in Float16, since rounding alone can look like
that. If such a channel varied at all, the fit carries the warning
`:variation_ignored`. It appears in the printed model, the fold and refit
warnings, the scorecard and `design_report`. The scale of the channel in
`model.scaling` is then exactly one, and its terms or its response are lost.

If the variation is real, subtract the known offset before converting or storing
the records.

A `Float32` log that was exported to text is read back as Float64, and the
narrower limit then applies. A setpoint that only flickers in its last Float32
digit keeps its own tiny scale, without a warning, and a later step of that
setpoint can ruin every forecast. Convert such channels with `Float32.(x)`, or
round them to the resolution of the sensor. Before forecasting at a new
operating point, call [`design_report`](@ref) with `probe_leverage=true`.

### A small signal on a large offset

Evidence: **synthetic evidence**. Two simulated examples, medians of 20 runs.

Two synthetic examples, each trained on four records of 240 samples with
sensor noise of 1 percent of the response. The numbers are the RMS difference from the
noise-free response of a fifth record, as the median of 20 runs
(`julia --project=. perf/offset_channels.jl`):

| Output | standardized | not standardized | offset subtracted first |
|---|---|---|---|
| 1e7 Hz oscillator, response 1e-6 Hz, Float64 | 1.0e-6 Hz | 2.0e-9 Hz | 6.5e-10 Hz |
| 1 atm in Pa, response 0.012 Pa, Float32 | 0.013 Pa | 0.0023 Pa | 7.8e-6 Pa |

`preprocess=:none` can also help, but not always. With the same Float32 pressure
as an input, the raw channel is indistinguishable from the intercept, and the fit is
as poor as the standardized one. In later records a channel of scale one is set to
zero if it stays within 9.5e-7 of its center, relative to that center, also in
Float64, or within 7.8e-3 if it was recorded in Float16. [`ChannelScaling`](@ref) gives the details.

### Inspect the scaling

Inspect `result.history.linear.folds[1].scaling` and `result.model.scaling`.
These should generally differ. Save the entire direct model. The raw-array
forecast takes physical measurements. Do not standardize them twice.

Centering changes the meaning of polynomial terms, custom functions and
ridge penalties. Include an intercept when appropriate. For a known
dimensional law, retain the original units. To scale an ordinary fit
explicitly, use `fit_scaling`, then `standardize` with that fixed transform
on each run. Its prediction is in transformed coordinates. Automatic
inversion currently applies only to direct fits with built-in preprocessing.

For long recordings use `design_report(spec,train;horizon=2,blockrows=512)`
before fitting. The ranges still describe individual measurements. The
spectrum comes from compressed QR factors. Set the same preprocessing
option in the report and the estimator. Passing `blockrows` to
`compare_direct` also bounds the design buffer in every fold and refit.

## Separate two uncertainty questions

Evidence: **implemented**. Tests compare the serial covariance with a dense calculation. The spread after selection has no guaranteed coverage.

**How much does the chosen equation change across experimental units?**
Use `selection_stability` with the same candidates, groups, lead, scaling and
margin as in selection. It draws whole independent units with replacement.
Repeated copies of a unit are left out together, and count with their original
draw multiplicity in fold averages. Avoid using individual overlapping
windows as units. For repeated runs on the same machine, group by machine
if machines are the independent units.

```jldoctest
julia> using NonlinearIdentification

julia> runs = [Experiment(fill(0.1i,20),1.;id=i) for i in 1:6];

julia> probe = Experiment([0.],1.;id="fixed history");

julia> r = selection_stability((mean=NARX([constant()]),),runs;horizon=1,probe,draws=25,seed=8);

julia> only(r.summary).selected == r.accepted && only(r.spread).n == r.accepted
true
```

The optional probe asks how much the fitted mean moves at a fixed history.
Use a prespecified operating point. Inspect `r.replicates` for rejected,
degenerate and failed draws. Selection counts include successful refits
even if a probe fails. Quantiles use only successful probe forecasts.
A wide spread is a sensitivity warning. These quantiles omit future
measurement noise and have no guaranteed coverage after model selection.
With very few independent groups, report the individual results.

**How uncertain are the coefficients of a prespecified equation?** Use
`hac_uncertainty` for unpenalized least squares with exogenous score
conditions. The Bartlett weight at distance j is `1-j/(lags+1)` through
the requested bandwidth. There are no cross-trial pairs. For direct
forecasts, overlapping windows alone can induce dependence. The horizon
is not an automatic choice of bandwidth. Report a sensitivity analysis.

```jldoctest
julia> using NonlinearIdentification

julia> u = sin.((1:150) ./ 7); d = Experiment(cos.((1:150) ./ 6),u,1.);

julia> s = NARX([constant(),U(1)]);

julia> all(L -> hac_uncertainty(s,d;lags=L).nrows == 149,(0,5,10))
true
```

Neither approach repairs coefficient bias under feedback. For a comparison
of two already fixed predictors, use [paired losses](validation.md).
See [Newey and West](https://www.nber.org/papers/t0055) and
[Leeb and Pötscher](https://doi.org/10.1017/S0266466605050036).
