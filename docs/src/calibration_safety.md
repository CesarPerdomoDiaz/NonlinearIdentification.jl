# Score complete units and report interruptions

Choose the event before collecting data. Suppose each rig has two scheduled
visits of five samples. At each eligible origin, predict two samples ahead
using the measurements available through that origin. Success for a new rig
requires every eligible forecast on both visits and every output to cover
its target.

Evidence: **implemented**. Tests cover labels, visit counts, ranks and interval endpoints. Real coverage depends on how the units were chosen.

| Call | Required observations | What it establishes |
|---|---|---|
| `run_interval` | A history through one eligible origin | One forecast and its inclusive bounds. The target may still be in the future. |
| `assess_run` | One complete visit | Whether every eligible target of that visit was covered. |
| `assess_unit` | All scheduled visits for one fresh unit | Whether the entire unit was covered. |

A prefix suffices to issue a forecast. It cannot certify coverage of a
complete visit. One covered visit can belong to a unit that later fails or
never returns.

## Protect the roster

Before fitting, fix the candidate set, horizon, scales, coverage level,
sample count and visit IDs for each unit. Keep development, calibration and
assessment units disjoint. Check the planned mapping of record ID to unit,
including any units that disappeared altogether. Keep each label paired
with its record when reordering. Uniqueness and visit counts alone cannot
detect two records exchanged between units.

Passing `groups` alone to `calibrate_runs` groups the development folds
only. To rank whole rigs, supply `training_units`, `calibration_units` and
`visits` together.

This small deterministic example checks the calibration roster before
fitting. It uses a low level to illustrate the rank with two calibration
units. The point forecast is zero. Only the last observation on the
second fresh visit falls outside the band.

```jldoctest
julia> using NonlinearIdentification

julia> function complete(ds, plan, n)
           ids = [strip(d.id) for d in ds]
           allunique(ids) && Set(ids) == Set(keys(plan)) && all(d -> length(d) == n, ds)
       end;

julia> planned = Dict("C1"=>:C, "D1"=>:D, "C2"=>:C, "D2"=>:D);

julia> fresh_plan = Dict("E1"=>:E, "E2"=>:E);

julia> visit(id, y) = Experiment(fill(y, 5), 1.; id);

julia> dev = [visit(i, 0.) for i in 1:4];

julia> cal = [visit("C1", 1.), visit("D1", 2.), visit("C2", 3.), visit("D2", 1.)];

julia> (complete(cal, planned, 5), complete(cal[[1,3]], planned, 5))
(true, false)

julia> @assert complete(cal, planned, 5)

julia> labels = [planned[strip(d.id)] for d in cal];

julia> b = calibrate_runs((mean=NARX([constant()]),), dev, cal;
           training_units=[:A,:B,:A,:B], calibration_units=labels,
           visits=2, horizon=2, level=2//3);

julia> (b.rank, b.scores, b.widths)
(2, [3.0, 2.0], [3.0])

julia> a = visit("E1", 3.); short = Experiment(zeros(3), 1.; id="E2");

julia> point = run_interval(b, short; unit=:E);

julia> (point.status, point.target, only(point.upper))
(:ok, 5, 3.0)

julia> (assess_run(b, a; unit=:E).covered, complete([a,short], fresh_plan, 5))
(true, false)

julia> c = Experiment([0., 0., 0., 0., 4.], 1.; id="E2");

julia> @assert complete([a,c], fresh_plan, 5)

julia> result = assess_unit(b, [a,c]; unit=:E);

julia> (result.score, result.covered, result.failed)
(4.0, false, false)
```

The example assumes unique, trimmed planned IDs. Derive labels from
the plan by ID. The package checks labels, lengths and declared visit
counts, but it infers run length from the calibration records. If every
record is cut short equally, or a whole rig disappears, those records
alone cannot reveal the loss. A record with a reassigned ID also requires
an independent provenance check.

## Interpret the rank

Evidence: **implemented**. Tests cover the rank and endpoint arithmetic. The coverage bound is a mathematical argument that assumes exchangeable units.

Select and refit on development units only. Given that fit, let the
calibration units and one new unit be exchangeable under the same visit
protocol. For each unit take the maximum scaled absolute error across
visits, eligible rolling origins and channels. Dependence inside the unit
is allowed. For `n` calibration units and rational level `q`, take rank
`k = ceil(Int, (n+1)*q)`. With finite scores and attainable finite bands,
the chance of covering the complete fresh unit is at least `k/(n+1)`.
With distinct scores the fresh rank is uniform. Ties at the cutoff count
as hits. This is the split conformal rank argument applied to one score
per unit. See [Diquigiovanni, Fontana and Vantini, sections 2–3](https://arxiv.org/pdf/2106.01792).

Use a rational level to encode an exact protocol fraction. For a floating
level, attainable fractions are rounded to the level's precision before
comparison. A stored `BigFloat` request keeps its own precision even when
the caller later changes arithmetic settings. Record the achieved rank
and fraction `k/(n+1)` with the requested level.

In the only test on measured units so far, [battery cells](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/experiments/cells/README.md), a 90 % band covered
1 of 54 cells of a new laboratory, where the assumption did not hold, and 114 of 140 new cells of the known ones, too few to show 80 %
(independent experimental validation).

The claim averages over calibration and a fresh unit. It gives no nominal
guarantee conditional on a specific history, regime or successful issuance.
The forecasts use new measurements at each origin. Separate horizons
calibrated individually have separate coverage events.

Use the returned `lower` and `upper` for inclusive comparisons. Multiplying
a rounded scaled error by its scale can move an endpoint past a tied
measurement. For example, `(1.0/49.0)*49.0` is just below one.
`run_interval` inverts the same floating-point score as assessment.
`widths` reports the nominal half-widths. A nonzero discrepancy whose
scaled value rounds to zero receives the smallest positive Float64 score.
With such extreme scales, rescale the data to retain useful precision.

## Account for missing and failed runs

Evidence: **implemented**. The package applies the infinite score and withholds the band. Keeping the roster is your task.

- Keep the original roster and all attempted panels in the denominator.
  Under a strict completeness policy, withhold the band if any calibration
  visit is absent or partial. Never rerank after silently dropping a rig.
- A failed forecast on an observed visit gives that unit an infinite score.
  An unattainable rank or nonfinite selected width prevents issuance.
  Check `status` before using bounds. Count a failed fresh path as a miss.
- Record incomplete fresh units even when no band was issued. An operational
  hit requires issuance, a complete fresh unit and joint coverage. Report
  issuance, incomplete units, forecast failures, hits per attempted panel,
  hits among issued panels and finite widths separately.

For related diagnostics, [selection stability](@ref selection_stability)
resamples independent groups, with repeated visits kept together. Its
fixed-history spread describes successful forecasts only. For a prespecified
equation, [Bartlett covariance](@ref hac_uncertainty) includes within-trial
lags and excludes cross-trial pairs, following the weights in
[Newey and West, equation 5](https://doi.org/10.2307/1913610). Repeated visits
with dependent errors cannot be assumed independent for that calculation.
Neither diagnostic supplies a calibrated prediction band.
