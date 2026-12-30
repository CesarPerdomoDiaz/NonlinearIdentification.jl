# Reserve whole units and assess a frozen model

Suppose each bench has one run with a two-sample transport delay.
Before computing any scores, set aside units 7–25 for calibration and
unit 26 for the final assessment. Here all units use the same synthetic
protocol. The forecasts have a common horizon of 0.2 s.

Evidence: **implemented**. Tests cover the rank and unit checks. The coverage results further down come from simulations, except one on battery cells.

```jldoctest
julia> using NonlinearIdentification

julia> function bench(i)
           u = sin.((1:80) .* (0.13 + 0.002i))
           v = u[1:end-2]
           y = [0.; 0.; (1 + 0.02sin(i)) .* v .+ 0.3 .* v.^2]
           Experiment(y,u,0.1;id=i,yunits="V")
       end;

julia> dev = bench.(1:6); cal = bench.(7:25); fresh = bench(26);

julia> models = (affine=NARX([constant(),U(1)]), curved=NARX([constant(),U(1),U(1)^2]));

julia> opts = (;horizon=2,preprocess=:standardize,margin=0.001);

julia> b = calibrate_runs(models,dev,cal;level=9//10,opts...);

julia> (b.selection.chosen, b.rank, length(b.scores))
(:curved, 18, 19)

julia> point = run_interval(b,fresh;origin=12);

julia> (point.target,point.status,only(point.lower) <= only(point.upper))
(14, :ok, true)

julia> report = assess_run(b,fresh);

julia> phases = cadence_report(b.selection.model,fresh;stride=2);

julia> (report.failed, [p.n for p in phases])
(false, [78, 39, 39])

julia> check = assess_direct(models,[dev;fresh];holdout=26,opts...);

julia> equation(check.comparison.model) == equation(b.selection.model)
true

julia> only(check.scores).rmse ≈ first(phases).rmse
true
```

### Lags at a longer horizon

Evidence: **numerically verified**. The relation is derived here, and the example runs without noise.

Lags count back from the origin here, as in every [direct equation](direct.md), and the
printed equation counts them from the target. The delay of two samples at `horizon=2` is
therefore `U(1)`. An equation found by `tune` counts one step ahead, so do not pass its lags on
unchanged. A delay of `d` samples becomes `U(d-h+1)` at horizon `h`, if `d` is at least `h`.
**With past outputs in the equation that is not enough.** From `y[k] = a*y[k-1] + b*u[k-d]` follows

`y[k] = a^h*y[k-h] + b*(u[k-d] + a*u[k-d-1] + ... + a^(h-1)*u[k-d-h+1])`,

so use every lag from `U(d-h+1)` to `U(d)`, and all past outputs from `Y(1)` to the last one. With several
input lags, `d` in the first is the shortest delay and in the second the longest. Repeat a square or
another function of the input at each of these lags too. With a product such as `Y(1)*U(3)` no short
list is complete, so compare a few. Noise in the sensor needs more lags than this list, because the
forecast then has to average the readings, so compare longer lists too. Here the delay is 3 and the horizon 3.
The half-widths belong to the lag of `tune`, the shifted lag alone, and all three lags:

```jldoctest
julia> using NonlinearIdentification

julia> function rig(i)
           u = [sin(0.13k + i) + cos(0.41k*i) for k in 1:120]
           y = zeros(120)
           for k in 4:120
               y[k] = 0.85y[k-1] + 0.15u[k-3]
           end
           Experiment(y, u, 0.1; id=i)
       end;

julia> width(terms...) = only(calibrate_runs((; m=NARX([terms...])), rig.(1:6), rig.(7:25);
                                             level=9//10, horizon=3).widths);

julia> round.((width(Y(1),U(3)), width(Y(1),U(1)), width(Y(1),U(1),U(2),U(3))); digits=3)
(0.432, 0.344, 0.0)
```

A band from the wrong lags is still valid, but too wide, and nothing warns. If `d` is below `h`,
start with `U(1)`. Part of the input after the origin is then unknown, and no lag replaces it.

### Read the band and its report

Evidence: **implemented**. Tests cover the rank and unit checks.

[Whole-run calibration](@ref calibrate_runs) fits on development units
only. A single missed target makes `report.covered` false. The pooled
row from [the cadence report](@ref cadence_report) precedes a row for
each origin offset, `mod(origin - 1, stride)`. The tables of a
[physical study](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/docs/physical_study.md)
count offsets as `origin % horizon` instead. Keep all offsets. Inspect both RMSE and the 99th
percentile absolute error against the baseline. Each phase reuses the
same underlying trajectory.

A pooled row can hide a bad offset. In this example the command of a cart
changes every fourth sample, and the model forecasts the position four samples
ahead. Each entry is the RMSE followed by the 99th percentile of the absolute
error, both in millimeters.

| Origin offset | Forecasts | Model | Last value | Constant velocity |
|---|---:|---:|---:|---:|
| all | 595 | 0.545 / 1.724 | 3.430 / 8.128 | 1.999 / 5.473 |
| 0 | 148 | 0.271 / 0.611 | 3.363 / 8.010 | 1.606 / 3.578 |
| 1 | 149 | 0.339 / 0.759 | 3.438 / 8.176 | 2.780 / 5.937 |
| 2 | 149 | 0.339 / 0.709 | 3.485 / 8.091 | 1.944 / 4.215 |
| 3 | 149 | 0.939 / 2.105 | 3.431 / 8.007 | 1.375 / 2.970 |

At offset 3 a new command follows right after the origin. The model does not
know it, and its error is almost three times that of the other offsets. These
are synthetic numbers from one test record. `examples/offset_table.jl`
regenerates them, and `examples/verify_offset_table.py` computes the same table
with NumPy alone.

Pass the output delay again when scoring. For example,
`cadence_report(model, fresh; output_age=2)` uses `y[o-2]` at origin
`o`. For `baseline=:velocity` it projects the last delivered increment
forward by `horizon + 2` steps. Compare on the common target window
shown by `first_target` and `last_target`. With an output ramp of one
unit per tick, a one-step hold misses by three units at this delay.
The immediate hold misses by only one and uses information unavailable
in service. The delay is a property of the deployment. Record it with
the report and check the input delivery clock separately.

For point estimates alone, [grouped assessment](@ref assess_direct)
can do the selection and refit in one call. The last two assertions above
reuse the frozen recipe to verify the point scores. Match preprocessing,
group labels and all other selection options explicitly. Never include the
calibration records in the refit. If several runs share a bench, keep
them together in development folds and the outer holdout. For calibration
with this API use one prespecified run per independent unit.

### Two visits on one new unit

Evidence: **implemented**. The package checks labels and visit counts. It cannot check that rigs are exchangeable.

When two acquisitions share a rig, decide in advance whether a miss
on **either** visit counts as a miss for the rig. The following synthetic
example holds out whole rigs during model selection. Each of the next
19 rigs contributes one maximum over both visits and every target.
Rig 26 stays outside fitting and calibration.

```jldoctest
julia> using NonlinearIdentification

julia> function visit(i,j)
           u = sin.((1:80) .* (0.13 + 0.002j))
           x = u[1:end-2]
           y = [0.; 0.; (1 + 0.02sin(i)) .* x .+ 0.3 .* x.^2]
           Experiment(y,u,0.1;id=string(i,"-",j),yunits="V")
       end;

julia> records = [visit(i,j) for i in 1:26 for j in 1:2];

julia> models = (affine=NARX([constant(),U(1)]), curved=NARX([constant(),U(1),U(1)^2]));

julia> b = calibrate_runs(models,records[1:12],records[13:50];horizon=2,
           training_units=repeat(1:6;inner=2),calibration_units=repeat(7:25;inner=2),
           visits=2,level=9//10,preprocess=:standardize);

julia> assessment = assess_unit(b,records[51:52];unit=26);

julia> (b.rank,length(b.scores),length(assessment.scores),assessment.failed)
(18, 19, 2, false)

julia> run_interval(b,records[51];unit=26,origin=12).target
14
```

[Unit assessment](@ref assess_unit) checks the visit count and disjoint
labels. The caller must establish that the calibration and new rigs are
exchangeable under the same acquisition protocol. Label checks cannot
establish physical independence. A failed visit scores infinity for its
rig. If the required rank is infinite, report the withheld band alongside
the hit count. Coverage among issued bands alone has no nominal guarantee.

Include signal precision in the acquisition protocol. For example, a
Float32 equation with coefficient one on `U(1)^2` predicts 16,785,408
from a Float32 input of 4097 and 16,785,409 from the same input widened
to Float64. That difference can move a target outside a narrow band.
Freeze the conversion policy across visits, calibration and deployment.
If it changes, recheck exchangeability before using the old rank.

## Can an entire new run stay inside a prediction band?

Evidence: **synthetic evidence**. Nominal coverage was checked in simulations. For measured cells see [below](grouped.md#How-a-band-did-on-battery-cells).

The experimental [run-level example](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/examples/run_bands.jl)
addresses that separate question. Use one complete acquisition per
independent unit with the same duration, operating protocol and sampling
rate. Cut longer runs to the first `n` samples with `Experiment(d, 1:n)`. The band then holds for the first `n` samples of a new run.
A run that lost a reading there cannot supply them. Leave it out if the loss has nothing to do with how the run went.
A piece after the gap is a later part of its run. If runs change with time, for example while they warm up, a band
that was calibrated on such pieces can miss the first samples of a new run far too often. It holds only for new runs that are cut by the same rule.
`calibrate_runs` and the functions that use the band warn if the starts differ. For a table with several runs that needs the column of the runs in `split_gaps`.
They cannot see rows that you removed before. If the first readings of a run are missing, leave their rows in the table, as `NaN` or `missing`.
Never take two pieces of one run as two units, since they are not independent of each other. Reserve calibration runs and a final assessment run before any
fitting. From the repository root, try the example with synthetic data.

```julia
using NonlinearIdentification, Random
include("examples/run_bands.jl")
rng = MersenneTwister(100)
runs = [RunBands.unit(rng,i) for i in 1:48]
specs = (linear=NARX([constant(),U(1)]), full=NARX([constant(),U(1),U(1)^2]))
b = RunBands.calibrate(specs,runs[1:8],runs[9:47];horizon=2,level=9//10,
                       preprocess=:standardize,margin=0.01)
point = RunBands.interval(b,runs[48];origin=12)
result = RunBands.assess(b,runs[48])
```

Only the first eight runs are used for model selection and fitting. Each
of the next 39 contributes one score, the largest absolute forecast error
across all eligible targets and outputs after division by prespecified
positive channel scales. Set `scales` in physical units when comparing
different quantities. A failed run contributes infinity. With G calibration
runs, the cutoff is the order statistic at rank `ceil((G+1)*level)`.
Here it is the 36th smallest of 39. The code refuses a nonfinite band,
including when the rank exceeds G. Inspect `b.scores` and `b.widths`.
The latter are half-widths in physical units. A failed forecast counts as
a miss on the new run.

The rank argument requires the calibration runs and a fresh run to be
exchangeable given training. It allows arbitrary dependence **within**
one run. Coverage is marginal over calibration and the new experiment,
simultaneous across the rolling targets of that run. It is not conditional
on its observed history. Each origin uses newly measured history, so this
is a different question from an open-loop trajectory issued at time zero.
Do not refit after calibration, tune against the bands, split a single
trace into fictitious independent units or assume coverage under operating
shifts. Distinct IDs alone cannot enforce those conditions.

The example below adds pointwise comparisons to the whole-run procedure.
Evidence for nominal coverage here comes from simulations.
For background see [Diquigiovanni, Fontana and Vantini](https://doi.org/10.1016/j.jmva.2021.104879).

### How a band did on battery cells

Evidence: **independent experimental validation**. 194 battery cells, planned and locked beforehand. It says nothing about other devices.

A 90 % band for the voltage 10 s ahead was calibrated on 79 cells of two laboratories. On 140 new
cells of the same laboratories it covered 114 (95 % interval 74.0 to 87.5 %), too few to show 80 %. In one of the two it covered only 45 of 63 (58.7 to 82.1 %), fewer than
a sound band covers if its cells are like the calibration cells. This was looked at afterwards. In a third laboratory
it covered 1 of 54 cells at the same temperature and none at two others. So a band can fail in a place that the calibration did not use, and even in one that it did. We did not
test whether calibration cells from the third laboratory would have been enough. On average over cells and offsets the error of the equation there was still
smaller than that of the last voltage. Against a fixed resistance the gain at 45 °C was small and reversed at half of the offsets. The [study](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/main/experiments/cells) has all numbers.

### Compare a whole run with one target at a time

Evidence: **synthetic evidence**. 4,096 simulated panels with saturated feedback.

Pass `pointwise=true` to `RunBands.calibrate` above to compute a second
set of widths without repeating model selection. At each target index
take the same order statistic across independent runs, maximizing over
outputs within that target. The first entry in `b.point_radii` corresponds
to target `b.selection.model.warmup + b.selection.horizon`. These are
normalized radii. `RunBands.interval` returns the additional bounds
`point_lower` and `point_upper` in physical units. A failed path scores
infinity at every target under this conservative convention.

Inspect `result.point_hits` and `result.simultaneous_hits` from
`RunBands.assess` to distinguish the fraction of measured points covered
from the event that **all** targets are covered. In a separate synthetic
replication with saturated feedback, the pointwise method covered 90.01%
of matched targets but only 346 of 4,096 complete runs. Calibrating the
maximum covered 3,686 complete runs, with wider intervals. Dependence
within a run prevents extrapolating one probability from the other.

Reproduce from the repository root with a fresh output file and NumPy.

```sh
julia --project=. examples/feedback_bands.jl decisions.txt
python -B examples/verify_feedback_bands.py decisions.txt
python -B examples/verify_feedback_bands.py --replicate
```

The first two commands compare the decisions in 512 fixed panels. The
last generates a separate 4,096-panel replication. With a larger feedback gain than in the calibration, the bands for
complete runs covered 4,051 of 4,096 instead of 3,686, and the pointwise ones 160,288 of 184,320 targets instead of 165,899. One
example does not tell in which direction another change of the controller would move them.
The QR comparison uses a frozen transform learned in a first pass over
training runs. It gives no timing guarantee for adaptive operation.

### When one physical unit supplies several acquisitions

Evidence: **synthetic evidence**. Simulated panels with 19 calibration units and four acquisitions per unit.

Decide whether the prediction must cover one run or the entire planned
set of runs on a new unit. For the latter, keep each unit together
through model selection, calibration and assessment. The experimental
helper accepts a vector of pairs such as `"motor-A" => [a1,a2,a3,a4]`,
where each entry on the right is a separate `Experiment` with its own
acquisition ID.

```julia
using NonlinearIdentification
include("examples/unit_bands.jl")
# training, calibration and test_unit are drawn from disjoint physical units.
# At 90% use at least nine calibration units.
candidates = (linear=NARX([constant(),Y(1),U(1)]),)
band = UnitBands.calibrate(candidates,training,calibration;
                           horizon=2,preprocess=:standardize)
result = UnitBands.assess(band,test_unit)
bounds = UnitBands.interval(band,test_unit;acquisition=1,origin=3)
```

Validation leaves out a whole training unit per fold. One calibration
column in `band.run_scores` holds the run maxima for one unit. The largest
entry in each column contributes one score to the rank calculation.
A failure in any member makes the unit score infinite. The helper requires
the same number and length of runs in every calibration and assessment
unit. The study protocol, including operating conditions, must also
match. Distinct identifiers alone cannot guarantee exchangeability.

For a **single** new acquisition, an alternative is to preselect one
comparable run per calibration unit and use the single-run procedure.
Selecting the easiest run after seeing errors would invalidate it.
For four planned acquisitions, pooling 76 run maxima from 19 units
covered all four in 72.14% of synthetic replication panels. Ranking 19
unit maxima covered 89.50%. `examples/repeated_acquisitions.jl`
runs the fixed simulation.

### When a scheduled acquisition is missing

Evidence: **implemented**. Tests cover the roster rules. The 85.11% is an exact calculation for one constructed loss pattern.

Before collecting calibration data, assign a unique ID to each unit
and visit and fix the number of samples in a complete run. Preserve
this roster even if an entire unit disappears. The example below
schedules two visits per unit and uses the same candidates and training
format as above. Supply only observed visits, under their original units.

```julia
roster = ["unit-$i" => ["$i-A","$i-B"] for i in 1:29]
out = UnitBands.calibrate_planned(candidates,training,roster,observed;
                                  samples=48,horizon=2,preprocess=:standardize)
if out.issued
    result = UnitBands.assess(out.band,test_unit)
else
    @show out.reason
end
```

Inspect `out.visits` in roster order. An absent visit has status
`:missing` and score `missing`. An observed forecast failure has status
`:failed` and score `Inf`. Either makes its unit's upper score infinite,
once per unit. `out.calibration_ids` and `out.scores` retain the planned
units. The original rank controls issuance. At 90%, two infinite scores
among 19 units force abstention. With 29 units, rank 27 remains finite if
the other 27 scores and resulting widths are finite. A short observed
record is rejected. Resolve partial acquisitions according to a rule
fixed before scoring. The roster cannot detect units excluded before entry.

**Report abstention separately from errors.** Under exchangeability of
the latent complete outcomes, padding bounds the marginal probability
of issuing a band and missing its target. The probability of covering
the target *given that a band was issued* can be lower than nominal.
In an exact example with 29 units, hiding the largest 10% of the score
distribution reduced conditional coverage to 85.11%. See
`examples/verify_planned_bands.py`. The assessment target remains a
complete new unit. No missing test outcomes are counted as successes.

### Plan calibration from a separate pilot

Evidence: **numerically verified**. The limit, size and rank match a separate Python calculation. The outage model is an assumption.

Fix the pilot duration before observing any failures. Count independent
batches, including lost ones. For instance, if all five units in a batch
share one outage, a pilot of 200 batches provides 200 outage observations.
Do not recycle their measurements as training, calibration or test data.

```julia
pilot = UnitBands.plan_roster(5,200;batch=5)
if pilot.feasible
    # Prepare the full roster before collecting calibration measurements.
    @show pilot.upper pilot.units pilot.rank pilot.allowed pilot.issuance
end
```

Here the one-sided 99% binomial upper limit rounds up to 6.5%. The first
qualifying size on the grid 10,15,…,2000 is 1,065 units (213 batches).
Rank 965 tolerates 20 lost batches. Pass `pilot=pilot` to
`UnitBands.calibrate_planned` with that fixed roster. It checks size and
level. The caller must enforce disjoint units and the batch structure.
A plan can still end in abstention, for example after a forecast failure.

The example targets at least 96% modeled issuance at the upper limit
and uses level `181//200`. It assumes independent all-or-none outages
at a stable rate with one or five units per batch and otherwise finite
scores and widths. The upper limit can fail on up to 1% of independent
pilots. For a valid limit, the miss probability conditional on issuance
is at most 0.095/0.96 under the complete-score exchangeability assumption.
The pilot confidence statement applies before screening on feasibility.
A feasible pilot does not by itself establish the rate in deployment.

If `pilot.feasible` is false, no tested size qualified. Record this
separately from a failed calibration. Repeating the pilot until it passes
invalidates the fixed-pilot argument. The pilot also assumes that the outage rate stays the same. In an exact
calculation with 1,000 pilot batches of single units a band was issued in 95.9 % of the cases at a stable rate of 5 %, and in 32.5 %
if the rate later doubled. `examples/verify_pilot.py` checks the planner.
