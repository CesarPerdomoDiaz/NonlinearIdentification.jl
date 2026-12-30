# Audit scheduled visits before calibration

One rig contributes one independent unit in this example. Each rig has two
scheduled visits. Repeated samples, fragments and visits do not create extra
units. The guard checks the acquisition schedule against what arrived.
The study design must justify independence between rigs.

Evidence: **implemented**. The records are fabricated to test the bookkeeping.

Run the deterministic example from the package root.

```sh
julia --startup-file=no --project=. examples/visit_roster.jl
```

## Freeze a schedule before observing outcomes

The example module uses the public package API. Its deliberately narrow
protocol has two visits per unit, one response in V, one measured drive in
mA, a common sample count, exact rebased clocks and a two-sample forecast
horizon. Choose the independent unit and fix the complete schedule, roles,
candidate equations, scales, level, physical forecast limit and failure
policy before fitting. Keep the original acquisition log.

```julia
include("examples/visit_roster.jl")
const VR = VisitRoster
rows = VR.schedule()
plan = VR.Plan(rows; samples=8, period=0.25)
data = VR.fixture()
dev = VR.develop(plan, data.development)
fit = VR.calibrate(dev, data.calibration)
point = VR.live(fit, VR.first_samples(first(data.assessment), 3))
report = VR.assess(fit, data.assessment)
report.summary
```

For a real acquisition, replace the fixture and schedule with separate
inputs. A schedule row such as
`(role=:calibration, unit="C1", ids=("C1-first","C1-second"), starts=(0.,4.))`
declares both visits, in order, for one unit. Times are seconds on a common
clock within that unit. Starts must give nonoverlapping visits. The plan
copies the declarations into immutable slots. Use unique acquisition IDs
across the entire schedule. Unit and acquisition IDs are nonempty strings
compared after trimming outer whitespace. A unit belongs to exactly one
of `:development`, `:calibration` or `:assessment`. This example requires at
least two, three and one units in those respective roles.

Pass one named tuple per delivered acquisition. The following delivery
illustrates the input fields for the first visit of C1.

```julia
row = (role=:calibration, unit="C1", visit=1, id="C1-first",
       period=0.25, layout=VR.LAYOUT, partial=false,
       time=collect(0.:0.25:1.75), ticks=collect(1:8), runs=fill("C1-first",8),
       y=[0.,0.,-2.,2.,-2.,2.,-2.,2.], u=[-1.,1.,-1.,1.,-1.,1.,-1.,1.])
check = VR.audit(plan, :calibration, [row])
@assert !check.complete
@assert check.units[1].visits[2].issues == (:absent,)
```

Read the metadata and vectors from the acquisition system. Do not assign
the expected IDs, layout or timestamps to unverified data. `ticks` is the
original one-based sample counter for the visit. `runs` carries the original
acquisition ID at every sample. `partial` is an explicit device or import
warning, independent of how many rows arrived. A flagged full-length visit
is incomplete. The channel vectors use floating measurements and may contain
`missing` at a fault. This example expects exactly representable grid times.
Specify a separate clock policy before using jittered or asynchronous data.

## What the guard accepts

* Match on acquisition ID, then cross-check role, unit and visit. Input row
  order is irrelevant. Unknown, duplicated or reassigned acquisitions are
  identity errors. Stop and reconcile them against the log. Do not select
  one of two conflicting records based on its values.
* Check the planned start, period, grid, counter, channel layout, sample
  counts and source labels. [`split_gaps`](@ref) records the source positions
  of invalid signals, missing times, clock resets, irregular steps and
  acquisition changes. See each visit's `issues`, `dropped` and `breaks`.
  A wrong start can escape a relative clock check. A source change can
  escape a timestamp check. The guard checks both. It never stitches,
  interpolates, sorts or silently discards fragments.
* Iterate over planned slots, including absent visits and wholly absent units.
  A uniformly shortened batch still disagrees with the plan. `observed`
  counts raw timestamp entries. Only complete closed visits get usable
  records. A roster cannot detect falsified provenance or a gap removed
  before all counters, clocks and identifiers were regenerated.

## What can influence each decision

1. `develop` calls [`compare_direct`](@ref) with whole development units
   as groups. Training-only standardization is repeated inside the folds.
   The candidates are a constant and a constant plus the drive at the
   forecast origin. The forecast limit is 20 V and the score scale is 1 V.
2. `calibrate` calls [`calibrate_runs`](@ref) with the development and
   calibration unit labels and `visits=2`. The public function repeats
   selection using development data alone. The example checks the chosen
   equation, losses, scaling and coefficients against the frozen development
   result. Treat all returned objects as read-only.
3. `live` accepts an intact, unflagged prefix of a scheduled assessment
   visit. In live use, supply just the data and metadata available at that
   instant. [`run_interval`](@ref) uses origin 3 to issue a forecast for
   sample 5 in the example. A valid live prefix cannot certify a completed
   visit.
4. `assess` calls [`assess_unit`](@ref) once per complete assessment unit
   with a band. The worst eligible error across both visits determines the
   outcome. Later targets may change that outcome. They cannot change the
   preceding development choice or calibration radius.

## Count the entire schedule

Evidence: **implemented**. Arithmetic checks on fabricated records, not an estimate of coverage.

Any incomplete development or calibration unit withholds the band for
everyone. No complete-case reranking or replacement is permitted by this
example. Inspect `fit.status` and `fit.detail` for failed calibration.
A failed calibration forecast contributes infinity through the public
API. A nonfinite required width prevents issuance.

Here the two-sample response is twice the drive at the origin. Offsets on
the second calibration visits give unit scores 0.5, 1 and 1.5. At level
`3//4`, rank `ceil((3+1)*3/4) = 3` gives a radius of 1.5.

| Planned unit | Observation | Outcome |
|---|---|---|
| A1 | Largest error 1 V | Covered |
| A2 | Last target misses by exceeding the 1.5 V bound | Miss |
| A3 | Second visit stops after five samples | Incomplete |
| A4 | Neither visit arrives | Incomplete |
| A5 | A late forecast exceeds the 20 V limit | Failed |

`planned = covered + misses + failed + incomplete + withheld`.
Incomplete units have unknown coverage even when no band was issued.
`withheld` counts complete units without a band. A failed path is scored
as a failure with infinite score. `verified_fraction` counts confirmed
successes over **all** planned assessment units, here `1//5`.
`among_scored` uses covered, missed and failed units, here `1//3`, and is
`missing` when no unit is scored. The first fraction gives no credit for
unverified outcomes. The second explicitly conditions on being scored.

These are arithmetic checks on fabricated records. Neither fraction
estimates coverage in an adverse missingness regime or establishes
coverage conditional on successful issuance. The marginal interpretation
in [`calibrate_runs`](@ref) requires suitable exchangeability of complete
calibration and fresh units under the declared protocol.
