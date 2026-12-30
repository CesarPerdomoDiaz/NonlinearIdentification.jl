# One forecast band for a whole rig

**What would a hit mean?** On one new rig, every scheduled forecast in
both visits was delivered and both measured channels fell inside their
displayed intervals at every requested lead. A missed flow value at one
lead on the last tick is enough to miss the whole rig. A missing log
can leave that question unanswered.

Evidence: **implemented**. The records are fabricated to test the rules. They do not estimate coverage on real rigs.

These are **rolling forecasts**. Each uses inputs delivered by its own
origin. The example never forecasts the entire trajectory at visit start.
The rank calculation concerns a new rig together with the calibration
rigs. It gives no nominal guarantee conditional on issuing a band,
observing every outcome or selecting a particular operating regime.

## Try it

Run `julia --project=. examples/joint_visit_bands.jl` from the package
root, or inspect a single forecast and a full replay.

```julia
include("examples/joint_visit_bands.jl")
J = JointVisitBands
x = J.fixture()                               # fabricated arithmetic only
dev = J.develop(x.plan, x.development)        # no calibration or future records
bands = J.calibrate(dev, x.calibration)
bands.issued || error("Withheld because of $(bands.reason)")
now = J.live(bands, J.delivered(first(x.held), 4))
report = J.assess(bands, x.held)
report.summary
report.results[1].audit.rows                  # one row per planned output
```

A development fit requires complete records. The plan in
`examples/visit_roster.jl` fixes disjoint roles, two visits per rig,
acquisition IDs and start times. `compare_direct` selects once per lead
by holding out complete development rigs. It estimates channel scaling
inside each training fold and refits on development alone. Keep the two
selections and the band read-only. Distinct IDs cannot establish
independence.

## What is scheduled?

The example uses a ten-tick grid at 0.25 seconds. Each origin requires
the previous and current input samples. For lead `h`, use every origin
from 2 through `10-h`, including the extra short-lead origins near the end.
The target is tick `origin+h`. There are 14 calls per visit, 28 per rig
and 56 output checks per rig.

| Lead | Origins | Pressure scale | Flow scale |
|---|---|---|---|
| 1 tick | 2–9 | 1 kPa | 0.2 L/min |
| 3 ticks | 2–7 | 2 kPa | 0.4 L/min |

These are fixed example scales for comparing errors. A common radius
`r` multiplies each scale to give its physical half-width. Forecasts
already return physical units after training-time standardization.
There is no clipping of negative lower limits. The example's single
absolute numerical forecast limit of 150 applies in each original
channel. It illustrates a failure rule and carries no physical rating.

## Use only information available at the origin

The live method also accepts a prefix built without an outcome log.
With the `bands` above, this is a complete call for the first four ticks.

```julia
grid = [0.,0.25,0.5,0.75]
packets = (id="A1-1", tick=[1,2,3,4], ready=grid, value=fill(94.,4))
packet = (; id="A1-1", role=:assessment, unit="A1", visit=1, period=0.25,
            layout=J.LAYOUT, time=grid, drive=[4.,2.,4.,2.], packets,
            dispatch=trues(2,4))
J.live(bands, packet)
```

* Record the drive in V and the inlet in kPa. Ticks are local to the
  planned acquisition. Give inlet packets in increasing measurement
  order, with actual receipt times in rebased seconds. `align_input`
  uses only delivered readings, with maximum age 0.375 s. Late older
  packets cannot displace newer ones. Never carry a packet across visits.
* Require both input rows in the two-tick history, even if a selected
  equation could use fewer. `forecast` receives this window and an empty
  output history with `output_age=2`. These candidates contain no output
  lags. A future measurement, even when missing, cannot affect dispatch.
* `dispatch[k,o]` records the service gate at origin `o` for row `k` of
  the lead table. True permits a call, false means known suppression and
  `missing` means an unknown decision. Log that decision as it happens.
  Replay assumes a successful permitted call reaches the user. If actual
  delivery also needs confirmation, record that separately before counting
  verified hits.
* Use dense Float64 grids. Preserve missing drive or output entries at
  the intended ticks. Keep the two outputs in channel-by-time order.
  A retrospective record adds `y` and a Boolean `partial` flag. The flag
  warns that the log may be incomplete while individual retained entries
  are trustworthy. Omit an entirely absent visit from the batch and leave
  its acquisition ID on the plan. A short log must be a true prefix.
  Wrong roles, IDs, units, grids and duplicate deliveries stop the audit.

On a partial log, a missing inlet packet could have reached the live
forecaster. If it could supersede the retained input while still fresh,
the affected calls are unresolved. The same applies to a missing drive
or a missing value on the selected packet. Keep the original timestamps
and dispatch flags. A logged suppression still proves a service failure.
An unflagged input log must faithfully describe what the service received.

## Moving from the pump walkthrough

`examples/field_workflow.jl` converts inlet and pressure from Pa to kPa
and flow from mL/s to L/min. Use those converted units once. Preserve
the original acquisition IDs, planned ticks and packet receipt times.
Its gap-split fragments are useful for fitting on intact segments.
A fragment no longer records every opportunity originally promised in a
visit. For example, a missing flow reading can remove a usable pressure
target at the same tick.

The pump walkthrough also starts most visits before the first delayed
inlet packet arrives. This example requires its first input window to be
available, and uses three development rigs plus seven calibration rigs.
The walkthrough alone cannot supply that protocol. Arrange initialization
and the scoring start before collecting data. Do not shift the origin
after a fault or treat fragments as new rigs.

## Rank once per rig

Evidence: **numerically verified**. Tests compare the scores and the radius with separately coded equations, on fabricated logs.

For a forecast `x` and physical scale `s`, the interval is
`[x-r*s, x+r*s]`. The example finds the smallest nonnegative Float64
`r` whose displayed inclusive endpoints contain that measurement. It
uses a binary search over ordered nonnegative floating-point values.
This makes the reported interval and the hit test agree at rounding
boundaries. Computing `abs(x-y)/s` first, as in the single-horizon score,
can give a different rounded radius. Keep this example's score and
interval convention together.

Take the maximum across the entire rig **before** ranking. In the
fixture the separate lead scores have their largest errors on C6 and
C7 respectively. Two calls to `calibrate_runs` at rank 6 of 7 give
radii 3.125 and 1.5625. Using either the two radii or their larger value
accepts only five of the seven calibration rigs jointly. The within-rig
maxima are approximately `[0.5, 1, 1.5, 2, 3.125, 6, 8]`. Their sixth
smallest value is about 6. This is a calculation check.

| Log evidence | Treatment on the original roster |
|---|---|
| Suppression, confirmed unusable inputs or a failed model call | Known deployment failure. Both score bounds are infinite. |
| Unresolved inputs, missing dispatch log, missing truth, truncation, absent visit or terminal partial flag | Retain witnessed errors. Use an infinite upper score. |
| All calls successful and all outcomes observed | The maximum is known. Both score bounds agree. |
| Insufficient finite upper scores or a width overflow | Withhold the entire package. Record every planned future rig as withheld. |

The radius uses the sixth smallest **upper** score. `lower_rank` is a
diagnostic only. Do not remove unobserved rigs or rank only delivered
calls. An unresolved row cannot erase a known miss elsewhere. A known
failure takes priority over a miss in the one-status summary. Check
`audit.failed`, `audit.missed` and `audit.censored` for overlap.
`audit.service` counts calls once regardless of output count.

For the fabricated logs, A2 misses flow at tick ten. A3 suppresses that
short-lead call, leaving every observed interval successful. A4 lacks the
last flow measurement. A5 lacks it too, yet pressure proves a miss at
the same tick. Dropping that whole tick with a complete-case cleaner
would hide the miss. A6 exceeds the numerical limit, A7 is absent and
A8 has a stale inlet. Only A1 is verified. The possible count is one to
three of eight planned rigs. These are accounting bounds for the example.
They are neither a confidence interval nor an estimate of field coverage.

## What does the rank imply?

Evidence: **implemented**. The 1/4 bound is a mathematical argument that assumes exchangeable rigs. One small case is counted exactly.

The construction applies the [split-conformal rank argument of Lei
et al.](https://arxiv.org/abs/1604.04173) to a **single score per rig**.
For the role of a maximum in simultaneous multivariate bands see
[Diquigiovanni, Fontana and Vantini](https://arxiv.org/abs/2106.01792).
The visit schedule, deployment failures and conservative treatment of
unobserved scores below are specific to this example.

Freeze training and the complete deployment rule first. Suppose each rig
has well-defined outcomes at the planned targets and a full score that
includes infinity for any deployment failure. Assume the calibration
rigs and one new rig have exchangeable full scores given development.
Dependence within a rig is allowed. Dispatch must follow the same fixed
rule throughout, independent of the chosen calibration radius. Recording
loss may hide evidence but each recorded upper score must still bound
the corresponding full score.

For `n` calibration rigs choose `k = ceil((n+1)*level)`. A new full score
strictly above the kth smallest calibration score must occupy one of the
last `n+1-k` positions among the pooled scores, breaking ties independently.
By exchangeability its probability is at most `(n+1-k)/(n+1)`. Replacing
calibration scores by upper bounds can only increase the threshold.
In the only test on measured units, battery cells, a band of the simpler kind [failed](grouped.md#How-a-band-did-on-battery-cells),
clearly in a new laboratory, and in the known ones it covered too few cells to show what was asked (independent experimental validation).
Here the resulting bound is **1/4 on the probability of issuing a package
and missing the new rig**, including a failed deployment. This does not
give a 3/4 probability of issuing and verifying a successful package.

For example, consider the eight fixed scores 0 through 7 with the two
largest calibration scores censored whenever present. Exactly two choices
of the future rig allow finite issuance. Both miss. The test enumerates
these possibilities without sampling. When an outage ends the process
so that a target does not exist, or conditions shift between rigs, use
the operational counts alone. This argument also gives no simultaneous
promise for a fleet of future rigs.

### Can I switch to a narrower band?

Evidence: **numerically verified**. An exact count of all 625 assignments, repeated in `test/joint_visit_bands.jl`.

Choose the forecast rule, scales, leads and any fallback before final
calibration. If you compare widths or retry models until one issues on
the calibration rigs, those rigs have become tuning data. Freeze the
choice and rank again on fresh independent rigs.

For example, use exact arithmetic with one uncertain pressure reading
at tick three, seen only at lead one, and exact forecasts elsewhere.
Each of three calibration rigs and one future rig independently
has a reading uniform on 1 through 5. Two fixed rules predict 0 and 6.
At level 3/4 the radius is the largest of the three errors. Either fixed
rule covers 525 of 625 equally likely assignments. Selecting the smaller
radius on those same three rigs covers only 453 of 625. A tie can go to
either rule. The joint maximum protects the scheduled targets of the
frozen rule. It does not account for searching across rules.
