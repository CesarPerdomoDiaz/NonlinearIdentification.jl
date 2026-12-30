# Forecast pressure and flow from a pump log

A pump controller needs pressure and flow **0.5 seconds ahead**. The drive
voltage is known now. The inlet pressure sensor sends readings late, sometimes
out of order. Can a model fitted on rigs A and B beat holding the latest
output steady on rig C?

Evidence: **synthetic evidence**. Six simulated runs, scored on one held-out simulated rig.

Run this from the package root with a new directory name. The example uses
only the package and Julia's standard libraries.

```sh
julia --startup-file=no --project=. examples/field_workflow.jl pump-demo
```

Open `pump-demo/pump.tsv` beside the printed results. The script generates
six synthetic runs, fits the model, saves `pump-demo/direct.toml`, reloads
it and checks every assessment score. Omit the directory argument for a
temporary run. Row numbers below count data rows, starting after the header.

Use the [diagnostic plot](field_diagnostics.md) to follow a forecast
from the origin to its target. The [audit bundle](field_audit.md) saves
the model, data, choices and scores for independent replay.

## Trace one forecast back to the logger

Evidence: **implemented**. The example below replays these rows of the simulated log.

`read_log` checks the seven-column header and converts milliseconds to seconds,
Pa to kPa and mL/s to L/min. The tab-separated reader is specific to this
fixture. For a general file use a reader appropriate to its format and keep
both acquisition and delivery times. The drive and both outputs are available
immediately. The inlet measurement acquired at `t_ms` becomes usable at
`ready_ms`.

`prepare` calls [`align_input`](@ref) separately for each run. Each clock
starts again at zero. At decision row 20 the latest available inlet reading
comes from row 19. The one taken at row 20 arrives 75 ms later. The forecast
uses the current drive, the previous drive and that delivered reading to
predict row 22. No future drive plan is available.

```jldoctest
julia> using NonlinearIdentification

julia> Base.include(@__MODULE__, pkgdir(NonlinearIdentification,"examples","field_workflow.jl"));

julia> demo = mktempdir() do dir
           redirect_stdout(() -> FieldWorkflow.study(dir),devnull)
       end;

julia> a = demo.data.audit;

julia> (length(a.records), length(a.dropped), a.ranges[2])
(16, 16, 14:33)

julia> i = 2; o = 20 - first(a.ranges[i]) + 1;

julia> point = forecast(demo.model,a.records[i]; origin=o);

julia> (demo.data.source[20], a.ranges[i][point.target], point.status)
(19, 22, :ok)

julia> (demo.result.comparison.chosen, count(p -> p.held_out,demo.result.partition))
(:dynamic, 6)

julia> r = first(demo.rows);

julia> (r.targets, round(r.row.rmse; digits=4), round(r.baseline; digits=4), r.row.unit)
(5:12, 0.0597, 8.3335, "kPa")
```

A missing reading breaks the history. In every run packet 12 arrives after
packet 13. At decision 13 the previous received value is 0.5 s old, beyond
the declared 0.375 s age limit. At decision 14 packet 13 is usable. Inspect
`demo.data.status` for these decisions and `a.dropped` for the excluded rows.
Row 35 is valid but lies between two missing pressure readings. It cannot
support the two-sample history plus two-step lead. The time jumps at rows
331 and 403 start new histories even though both endpoints are valid.

## Reserve the equipment before comparing models

Evidence: **implemented**. The script applies this split to simulated rigs. The scales and margin are example settings.

The two C runs occur in different parts of the file. The script checks
that each planned run has a surviving fragment. It maps each fragment's
run ID to a rig and passes the **whole** [`split_gaps`](@ref) result to
[`assess_direct`](@ref). All six C fragments stay together. Treating
fragments as separate experiments would expose the same rig to both fitting
and assessment. When calling [`compare_direct`](@ref) or [`tune`](@ref)
directly, restrict both the records and the rig labels to development
using the same indices. The record IDs alone identify fragments.

The development design has numerical rank five on 249 targets.
The linear candidate uses an intercept, current drive and delivered inlet.
The dynamic candidate adds previous drive and squared current drive.
A full-rank design lets the fit separate these columns on this fixture.
It cannot establish that the coefficients describe a physical mechanism.

For each candidate the script trains on B and checks A, then reverses the
roles. Each fit estimates channel means and scales from its training samples.
The fixed comparison scales `[1.0, 0.2]` give 1 kPa the same weight as
0.2 L/min. For each fragment the loss is the mean of the two RMSEs divided
by their respective scales. It averages fragments equally within a fold and
then averages the two folds. The linear candidate comes first and wins if
its loss is within 0.02 of the minimum. Choose those numbers from the
application before assessing a real rig. Inspect `demo.result.comparison.summary`
for both losses and `demo.result.comparison.history.dynamic.folds` for the
training IDs, transforms and errors behind each fold.

## Read the score in physical units

Evidence: **synthetic evidence**. One held-out simulated rig, two runs, 119 targets per output.

The dynamic model wins here and is refitted on A and B. Each output has
119 targets across the two C runs. For example, the first fragment contains
rows 2–12. The first target is row 5. On rows 5–12 the pressure RMSE is
0.0597 kPa versus 8.3335 kPa for persistence. The flow RMSE is 0.0065 L/min
versus 1.4326 L/min. Persistence uses the measured output two samples before
each target. The remaining fragments print separately.

Keep the log, rig assignment, packet audit, settings and fold results with
the [saved model](persistence.md). The model stores its training transform
and horizon. It expects physical inputs in the original order, with inlet
delivery already replayed. A failed fold or forecast needs investigation
before reporting an error. Dropped samples and warm-up periods have no
score. This is a synthetic rolling forecast on one held-out rig. It gives
no evidence of physical transfer, free-run stability or performance during
outages. To plan the additional independent acquisitions needed for a
band across leads and outputs, see [One forecast band for a whole rig](joint_visit_bands.md).
