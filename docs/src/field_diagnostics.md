# Read a forecast against the logger

Run the [synthetic pump workflow](field_workflow.md) and draw a static
report with one command from the package root. Choose a new filename.

```sh
julia --startup-file=no --project=. -O1 examples/field_diagnostics.jl pump.svg
```

Open `pump.svg` in a browser. The example uses Julia's standard libraries
and the package. It generates its own six runs in a temporary directory.
To verify a previously saved analysis, use the [audit reader](field_audit.md).

Evidence: **synthetic evidence**. One simulated held-out rig with two runs.

![Two synchronized pairs of pressure and flow traces. Shaded gaps and warm-up periods are excluded. A marked example connects the delivery window to one forecast.](assets/pump.svg)

## Start with the clock

C1 and C2 are the two runs of held-out rig C. Each clock starts at zero.
Time advances across the two missing C2 ticks at 10.50 and 10.75 s.
The runs share axis scales so that the same vertical distance has the
same meaning for each output. Hover over a dot to inspect its logger row.

| Mark | How to read it |
|---|---|
| Open dot | A finite sensor reading. A dot can appear on an excluded row. |
| Blue band | A fragment has begun but there is no eligible target yet. |
| Orange band | An excluded row, for example a stale inlet packet at row 13. |
| Grey band | No row arrived at that clock tick. |
| Solid teal line | Rolling forecast at its **target** time. |
| Dashed orange line | Persistence at the same target, using the output measured at the origin. |
| Lower strip | Measurement minus forecast in kPa or L/min, on its own scale. Positive bars mean underprediction. |
| Red cross or dash | A cross marks a failed forecast or metric. A dash marks a later target left unattempted in that fragment. |

A pressure dropout at C1 row 34 excludes that row from both equations.
The flow sensor still has a reading there. Row 35 is too short a fragment
to score. Lines restart only after enough new history has arrived.
Two samples of history and a two-step lead make the fourth sample of
each retained fragment the first target. Thus `model.warmup` is 2,
while `predict(model, trial).initialization` is 3.

## Check the purple marks

Evidence: **synthetic evidence**. One forecast on the simulated rig.

At row 20 the latest delivered inlet reading came from row 19. The
current and previous drives are known. Packet 20 arrives 75 ms after
the decision. The direct equation needs no future drive commands.
The ring at row 22 compares the forecast with the pressure measured
0.50 seconds later. Persistence holds the pressure from row 20.

```jldoctest
julia> using NonlinearIdentification

julia> Base.include(@__MODULE__,pkgdir(NonlinearIdentification,"examples","field_diagnostics.jl"));

julia> s = FieldDiagnostics.study();

julia> p = only(r for r in s.rows if r.row == 22 && r.output == "pressure");

julia> (p.packet, p.received, p.origin, s.raw.t[p.origin], p.row, p.time)
(19, 4.575, 20, 4.75, 22, 5.25)

julia> (round(p.measured,digits=4), round(p.forecast,digits=4), round(p.hold,digits=4), p.unit)
(71.9433, 71.9399, 69.1773, "kPa")
```

The vector `s.rows` contains one named tuple per planned target and
output. Keep `fragment` when drawing lines in another plotting tool.
Inspect `s.data.audit.dropped` and `s.data.audit.breaks` for exclusions
and discontinuities. The optional [single-trial plot](prediction.md)
is convenient for one uninterrupted record.

To repeat the fit with `compare_direct`, pass `preprocess=:standardize`
explicitly as the pump example does. The default for that call is
`:none`. Centering an input before squaring it introduces a linear
term and a constant when expanded in physical units. The pump dictionary
includes both. With a lone squared term, the two settings can select
different models.

## Compare errors without changing the task

Evidence: **synthetic evidence**. One simulated rig, with 58 targets in C1 and 61 in C2 per output.

Each output has 58 targets in C1 and 61 in C2. The table splits them
by drive voltage **at the origin**. The synthetic generator is centered
at 2.5 V. There are 49 targets at or below this value and 70 above it.
Pressure RMSE for persistence rises from 4.17 to 7.54 kPa across these
groups. The direct model's errors are 0.0546 and 0.0583 kPa.

These summaries pool squared errors over individual targets before
taking the square root. The development comparison gave equal weight
to fragments within each fold. A failed or unattempted target makes
the affected forecast RMSE infinite. Persistence keeps its original
target set. When no model was selected or refitted, the example stops
before drawing any forecast.

These are descriptive results from one synthetic rig. Use a
[direct forecast](direct.md) for a fixed lead when future commands
are unknown. To study a planned command sequence, check the
[input information](forecasting.md) and evaluate a dynamic model
with that plan. A rolling forecast cannot establish free-run stability.

## Keep forecasts issued before a gap

Evidence: **implemented**. A small constructed log with one late input. The errors follow from its design.

Fragment scores answer how well the model works inside uninterrupted
records. A gap in an input log can occur **after** a forecast has been
issued but **before** its target arrives. Restarting at that gap can
erase a real prediction error.

Run `julia --project=. examples/issued_forecasts.jl` for a single-output
example on a regular 250 ms clock. Each forecast looks two ticks ahead.
Input 7 arrives late, but the forecast issued at tick 5 for target 7
was already committed. Its error has magnitude 12. The missing input
blocks the decision at tick 7 for target 9.

| Evaluation | Planned | Scored | Unavailable | RMSE |
|---|---:|---:|---|---:|
| Inside the two complete fragments | 7 | 7 | None inside the windows | ≈ 0 |
| Fixed roster of decisions | 10 | 9 | Target 9 | 4 |

The second RMSE is conditional on issuance. Report its denominator and
the abstention together. The example verifies the ordered roster,
assigns infinite loss after a failed prediction and reports missing
RMSE when every issue is unavailable. A missing **target** needs a
separate predeclared rule. This example assumes every target arrives,
with no physical reset, no input backfill and a contiguous output prefix.
