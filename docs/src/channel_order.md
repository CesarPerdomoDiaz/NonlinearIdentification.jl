# Issued inputs, named channels and reproducible tuning

A release time, channel name or scaling constant can change the meaning
of a forecast. Check all three before handing an equation to a colleague.

Evidence: **implemented**. Tests cover the clock, name and scaling checks and the saved candidates described here.

## Keep the release clock separate from the sample index

Use one local clock for the measurements and the actual time a value became
available. Issue times must be exactly representable in Float64 seconds.
Exactly representable integers, Float32, BigFloat and rational values
are accepted. A lossy conversion raises `ArgumentError`. This
includes a large integer that would round a late time back to the origin
and a finite negative value that would become `-Inf`.

Subtract the same epoch in the original precision before converting times.
For a release exactly on the acquisition clock, `issued_at=d.timestamps[o]`
is appropriate. For an asynchronous release, keep the actual recorded
release time. If local seconds need quantization, document the clock
resolution and round releases toward the future. Verify the values before
building a homogeneous array. A rounded input already supplied as Float64
cannot be reconstructed. Use `-Inf` only for a genuinely prior schedule.
Integer origin 0 still denotes the sample before row 1. Boolean flags are
invalid origins.

A higher precision `clock_tolerance` is rounded down to Float64 so it cannot
widen the declared allowance. The stored bound must remain below half the
stored sample period. Retain the prediction's `clock_tolerance`, `lateness`
and `warnings`. Passing an unused plan supplies metadata even when no issue
is consumed.

## Check channel names before stripping keys

`InputPlan` accepts a scalar source, ordered sources or a named tuple in
exact input order. `fitted` accepts positional coefficient vectors or a
named tuple in exact output order. Swapped or unknown keys raise an
error. Dictionaries and sets have no guaranteed channel order.
`NARX` has no record when lag lists are declared, so extract them explicitly
for `ylags` and `ulags`. For example, with inputs voltage then flow and
outputs travel then speed, the following preserves the intended mapping
even if the producer enumerated keys in reverse.

```julia
using NonlinearIdentification

d = Experiment(zeros(2,4), ones(2,4), 0.25; id="rig",
               ynames=(:travel,:speed), unames=(:voltage,:flow),
               yunits=("mm","mm/s"), uunits=("V","L/min"))
lags = (flow=[1], voltage=[2])
gains = (speed=[1.,2.], travel=[3.,4.])
sources = (flow=:forecast, voltage=:scheduled)
in_order(by_name,names) = [by_name[Symbol(n)] for n in names]
spec = NARX(ylags=Int[], ulags=in_order(lags,d.unames),
            basis=PolynomialBasis(1;intercept=false))
m = fitted(spec,d,in_order(gains,d.ynames))
issue = (origin=2, issued_at=d.timestamps[2], values=reshape([1.,2.],2,1))
plan = InputPlan([issue],d.Ts; id=d.id,unames=d.unames,uunits=d.uunits,
                 source=in_order(sources,d.unames))
p = predict(m,d; horizon=2,plan)
@assert p.input_leads == [0,1] && p.values[:,4] == [11.,5.]
```

Order the numeric rows of each issue the same way. Names cannot detect
an incorrectly labeled numeric matrix. A zero lead means this channel
needs no future value. With all leads zero, predictions use the
precision of the model and observations alone. If a valid Float32 run
appeared to require an unused Float64 plan, explicitly fit or evaluate
with Float64 data and check for overflow. Positive leads retain promotion
by the plan's numeric type.

## Validate transforms and keep candidate state stable

Use `fit_scaling` on training records. Channel centers must be finite.
Scales must be finite and strictly positive, with one entry per channel.
Invalid supplied or subsequently corrupted statistics fail before
transform arithmetic. A valid transform that overflows on real data still
raises `EstimationError`. Treat fitted statistics and plan arrays as
read-only. A different but finite positive transform has no automatic
provenance check.

`tune` snapshots nested term arguments and built-in FROLS constraints,
including selectors inside ELS. Editing the input dictionary or the
returned winner does not change the saved fold candidate. Use `best`
to find the winning entry in `history`, because `chosen` is a copy of
that entry and not the same object. User-supplied callables retain
their identity. Keep captured state and external estimator objects fixed
for the full experiment, or create a fresh function and a new fit.
