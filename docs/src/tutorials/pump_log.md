# A messy log

Real logs have holes. Sensors drop out, packets arrive late, the logger restarts, and the runs come from several machines.
This page goes from such a log to a tested forecast: the pressure behind a pump, half a second ahead, for a machine that the
fit has never seen.

The log is simulated, so that you can run the page as it is. Replace the first block by reading your own file.

## The log

```@example pump
using NonlinearIdentification, DataFrames, Random, Plots

function logged_run(run, rig, seed; n=240)
    rng = Xoshiro(seed)
    t = collect(0.25 .* (0:n-1))                                          # s
    drive = 2.5 .+ 1.4sin.((1 + 0.1seed) .* t) .+ 0.5cos.(3.7t .+ seed)   # V
    inlet = 95 .+ 4cos.(0.7t .- seed) .+ 2sin.(3t)                        # kPa
    pressure = fill(NaN, n)
    for k in 4:n
        pressure[k] = 10 + 1.2drive[k-2]^2 + 0.5drive[k-3] + 0.6inlet[k-3] + 0.1randn(rng)
    end
    arrived = t .+ 0.08                          # the inlet sensor reports by radio
    arrived[rand(rng, 1:n, 5)] .+= 0.6           # five packets come late
    pressure[rand(rng, 5:n, 3)] .= NaN           # three readings are lost
    DataFrame(; run, rig, t, drive, inlet, arrived, pressure)
end

names = ["A1", "A2", "B1", "B2", "C1", "C2"]     # three rigs with two runs each
logfile = reduce(vcat, logged_run(name, name[1:1], i) for (i, name) in enumerate(names))
deleteat!(logfile, 300:309)                      # the logger stopped for a moment
first(logfile, 3)
```

One row every 0.25 s. The forecast has to use what is known at the moment of the decision. The
drive voltage is known at once. The inlet pressure is known only when its packet has arrived.

## What was known, and when?

[`align_input`](@ref) goes through one run and returns, for every row, the newest reading that had arrived by then. A reading
older than 0.6 s is too old to use. Never do this across two runs, or the end of one would leak into the next.

```@example pump
known = [align_input(run.t, run.t, run.inlet; received_at=run.arrived, max_age=0.6)
         for run in groupby(logfile, :run)]
known[1]
```

```@example pump
logfile.inlet_known = reduce(vcat, [k.values for k in known])
nothing # hide
```

## Cut at the gaps

A lag must mean the same time everywhere. Rows with missing values and jumps of the clock therefore end a record, and the next
one starts with a fresh history. [`split_gaps`](@ref) does this and says why it cut:

```@example pump
parts = split_gaps(logfile, 0.25; outputs=:pressure, inputs=[:drive, :inlet_known],
                   time=:t, run=:run, min_samples=8, yunits="kPa", uunits=["V", "kPa"])
```

Nothing is interpolated. If much of your log ends up in `dropped`, look there first.

## Choose on two rigs, test on the third

All pieces of one rig belong together. If a piece of rig C helped with a choice, a good result on C would mean nothing.

```@example pump
rig_of = Dict(zip(logfile.run, logfile.rig))
rigs = [rig_of[run] for run in parts.groups]
nothing # hide
```

The candidates forecast two samples ahead directly. In such a model `U(1)` is the last value that is known at the moment of
the forecast, so nothing from the future can slip in ([Forecast](@ref) explains this). [`assess_direct`](@ref) compares the
candidates on rigs A and B, one held out at a time, refits the winner on both, and opens rig C at the very end:

```@example pump
candidates = (
    linear = NARX([constant(), U(1, 1), U(1, 2)]),
    squared = NARX([constant(), U(1, 1), U(1, 2), U(2, 1), U(1, 1)^2]),
)
result = assess_direct(candidates, parts; groups=rigs, holdout="C", horizon=2)
```

## Is that good?

Compare with the simplest forecast, which says that the pressure stays as it is:

```@example pump
held_out = parts.records[rigs .== "C"]
model = result.comparison.model
last_value = Model(NARX([Y(1)]), held_out, [1.0])
scores = scorecard((; last_value, model), held_out; horizons=2, simulation=false)

function error_of(name)                          # over all samples of rig C
    rows = filter(r -> r.model == name, scores)
    sqrt(sum(r.n * r.rmse^2 for r in rows) / sum(r.n for r in rows))
end
(last_value=error_of("last_value"), model=error_of("model"))      # kPa
```

```@example pump
longest = argmax(length, held_out)
plot(predict(model, longest), longest)
```

```@setup pump
@assert result.comparison.chosen === :squared && error_of("model") < 0.5 && error_of("last_value") > 10error_of("model")
```

The model comes close to the noise of the pressure sensor (0.1 kPa), on a machine that played no part in the fit. It needs no
knowledge of the future.

## Keep it

```@example pump
save_model(joinpath(mktempdir(), "pressure.toml"), model)
nothing # hide
```

The file is plain text with the equation, its units and its scaling. [`load_model`](@ref) brings it back in another session. Save the
script, the log and the names of the held-out runs next to it, so that you can repeat the result later.

!!! details "Evidence: synthetic evidence"
    Six simulated runs, scored on the two runs of one simulated rig. The rigs are identical here, which real ones never are.
