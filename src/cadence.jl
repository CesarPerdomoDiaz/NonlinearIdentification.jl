const _CadenceRow = @NamedTuple{trial::String, output::String, unit::String,
    horizon::Int, stride::Int, baseline::Symbol, offset::Union{Missing,Int},
    n::Int, first_target::Int, last_target::Int, rmse::Float64, baseline_rmse::Float64,
    p99::Float64, baseline_p99::Float64}

function _cadence_summary(errors)
    all(isfinite, errors) || throw(ArgumentError("nonfinite cadence comparison"))
    peak = maximum(errors)
    rms = iszero(peak) ? 0.0 : peak * sqrt(sum(x -> abs2(x / peak), errors) / length(errors))
    _positive_loss(rms,peak > 0), _empirical_quantile(sort!(errors), 0.99)
end

"""
    cadence_report(m::DirectModel, trials; stride=m.horizon, baseline=:persistence, output_age=0, limit=Inf)

Compare a frozen direct forecast to a causal baseline on held-out records.
For each trial and output, the first row covers all common targets
(`offset=missing`). The next `stride` rows partition them by the zero-based
origin offset `mod(origin - 1, stride)`, restarting at each record's first
sample. Each row has the fields `trial`, `output`, `unit`, `horizon`, `stride`,
`baseline`, `offset`, `n`, `first_target`, `last_target`, `rmse`,
`baseline_rmse`, `p99` and `baseline_p99`. Target indices are one-based. `n`
counts targets, and `p99` is the type-7 99th percentile of absolute error. Both
error measures are in output units.

At origin `o`, set `output_age=a` for a fixed delay of `a` samples.
The latest delivered measurement is at `k=o-a`. Persistence uses `y[k]`
and `baseline=:velocity` uses `y[k] + (m.horizon+a) * (y[k] - y[k-1])`.
The default assumes immediate delivery. Pass the delay again at scoring,
even after a delayed fit. A model reading newer outputs is rejected.
Record the delay with the results. Scoring begins when both predictors
have enough history. A failed prediction on this window, nonfinite error or
empty offset invalidates the comparison and raises an error.

Choose stride and baseline before scoring. Report all offsets, including
those worse than baseline. These are descriptive scheduling sensitivities,
not independent replicates or confidence bounds. Caller supplies separate
assessment records and ensures origin-time availability of measurements.
"""
function cadence_report(m::DirectModel, trials; stride=m.horizon, baseline=:persistence,
                        output_age=0, limit::Real=Inf)
    stride isa Integer && !(stride isa Bool) && 1 <= stride <= typemax(Int) ||
        throw(ArgumentError("stride must be a positive integer"))
    baseline === :persistence || baseline === :velocity ||
        throw(ArgumentError("choose :persistence or :velocity"))
    s, h = Int(stride), m.horizon
    age = _output_age(output_age)
    if age > 0 && any(_undelivered(t,h,age) for eq in m.model.equations for t in eq.terms)
        throw(ArgumentError("model reads an undelivered output with output_age=$age"))
    end
    history = baseline === :velocity ? 2 : 1
    age <= typemax(Int)-history || throw(ArgumentError("output_age exceeds available history"))
    lo = max(m.warmup, age+history)
    rows = _CadenceRow[]
    for d in _records(trials)
        hi = length(d) - h
        hi >= lo && hi - lo + 1 >= s ||
            throw(ArgumentError("trial $(d.id) needs at least $s eligible origins"))
        p = _direct_window(m, d, lo, hi, limit)
        p.status === :ok ||
            throw(ArgumentError("forecast failed in trial $(d.id) at target $(p.first_invalid)"))
        for j in axes(d.y, 1)
            function score(origins, offset)
                errors = Float64[]
                reference = Float64[]
                for o in origins
                    y = Float64(d.y[j, o+h])
                    k = o - age
                    b = Float64(d.y[j, k])
                    if baseline === :velocity
                        b += (h+age) * (b - Float64(d.y[j, k-1]))
                    end
                    push!(errors, abs(Float64(p.values[j, o+h]) - y))
                    push!(reference, abs(b - y))
                end
                rmse, tail = _cadence_summary(errors)
                brmse, btail = _cadence_summary(reference)
                push!(rows, _CadenceRow((d.id, d.ynames[j], d.yunits[j], h, s, baseline,
                    offset, length(origins), first(origins)+h, last(origins)+h,
                    rmse, brmse, tail, btail)))
            end
            score(lo:hi, missing)
            for offset in 0:s-1
                start = lo + mod(offset - (lo - 1), s)
                score(start:s:hi, offset)
            end
        end
    end
    Table(:cadence, rows)
end
