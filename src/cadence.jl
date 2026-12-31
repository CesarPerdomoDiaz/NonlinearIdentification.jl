const _CadenceRow = @NamedTuple{
    record::String, output::String, unit::String,
    horizon::Int, stride::Int, baseline::Symbol, offset::Union{Missing, Int},
    n::Int, first_target::Int, last_target::Int, rmse::Float64, baseline_rmse::Float64,
    p99::Float64, baseline_p99::Float64,
}

function _cadence_summary(errors)
    all(isfinite, errors) || throw(ArgumentError("nonfinite cadence comparison"))
    peak = maximum(errors)
    rms = iszero(peak) ? 0.0 : peak * sqrt(sum(x -> abs2(x / peak), errors) / length(errors))
    return _positive_loss(rms, peak > 0), _empirical_quantile(sort!(errors), 0.99)
end

"""
    cadence_report(m::DirectModel, records; stride=m.horizon, baseline=:persistence, output_age=0, limit=Inf)

Compare a direct model with a simple forecast, separately for each phase of the clock. If a command changes every fourth sample, a forecast that starts right before a change is worse than the others, and the average hides
it.

The first row of each recording covers all samples (`offset=missing`), the next `stride` rows the starts `1, 1 + stride, ...`, then `2, 2 + stride, ...` and so on. The simple forecast repeats the last value
(`:persistence`) or continues with the last change (`baseline=:velocity`). `output_age` is as in [`forecast`](@ref).

Each row has the fields `record`, `output`, `unit`, `horizon`, `stride`, `baseline`, `offset`, `n`, `first_target`, `last_target`, `rmse`, `baseline_rmse`, `p99` and `baseline_p99`, where `p99` is the 99th percentile
of the absolute error. A forecast that exceeds `limit` is an error here.
"""
function cadence_report(
        m::DirectModel, records; stride = m.horizon, baseline = :persistence,
        output_age = 0, limit::Real = Inf
    )
    stride isa Integer && !(stride isa Bool) && 1 <= stride <= typemax(Int) ||
        throw(ArgumentError("stride must be a positive integer"))
    baseline === :persistence || baseline === :velocity ||
        throw(ArgumentError("choose :persistence or :velocity"))
    s, h = Int(stride), m.horizon
    age = _output_age(output_age)
    if age > 0 && any(_undelivered(t, h, age) for eq in m.model.equations for t in eq.terms)
        throw(ArgumentError("model reads an undelivered output with output_age=$age"))
    end
    history = baseline === :velocity ? 2 : 1
    age <= typemax(Int) - history || throw(ArgumentError("output_age exceeds available history"))
    lo = max(m.warmup, age + history)
    rows = _CadenceRow[]
    for d in _records(records)
        hi = length(d) - h
        hi >= lo && hi - lo + 1 >= s ||
            throw(ArgumentError("record $(d.id) needs at least $s eligible origins"))
        p = _direct_window(m, d, lo, hi, limit)
        p.status === :ok ||
            throw(ArgumentError("forecast failed in record $(d.id) at target $(p.first_invalid)"))
        for j in axes(d.y, 1)
            function score(origins, offset)
                errors = Float64[]
                reference = Float64[]
                for o in origins
                    y = Float64(d.y[j, o + h])
                    k = o - age
                    b = Float64(d.y[j, k])
                    if baseline === :velocity
                        b += (h + age) * (b - Float64(d.y[j, k - 1]))
                    end
                    push!(errors, abs(Float64(p.values[j, o + h]) - y))
                    push!(reference, abs(b - y))
                end
                rmse, tail = _cadence_summary(errors)
                brmse, btail = _cadence_summary(reference)
                return push!(
                    rows, _CadenceRow(
                        (
                            d.id, d.ynames[j], d.yunits[j], h, s, baseline,
                            offset, length(origins), first(origins) + h, last(origins) + h,
                            rmse, brmse, tail, btail,
                        )
                    )
                )
            end
            score(lo:hi, missing)
            for offset in 0:(s - 1)
                start = lo + mod(offset - (lo - 1), s)
                score(start:s:hi, offset)
            end
        end
    end
    return Table(:cadence, rows)
end
