function _check_prediction_limit(limit)
    return !(limit isa Bool) && limit > 0 ||
        throw(ArgumentError("limit must be a positive numeric threshold"))
end

# Lags of each input in the retained terms, including nested arguments.
function _input_lags(m::Model)
    lags = [Set{Int}() for _ in m.unames]
    visit(t) = (t.kind === :u && push!(lags[t.channel], t.lag); foreach(visit, t.args))
    foreach(eq -> foreach(visit, eq.terms), m.equations)
    return [sort!(collect(s)) for s in lags]
end

_input_leads(m, steps) = [isempty(l) ? 0 : max(0, steps - first(l)) for l in _input_lags(m)]

const _InputNeed = @NamedTuple{channel::Int, name::String, lags::Vector{Int}, max_lead::Int, leads::Vector{Int}}

"""
    input_requirements(model; horizon=1)

List what a forecast of `horizon` steps needs from each input after its
origin. Each row has the fields `channel`, `name`, `lags`, `max_lead` and
`leads`: the lags in the retained terms, the largest future lead and all
required leads.

A term `U(d)` evaluated `h` steps ahead reads the input `h - d` samples after
the origin. Lags at least as long as the horizon need only past inputs. Terms
dropped by selection are ignored. For coupled outputs the result covers every
equation along the whole path, even if one output alone would need less.
For a simulation, pass the number of simulated samples as `horizon`.
"""
input_requirements(m::Model; horizon::Integer = 1) = _input_needs(m, horizon)
function _input_needs(m, horizon)
    !(horizon isa Bool) && horizon >= 1 || throw(ArgumentError("horizon must be a positive sample count"))
    lags, leads = _input_lags(m), _input_leads(m, Int(horizon))
    return Table(:requirements, _InputNeed[_InputNeed((i, m.unames[i], lags[i], leads[i], collect(1:leads[i]))) for i in eachindex(m.unames)])
end

"""
    InputPlan(schedule, Ts; id, issued_at, source=:scheduled, unames=nothing, uunits=nothing, clock_tolerance=0)
    InputPlan(issues, Ts; id, source=:forecast, unames=nothing, uunits=nothing, clock_tolerance=0)

The later inputs as they were known when a forecast was made. Pass it to [`predict`](@ref), [`forecast`](@ref) or [`scorecard`](@ref) instead of using the inputs that were recorded afterwards.

- A `schedule` has one value for every sample of the recording and was fixed at the time `issued_at`, with `-Inf` for a schedule from before the start.
- `issues` is a vector with one entry `(origin=k, issued_at=time, values=[...])` for each moment of a forecast. `origin` is the last known sample. `values` begin one sample later, with one row for each input.
  Use `missing` for a value that was not known.

# Keywords
- `id`: the `id` of the recording. The sampling period `Ts`, the names `unames` and the units `uunits` must match it too.
- `source`: `:scheduled` or `:forecast`, for all inputs or one for each.
- `clock_tolerance`: how late a value may be, in seconds, if two clocks do not agree. It must be less than half a sampling period.

A value that is missing or came too late is an error. Take `issued_at` from the time stamps of the recording, as in `d.timestamps[k]`, because a time that you compute again can be later by one digit.
The package checks that a plan is complete and in time. It cannot check that it is true.
"""
struct InputPlan{T <: Union{Float32, Float64}}
    fixed::Bool
    blocks::Vector{Matrix{T}}
    issued_at::Vector{Float64}
    index::Dict{Int, Int}
    Ts::Float64
    id::String
    unames::Vector{String}
    uunits::Vector{String}
    source::Vector{Symbol}
    clock_tolerance::Float64
    # Set for validation segments only. The measured clock of origins 0:n and
    # the number of samples before the segment.
    clock::Vector{Float64}
    offset::Int
    # Storage is pooled, but a later issue must not widen earlier arithmetic.
    single::BitVector
end
InputPlan{T}(args::Vararg{Any, 12}) where {T} =
    InputPlan{T}(args..., BitVector(fill(T === Float32, length(args[2]))))

function _plan_block(x)
    a = _record_matrix(x)
    all(v -> ismissing(v) || _record_signal(v), a) ||
        throw(ArgumentError("planned inputs must be missing or finite without underflow on conversion"))
    return a
end

# Check each original value. A rounded-down issue could pass the release
# check, and a finite negative overflow must never become a prior schedule.
function _issue_seconds(t)
    if t isa Real && !(t isa Bool)
        stamp = Float64(t)
        isfinite(stamp) && t == stamp && return stamp
        stamp == -Inf && isinf(t) && return stamp
    end
    throw(ArgumentError("use exact Float64 seconds for issue times, or -Inf for a prior schedule"))
end

function _input_plan(fixed, raw, issued, index, Ts, id, source, unames, uunits, clock_tolerance)
    _check_record_id(id)
    _check_period(Ts)
    times = Float64[_issue_seconds(t) for t in issued]
    !(clock_tolerance isa Bool) && _record_finite(clock_tolerance) && 0 <= clock_tolerance < Ts / 2 ||
        throw(ArgumentError("clock tolerance must be nonnegative and below half a sample period"))
    tolerance = Float64(clock_tolerance)
    tolerance > clock_tolerance && (tolerance = prevfloat(tolerance))
    tolerance < Float64(Ts) / 2 || throw(ArgumentError("clock tolerance reaches half the stored sample period"))
    blocks = Matrix[_plan_block(x) for x in raw]
    nu = size(first(blocks), 1)
    all(b -> size(b, 1) == nu, blocks) ||
        throw(DimensionMismatch("input channel count differs between issues"))
    names = _record_labels(unames, ["u$i" for i in 1:nu], "input names")
    units = _record_labels(uunits, fill("", nu), "input units")
    sources = source isa Symbol ? fill(source, nu) :
        Symbol[_fold_sequence(source, "input sources", names)...]
    length(sources) == nu || throw(DimensionMismatch("expected one source per input"))
    all(in((:scheduled, :forecast)), sources) ||
        throw(ArgumentError("a plan is :scheduled or :forecast, never a measurement"))
    single = BitVector(nonmissingtype(eltype(b)) === Float32 for b in blocks)
    T = all(single) ? Float32 : Float64
    # NaN marks a value that was not issued. Supplied NaNs were rejected above.
    filled = [Matrix{T}(map(v -> ismissing(v) ? T(NaN) : T(v), b)) for b in blocks]
    return InputPlan{T}(
        fixed, filled, times, index, Float64(Ts), string(id),
        names, units, sources, tolerance, Float64[], 0, single
    )
end

function InputPlan(
        issues::AbstractVector{<:NamedTuple}, Ts::Real; id, source = :forecast,
        unames = nothing, uunits = nothing, clock_tolerance = 0
    )
    isempty(issues) && throw(ArgumentError("a plan needs at least one issue"))
    all(r -> all(k -> hasproperty(r, k), (:origin, :issued_at, :values)), issues) ||
        throw(ArgumentError("each issue needs origin, issued_at and values"))
    all(r -> r.origin isa Integer && !(r.origin isa Bool) && 0 <= r.origin <= typemax(Int), issues) ||
        throw(ArgumentError("origins must be nonnegative sample indices"))
    origins = Int[r.origin for r in issues]
    allunique(origins) ||
        throw(ArgumentError("origins must be distinct nonnegative sample indices"))
    index = Dict{Int, Int}(o => i for (i, o) in enumerate(origins))
    return _input_plan(
        false, Any[r.values for r in issues], (r.issued_at for r in issues), index,
        Ts, id, source, unames, uunits, clock_tolerance
    )
end

# Loosely typed vectors, for example after filtering or parsing.
function InputPlan(x::AbstractVector, Ts::Real; kwargs...)
    isempty(x) && throw(ArgumentError("a plan needs at least one issue or sample"))
    all(v -> v isa NamedTuple, x) && return InputPlan(NamedTuple[x...], Ts; kwargs...)
    all(v -> ismissing(v) || v isa Real, x) ||
        throw(ArgumentError("a plan is a vector of issues or a schedule of numbers"))
    return InputPlan(Union{Missing, Real}[x...], Ts; kwargs...)
end
InputPlan(
    schedule::Union{AbstractVector{<:Union{Missing, Real}}, AbstractMatrix}, Ts::Real;
    id, issued_at, source = :scheduled, unames = nothing, uunits = nothing, clock_tolerance = 0
) =
    _input_plan(
    true, [schedule], [issued_at], Dict{Int, Int}(), Ts, id, source, unames, uunits,
    clock_tolerance
)

function Base.show(io::IO, ::MIME"text/plain", p::InputPlan)
    print(io, "InputPlan for record \"", p.id, "\", ")
    isempty(p.unames) ? print(io, "no inputs, ") :
        print(io, join((string(n, " (", s, ")") for (n, s) in zip(p.unames, p.source)), ", "), ", ")
    p.fixed ? print(io, "fixed schedule of ", size(only(p.blocks), 2), " samples") :
        print(io, length(p.blocks), " forecast origins")
    return iszero(p.clock_tolerance) || print(io, ", clock tolerance ", p.clock_tolerance, " s")
end

# Validate before computing anything, so a mismatch cannot yield a partial result.
function _check_plan(plan, d)
    plan.id == d.id || throw(
        ArgumentError(
            "input plan is for record $(plan.id), not $(d.id)" *
                (
                !(plan.id in _lineage(d)) ? "" : _starts_later(d, 1, plan.id) ? ". This piece starts later and needs a plan of its own" :
                    ". This piece starts with that record, so cut it with id=\"$(plan.id)\""
            )
        )
    )
    plan.Ts == d.Ts || throw(ArgumentError("input plan and record have different sample periods, $(plan.Ts) and $(d.Ts) s"))
    plan.unames == d.unames ||
        throw(
        ArgumentError(
            "input plan has different channel names or order" *
                (
                length(plan.unames) == length(d.unames) ? ". Give the plan unames=d.unames and uunits=d.uunits" :
                    ", $(length(plan.unames)) inputs instead of $(length(d.unames)). A matrix has one input per row"
            )
        )
    )
    plan.uunits == d.uunits || throw(ArgumentError("input plan has different units. Give it uunits=d.uunits if its values are in these"))
    return nothing
end

# Origin zero lies one sample before the record.
_origin_time(d, o) = o == 0 ? first(d.timestamps) - d.Ts : d.timestamps[o]

# The pre-record deadline may lie between two Float64 timestamps. Compare
# the three stored quantities exactly, once per record at most. Only round
# an accepted positive delay, independently of the caller's BigFloat settings.
@noinline function _pre_record_delay(issued, first_time, dt, tolerance)
    Q = Rational{BigInt}
    delay = Q(issued) - Q(first_time) + Q(dt)
    delay <= Q(tolerance) || return nothing
    delay <= 0 && return 0.0
    return _inference_round(numerator(delay), denominator(delay), 0)
end

# Write planned inputs after origin o and return how late they were issued.
# Unneeded entries become NaN, so any access beyond the declared requirements
# would show up as a failed forecast.
function _load_plan!(u, plan, d, need, o, steps)
    fill!(view(u, :, (o + 1):(o + steps)), NaN)
    all(iszero, need) && return 0.0
    i = plan.fixed ? 1 : get(plan.index, o, 0)
    at() = "origin $(o + plan.offset) of record $(d.id)"
    i == 0 && throw(ArgumentError("input plan has no issue for $(at())"))
    issued = plan.issued_at[i]
    if issued == -Inf
        delay = 0.0
    elseif o == 0 && plan.offset == 0
        # A segment starting at row one keeps the first measured time at
        # clock[2]. Other segments have a real parent time for local origin 0.
        first_time = isempty(plan.clock) ? first(d.timestamps) : plan.clock[2]
        delay = _pre_record_delay(issued, first_time, d.Ts, plan.clock_tolerance)
        isnothing(delay) && throw(
            ArgumentError(
                "input plan for $(at()) was issued at $issued s, " *
                    "after the pre-record deadline ($first_time - $(d.Ts)) s"
            )
        )
    else
        t = isempty(plan.clock) ? d.timestamps[o] : plan.clock[o + 1]
        delay = issued - t
        _within_duration(issued, t, delay, plan.clock_tolerance) ||
            throw(ArgumentError("input plan for $(at()) was issued at $issued s, after the origin at $t s"))
    end
    block, shift = plan.blocks[i], plan.fixed ? o : 0
    for c in eachindex(need), lead in 1:need[c]
        k = shift + lead
        v = k <= size(block, 2) ? block[c, k] : eltype(block)(NaN)
        isnan(v) && throw(ArgumentError("input plan lacks $(plan.unames[c]) at lead $lead from $(at())"))
        u[c, o + lead] = v
    end
    return max(0.0, delay)
end

# Observed signals and the forecast workspace stay in separate arrays.
mutable struct _ForecastWork{T, S}
    y0::Matrix{S}
    u0::Matrix{S}
    e0::Matrix{T}
    y::Matrix{T}
    u::Matrix{T}
    e::Matrix{T}
    buf::Vector{T}
    lateness::Float64
    filtered::Int
end
function _forecast_work(::Type{T}, m, d, n; single_origin = false) where {T}
    ny, nu = length(m.equations), length(m.unames)
    ne = _uses_errors(m) ? n : 0
    # For one deterministic path, copy only the lag window in
    # _forecast_path! before any equation is evaluated. Rolling forecasts
    # and innovation filtering retain the complete working-precision copy.
    y0, u0 = single_origin && iszero(ne) ? (d.y, d.u) : (Matrix{T}(d.y), Matrix{T}(d.u))
    return _ForecastWork{T, eltype(y0)}(
        y0, u0, zeros(T, ny, min(ne, length(d))),
        fill(T(NaN), ny, n), fill(T(NaN), nu, n), zeros(T, ny, ne),
        Vector{T}(undef, ny), 0.0, m.warmup
    )
end

# Roll forward from origin o. Only columns through o are copied from the record.
function _forecast_path!(w, m, d, plan, need, o, steps, limit)
    past = max(1, o - m.warmup + 1):o
    copyto!(view(w.y, :, past), view(w.y0, :, past))
    copyto!(view(w.u, :, past), view(w.u0, :, past))
    if !isempty(w.e)
        copyto!(view(w.e, :, past), view(w.e0, :, past))
        fill!(view(w.e, :, (o + 1):(o + steps)), 0)
    end
    isnothing(plan) || (w.lateness = max(w.lateness, _load_plan!(w.u, plan, d, need, o, steps)))
    for k in (o + 1):(o + steps)
        code = _step!(w.buf, m, w.y, w.u, w.e, k, limit, false)
        code === :ok || return (k, code)
        for j in eachindex(w.buf)
            w.y[j, k] = w.buf[j]
        end
    end
    return nothing
end

# An unused plan cannot rescue a Float32 overflow by changing precision.
function _forecast_type(::Type{T}, d, plan, need, o) where {T}
    S = promote_type(T, eltype(d.y))
    (S === Float64 || isnothing(plan) || all(iszero, need)) && return S
    i = plan.fixed ? 1 : get(plan.index, o, 0)
    # Leave missing-issue errors to _load_plan! at the requested origin.
    return iszero(i) || plan.single[i] ? S : Float64
end

function _plan_predict(
        m::Model{T}, d, plan::InputPlan, h, first_origin, limit;
        last_origin = length(d) - h, mode = :forecast, evidence = :plan,
        availability = plan.source
    ) where {T}
    _check_plan(plan, d)
    need = _input_leads(m, h)
    S = _forecast_type(T, d, plan, need, first_origin)
    w = _forecast_work(S, m, d, length(d))
    other = nothing
    v = fill(S(NaN), size(d.y))
    failure, lateness = nothing, 0.0
    for o in first_origin:last_origin
        # Match a standalone forecast on the measured prefix. Keep independent
        # innovation histories for each precision, advancing each at most once.
        R = _forecast_type(T, d, plan, need, o)
        if R !== eltype(w.buf)
            isnothing(other) && (other = _forecast_work(R, m, d, length(d)))
            w, other = other, w
            R === Float64 && eltype(v) === Float32 && (v = Matrix{Float64}(v))
        end
        if !isempty(w.e)
            # Innovations use measured inputs, never the plan issued earlier.
            bad = _filter_errors!(w.e0, w.buf, m, w.y0, w.u0, o, w.filtered + 1)
            w.filtered = o
            if !isnothing(bad)
                failure = (o + h, bad...)
                break
            end
        end
        bad = _forecast_path!(w, m, d, plan, need, o, h, limit)
        lateness = max(lateness, w.lateness)
        if !isnothing(bad)
            failure = (o + h, bad...)
            break
        end
        copyto!(view(v, :, o + h), view(w.y, :, o + h))
    end
    return _prediction(
        m, v, first_origin + h - 1, h, copy(d.timestamps), availability, failure, d.id;
        mode, evidence, leads = need, last = last_origin + h,
        clock_tolerance = plan.clock_tolerance, lateness
    )
end

# Replay the recorded inputs from selected origins only. The values agree with
# predict(m, d; horizon=h), without the influence of origins outside the window.
function _replay_window(m, d, h, first_origin, last_origin, limit)
    recorded = InputPlan(d.u, d.Ts; id = d.id, issued_at = -Inf, unames = d.unames, uunits = d.uunits)
    return _plan_predict(
        m, d, recorded, h, first_origin, limit; last_origin, mode = :replay,
        evidence = :record, availability = d.availability
    )
end

function _check_known_inputs(m, need, h)
    c = findfirst(>(0), need)
    return isnothing(c) || throw(
        ArgumentError(
            "a $h-step forecast needs $(m.unames[c]) up to " *
                "lead $(need[c]), supply an input plan as the third argument, as in forecast(m, d, plan; horizon=$h)"
        )
    )
end

"""
    forecast(model, observed, plan=nothing; horizon, limit=Inf)

Continue a recording: predict the next `horizon` samples after the end of `observed`, which holds what is known at this moment. Returns a [`Prediction`](@ref) over the recording and the forecast, with values
on the forecast samples only.

If the equation needs later inputs, give them as an [`InputPlan`](@ref). [`input_requirements`](@ref) lists them. A missing value is an error and never filled in. To score many forecasts of one recording use
[`predict`](@ref) with a plan.
"""
function forecast(
        m::Model{T}, d::Experiment, plan::Union{Nothing, InputPlan} = nothing;
        horizon::Integer, limit::Real = Inf
    ) where {T}
    _checklayout(m, d)
    !(horizon isa Bool) && horizon >= 1 || throw(ArgumentError("horizon must be a positive sample count"))
    length(d) >= m.warmup ||
        throw(ArgumentError("observed record is shorter than the model warm-up"))
    _check_prediction_limit(limit)
    h, n = Int(horizon), length(d)
    need = _input_leads(m, h)
    isnothing(plan) ? _check_known_inputs(m, need, h) : _check_plan(plan, d)
    times = _path_timestamps(first(d.timestamps), d.Ts, d.timestamps, Base.Checked.checked_add(n, h), d.atol)
    w = _forecast_work(_forecast_type(T, d, plan, need, n), m, d, length(times); single_origin = true)
    bad = isempty(w.e) ? nothing : _filter_errors!(w.e0, w.buf, m, w.y0, w.u0, n)
    failure = if !isnothing(bad)
        (n + 1, bad...)
    else
        bad = _forecast_path!(w, m, d, plan, need, n, h, limit)
        isnothing(bad) ? nothing : (bad[1], bad...)
    end
    return _prediction(
        m, w.y, n, nothing, times, isnothing(plan) ? d.availability : plan.source,
        failure, d.id; mode = :forecast, evidence = isnothing(plan) ? :record : :plan,
        leads = need, clock_tolerance = isnothing(plan) ? 0.0 : plan.clock_tolerance,
        lateness = w.lateness
    )
end

# Re-index a plan for a validation segment of d. Samples outside the segment are
# unavailable to the fold and are removed. Segments use an ideal time grid, so
# keep the measured clock to judge issue times exactly as predict does.
function _plan_segment(p::InputPlan{T}, d, rows, id) where {T}
    shift, n = first(rows) - 1, length(rows)
    clock = [_origin_time(d, o) for o in shift:last(rows)]
    if p.fixed
        block = only(p.blocks)
        keep = first(rows):min(last(rows), size(block, 2))
        return InputPlan{T}(
            true, [block[:, keep]], p.issued_at, p.index, p.Ts, id,
            p.unames, p.uunits, p.source, p.clock_tolerance, clock, shift
        )
    end
    index = Dict{Int, Int}(o - shift => i for (o, i) in p.index if 0 <= o - shift <= n)
    return InputPlan{T}(
        false, p.blocks, p.issued_at, index, p.Ts, id, p.unames, p.uunits, p.source,
        p.clock_tolerance, clock, shift, p.single
    )
end

function _plan_table(plans)
    isnothing(plans) && return nothing
    list = plans isa InputPlan ? [plans] : collect(plans)
    all(p -> p isa InputPlan, list) || throw(ArgumentError("expected input plans"))
    allunique([p.id for p in list]) ||
        throw(ArgumentError("duplicate input plan for a record"))
    return Dict{String, InputPlan}(p.id => p for p in list)
end
_plan_for(::Nothing, id) = nothing
_plan_for(table, id) =
    haskey(table, id) ? table[id] : throw(ArgumentError("no input plan for record $id"))
