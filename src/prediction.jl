"""
    Prediction

What [`predict`](@ref), [`simulate`](@ref) and [`forecast`](@ref) return: the predicted output on the time grid of the recording. Score it with [`metrics`](@ref), or draw it with `plot(prediction, recording)`.

- `values` has one row for each output and one column for each sample. `valid` says which samples hold a prediction. The first `initialization` samples and everything after a failure are `NaN`.
- `status` is `:ok` or `:diverged`. `first_invalid` is the first sample without a value, and `failed_step` the step at which the calculation broke off.
- `horizon` is the number of steps ahead, or `nothing` for a free run or a path from [`forecast`](@ref).
- `timestamps`, `ynames`, `yunits` and `record_id` describe the recording.

Where did the later inputs come from?

- `input_leads`: for each input, how many samples after the start of the forecast the model had to read. All zero means none.
- `mode`: `:forecast` if they came from a plan or were not needed by a direct model, `:replay` if they were taken as given.
- `evidence`: `:plan`, `:record` (the recording itself), `:history` (a free run with inputs that you gave) or `:none`.
- `availability`: the note about each input that you gave to the [`Experiment`](@ref) or the plan.
- `warnings`: `:measured_inputs` or `:unknown_inputs` if such inputs were read after the start, `:late_inputs`, `:supplied_innovations`, or the reason of a failure.
- `clock_tolerance` and `lateness`: how late a plan was allowed to be and was, in seconds.
"""
struct Prediction{T <: AbstractFloat}
    values::Matrix{T}
    valid::BitVector
    initialization::Int
    status::Symbol
    first_invalid::Union{Int, Nothing}
    failed_step::Union{Int, Nothing}
    horizon::Union{Int, Nothing}
    timestamps::Vector{Float64}
    ynames::Vector{String}
    yunits::Vector{String}
    availability::Vector{Symbol}
    warnings::Vector{Symbol}
    record_id::Union{Nothing, String}
    mode::Symbol
    evidence::Symbol
    input_leads::Vector{Int}
    clock_tolerance::Float64
    lateness::Float64
end

function Base.show(io::IO, ::MIME"text/plain", p::Prediction)
    what = isnothing(p.horizon) ? (p.mode === :forecast ? "Forecast path" : "Simulation") :
        "$(p.horizon)-step prediction"
    print(
        io, what, isnothing(p.record_id) ? "" : " of \"$(p.record_id)\"", ": ",
        count(p.valid), " of ", length(p.valid), " samples", p.status === :ok ? "" : ", $(p.status)"
    )
    lead = maximum(p.input_leads; init = 0)
    if lead == 0
        print(io, "\n  needs no input after the ", isnothing(p.horizon) ? "start" : "forecast origin")
    else
        source = p.evidence === :plan ? "the input plan" : p.evidence === :record ? "the recorded inputs" : "the given inputs"
        print(
            io, "\n  reads ", source, " up to ", _count(lead, "sample"), " after the ", isnothing(p.horizon) ? "start" : "origin",
            p.mode === :replay ? ", so it is a replay and no forecast" : ""
        )
    end
    iszero(p.clock_tolerance) ||
        print(io, "\n  clock tolerance ", p.clock_tolerance, " s, largest accepted lateness ", p.lateness, " s")
    isnothing(p.first_invalid) || print(
        io, "\n  first invalid sample ", p.first_invalid,
        ", failed at sample ", p.failed_step
    )
    # The line above has said this already.
    warnings = setdiff(p.warnings, (:measured_inputs, :unknown_inputs))
    return isempty(warnings) || print(io, "\n  warnings: ", join(warnings, ", "))
end

_uses_errors(m) = any(eq -> any(_noise, eq.terms), m.equations)

function _prediction(
        m, values, n0, horizon, times, availability, failure, record_id;
        mode = :replay, evidence, leads, last = size(values, 2),
        clock_tolerance = 0.0, lateness = 0.0, supplied_innovations = false
    )
    n = size(values, 2)
    valid = falses(n)
    flags = Symbol[]
    # Flag only channels whose future values the equation actually read.
    for label in (:measured, :unknown)
        any(i -> leads[i] > 0 && availability[i] === label, eachindex(leads)) &&
            push!(flags, Symbol(label, :_inputs))
    end
    lateness > 0 && push!(flags, :late_inputs)
    supplied_innovations && push!(flags, :supplied_innovations)
    bad, step = nothing, nothing
    if !isnothing(failure)
        bad, step, warning = failure
        push!(flags, warning)
        values[:, bad:end] .= NaN
    end
    values[:, 1:n0] .= NaN
    valid[(n0 + 1):(isnothing(bad) ? last : bad - 1)] .= true
    return Prediction(
        values, valid, n0, isnothing(bad) ? :ok : :diverged, bad, step,
        horizon, times, copy(m.ynames), copy(m.yunits), copy(availability), flags, record_id,
        mode, evidence, leads, clock_tolerance, lateness
    )
end

# No output is committed until every equation succeeds at this time step.
# Domain failures are trajectory failures. Unrelated programming errors surface.
function _step!(buf, m, y, u, e, k, limit, inject)
    try
        for j in eachindex(m.equations)
            v = _evaleq(m.equations[j], y, u, e, k)
            buf[j] = inject ? v + e[j, k] : v
            isfinite(buf[j]) || return :nonfinite
            abs(buf[j]) <= limit || return :limit_exceeded
        end
    catch err
        err isa DomainError && return :domain_error
        (err isa OverflowError || err isa DivideError) && return :nonfinite
        rethrow()
    end
    return :ok
end

# Recover causal errors on the requested *measured* segment only. Zero entries
# before the first valid prediction are the agreed noise initialization.
function _filter_errors!(e, buf, m, y, u, stop, start = m.warmup + 1)
    for k in max(start, m.warmup + 1):stop
        code = _step!(buf, m, y, u, e, k, Inf, false)
        code === :ok || return (k, code)
        for j in eachindex(buf)
            e[j, k] = y[j, k] - buf[j]
            isfinite(e[j, k]) || return (k, :nonfinite_innovation)
        end
    end
    return nothing
end

"""
    innovations(model, d)

Recover the measured output minus the causal one-step prediction for each
sample, returning a matrix with a zero warm-up prefix. A failed recursion
leaves NaNs from the failure through the end of the record.
"""
function innovations(m::Model{T}, d::Experiment) where {T}
    _checklayout(m, d)
    length(d) > m.warmup || throw(ArgumentError("no samples after warm-up"))
    S = promote_type(T, eltype(d.y))
    e = zeros(S, size(d.y))
    failure = _filter_errors!(
        e, Vector{S}(undef, size(d.y, 1)), m,
        convert(Matrix{S}, d.y), convert(Matrix{S}, d.u), length(d)
    )
    isnothing(failure) || (e[:, failure[1]:end] .= NaN)
    return e
end

function _one_step!(v, buf, m, d, e, limit, stochastic)
    y = convert(typeof(v), d.y)
    u = convert(typeof(v), d.u)
    for k in (m.warmup + 1):length(d)
        code = _step!(buf, m, y, u, e, k, limit, false)
        code === :ok || return (k, k, code)
        for j in eachindex(buf)
            v[j, k] = buf[j]
            if stochastic && k < length(d)
                e[j, k] = d.y[j, k] - buf[j]
                isfinite(e[j, k]) || return (k + 1, k, :nonfinite_innovation)
            end
        end
    end
    return nothing
end

# At the next origin the preceding path's first step is the exact one-step
# prediction needed to recover that origin's innovation. Overwrite just this
# newly available observation. Future errors in the workspace remain zero.
function _rolling!(v, buf, m, d, e, h, limit, stochastic)
    n, w = length(d), m.warmup
    y = similar(v)
    copyto!(view(y, :, 1:w), view(d.y, :, 1:w))
    for origin in w:(n - h)
        target = origin + h
        if origin > w
            for j in eachindex(buf)
                if stochastic
                    e[j, origin] = d.y[j, origin] - y[j, origin]
                    isfinite(e[j, origin]) || return (target, origin, :nonfinite_innovation)
                end
                y[j, origin] = d.y[j, origin]
            end
        end
        for k in (origin + 1):target
            code = _step!(buf, m, y, d.u, e, k, limit, false)
            code === :ok || return (target, k, code)
            for j in eachindex(buf)
                y[j, k] = buf[j]
            end
        end
        for j in eachindex(buf)
            v[j, target] = buf[j]
        end
    end
    return nothing
end

"""
    predict(m, d; horizon=1, limit=Inf, plan=nothing, first_origin=m.warmup)

Predict every sample of a recording from the measured outputs up to `horizon` samples before it. Returns a [`Prediction`](@ref).

For more than one step an equation often needs inputs that come after the start of the forecast. Without a `plan` they are taken from the recording, which is a fair test of the equation, but no forecast. With an
[`InputPlan`](@ref) only the values that were known at the start are used.

A prediction that exceeds `limit` in size ends there and counts as failed. `first_origin` starts at a later sample, for example when a plan begins there.
"""
function predict(
        m::Model{T}, d::Experiment; horizon::Integer = 1, limit::Real = Inf,
        plan::Union{Nothing, InputPlan} = nothing, first_origin::Integer = m.warmup
    ) where {T}
    _checklayout(m, d)
    # Bool compares equal to 0 or 1, including the default origin without a plan.
    first_origin isa Bool && throw(ArgumentError("first_origin must be a sample index"))
    !(horizon isa Bool) && horizon >= 1 || throw(ArgumentError("horizon must be a positive sample count"))
    horizon <= length(d) - m.warmup ||
        throw(ArgumentError("a horizon of $horizon leaves no eligible rows" * _short_hint([d], m.warmup + horizon)))
    _check_prediction_limit(limit)
    h, ny = Int(horizon), size(d.y, 1)
    if !isnothing(plan)
        m.warmup <= first_origin <= length(d) - h ||
            throw(ArgumentError("first origin outside the eligible range"))
        return _plan_predict(m, d, plan, h, Int(first_origin), limit)
    end
    first_origin == m.warmup ||
        throw(ArgumentError("first_origin applies only with an input plan"))
    S = promote_type(T, eltype(d.y))
    v = Matrix{S}(undef, size(d.y))
    buf = Vector{S}(undef, ny)
    stochastic = _uses_errors(m)
    e = zeros(S, ny, stochastic ? length(d) : 0)
    failure = h == 1 ? _one_step!(v, buf, m, d, e, limit, stochastic) :
        _rolling!(v, buf, m, d, e, h, limit, stochastic)
    return _prediction(
        m, v, m.warmup + h - 1, h, copy(d.timestamps), d.availability, failure, d.id;
        evidence = :record, leads = _input_leads(m, h)
    )
end

function _sim_input(m, u)
    if u isa Integer
        isempty(m.unames) || throw(ArgumentError("a length alone requires an autonomous equation"))
        !(u isa Bool) && u > 0 || throw(ArgumentError("supply a positive simulation length"))
        return Matrix{eltype(first(m.equations).coefficients)}(undef, 0, Int(u))
    end
    u isa Union{AbstractVector, AbstractMatrix} ||
        throw(ArgumentError("supply a record, an input vector, a matrix or an autonomous length"))
    a = u isa Matrix ? u : _record_matrix(u)
    size(a, 1) == length(m.unames) || throw(
        DimensionMismatch(
            "input channel count differs: the model has " *
                "$(length(m.unames)) and the matrix $(size(a, 1)) rows. Give one row per input and one column per sample" *
                (size(a, 2) == length(m.unames) ? ", here with permutedims" : "")
        )
    )
    all(x -> x isa Real && isfinite(x), a) || throw(ArgumentError("inputs must be finite real numbers"))
    return a
end

function _sim_prefix(m, history, n)
    if isnothing(history)
        m.warmup == 0 || throw(
            ArgumentError(
                "provide a measured prefix with at least the model warm-up, " *
                    "for example history=prefix(d, m.warmup)"
            )
        )
        n > 0 || throw(ArgumentError("no simulation samples"))
        return 0
    end
    history isa History || throw(ArgumentError("use history=prefix(record, n)"))
    _checklayout(m, history)
    n0 = size(history.y, 2)
    m.warmup <= n0 < n || throw(ArgumentError("need enough history and at least one simulated sample"))
    all(isfinite, history.y) || throw(ArgumentError("nonfinite initialization"))
    return n0
end

# Preserve the measured prefix. Validate each new step before running any
# callbacks. History omits the original jitter allowance, so its join uses
# only the strict half-period bound. Fully generated steps use grid resolution,
# including the anchor's precision when a pre-trigger clock crosses zero.
function _path_timestamps(t0, dt, observed, n, join_atol)
    times = Vector{Float64}(undef, n)
    n0 = isnothing(observed) ? 0 : length(observed)
    n0 == 0 || copyto!(times, 1, observed, 1, n0)
    resolution = 8eps(max(abs(t0), dt))
    for k in (n0 + 1):n
        t = t0 + (k - 1) * dt
        atol = k == n0 + 1 ? max(resolution, join_atol) : resolution
        isfinite(t) && (k == 1 || _grid_step(times[k - 1], t, dt, atol)) ||
            throw(ArgumentError("invalid generated timestamp at sample $k. Rebase the clock before conversion"))
        times[k] = t
    end
    return times
end

function _trajectory!(y, m, u, e, n0, limit, inject, stochastic)
    buf = Vector{eltype(y)}(undef, size(y, 1))
    if stochastic && n0 > m.warmup
        failure = _filter_errors!(e, buf, m, y, u, n0)
        isnothing(failure) || return (n0 + 1, failure[1], failure[2])
    end
    for k in (n0 + 1):size(y, 2)
        code = _step!(buf, m, y, u, e, k, limit, inject)
        code === :ok || return (k, k, code)
        for j in eachindex(buf)
            y[j, k] = buf[j]
        end
    end
    return nothing
end

"""
    simulate(m, d::Experiment; start=m.warmup, limit=Inf, noise=nothing)
    simulate(m, u; history, limit=Inf, noise=nothing)

Let the model run alone. It sees the inputs and the first measured outputs, and from then on only its own output. Returns a [`Prediction`](@ref).

With a recording `d` it starts from the first `start` samples of `d` and follows its inputs. With a matrix of inputs `u`, one row for each input, give the first outputs with `history=prefix(d, n)`. If the
model has no input, `u` is the number of samples.

A run that exceeds `limit` in size ends there and counts as failed. `noise` adds errors that you supply, one row for each output and one column for each sample after the start. [`ensemble`](@ref) draws them for you.
"""
function simulate(m::Model, d::Experiment; start::Integer = m.warmup, kwargs...)
    # Detach the start, so that no later output can reach the model.
    return _simulate(m, isempty(d.unames) ? length(d) : d.u, prefix(d, start), :record; kwargs...)
end
simulate(m::Model, u; history = nothing, kwargs...) = _simulate(m, u, history, isnothing(history) ? :none : :history; kwargs...)
function _simulate(m::Model{T}, u, history, evidence; limit::Real = Inf, noise = nothing) where {T}
    _check_prediction_limit(limit)
    a = _sim_input(m, u)
    ny, n = length(m.equations), size(a, 2)
    n0 = _sim_prefix(m, history, n)
    base = isnothing(history) ? T : promote_type(T, eltype(history.y))
    # Nullable and type-erased columns can carry the same Float64 signal.
    A = nonmissingtype(eltype(a))
    wide = A === Float64 || (!isconcretetype(A) && any(v -> v isa Float64, a))
    S = wide ? Float64 : base
    x = a isa Matrix{S} ? a : Matrix{S}(a)
    if x !== a
        all(isfinite, x) || throw(ArgumentError("inputs exceed working precision"))
        any(t -> iszero(t[1]) && !iszero(t[2]), zip(x, a)) &&
            throw(ArgumentError("input below working precision"))
    end
    t0 = isnothing(history) ? 0.0 : history.t0
    times = _path_timestamps(t0, m.Ts, isnothing(history) ? nothing : history.timestamps, n, Inf)
    y = Matrix{S}(undef, ny, n)
    n0 == 0 || copyto!(view(y, :, 1:n0), history.y)
    stochastic = _uses_errors(m)
    inject = !isnothing(noise)
    e = zeros(S, ny, stochastic || inject ? n : 0)
    if inject
        z = noise isa Matrix ? noise : _record_matrix(noise)
        size(z) == (ny, n - n0) || throw(DimensionMismatch("supply noise only for post-prefix samples"))
        all(v -> v isa Real && isfinite(v), z) || throw(ArgumentError("nonfinite innovations"))
        e[:, (n0 + 1):end] .= z
        all(isfinite, e) || throw(ArgumentError("innovations exceed working precision"))
        if eltype(z) !== S
            any(t -> iszero(t[1]) && !iszero(t[2]), zip(view(e, :, (n0 + 1):n), z)) &&
                throw(ArgumentError("innovation below working precision"))
        end
    end
    failure = _trajectory!(y, m, x, e, n0, limit, inject, stochastic)
    # The training labels say nothing about a new input matrix.
    availability = isnothing(history) ? fill(:unknown, length(m.unames)) : history.availability
    record_id = isnothing(history) ? nothing : history.id
    return _prediction(
        m, y, n0, nothing, times, availability, failure, record_id;
        evidence, leads = _input_leads(m, n - n0),
        supplied_innovations = inject
    )
end

@inline function _scaled_innovation(s, z)
    v = s * z
    iszero(v) && !iszero(s) && !iszero(z) &&
        throw(ArgumentError("sampled innovation below Float64 range"))
    return v
end

"""
    ensemble(m, d::Experiment; seed, start=m.warmup, draws=100, sigma=1.0, limit=Inf)
    ensemble(m, u; history, seed, draws=100, sigma=1.0, limit=Inf)

Repeat [`simulate`](@ref) with random errors, normally distributed with the standard deviation `sigma`, one number or one for each output. Returns a vector with `draws` predictions, also those that failed. For other
errors pass your own `noise` to `simulate`.
"""
ensemble(m::Model, d::Experiment; start::Integer = m.warmup, kwargs...) =
    ensemble(m, isempty(d.unames) ? length(d) : d.u; history = prefix(d, start), kwargs...)
function ensemble(
        m::Model, u; history = nothing, seed::Integer, draws::Integer = 100,
        sigma = 1.0, limit::Real = Inf
    )
    _check_draws(draws, seed, 1)
    x = _sim_input(m, u)
    n, ny = size(x, 2), length(m.equations)
    n0 = _sim_prefix(m, history, n)
    scales = sigma isa Real ? Iterators.repeated(sigma, ny) :
        _fold_sequence(sigma, "noise standard deviations", m.ynames)
    s = Float64[]
    for v in scales
        length(s) < ny || throw(DimensionMismatch("supply one standard deviation per output"))
        v isa Real && !(v isa Bool) && (iszero(v) || 0 < Float64(v) < Inf) ||
            throw(ArgumentError("invalid noise standard deviation"))
        push!(s, Float64(v))
    end
    length(s) == ny || throw(DimensionMismatch("supply one standard deviation per output"))
    rng = Random.Xoshiro(seed)
    return [
        simulate(m, x; history, limit, noise = _scaled_innovation.(s, randn(rng, ny, n - n0)))
            for _ in 1:Int(draws)
    ]
end
