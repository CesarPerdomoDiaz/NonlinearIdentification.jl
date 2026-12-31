# A direct equation uses target-relative lags greater than or equal to h.
# Resolve and filter the user's one-step dictionary *before* translating it.
function _direct_term(t::Term, h)
    t.kind === :e && throw(ArgumentError("a direct model cannot have noise terms such as E(1)"))
    if t.kind in (:y, :u)
        t.lag >= 1 || throw(ArgumentError("use U(1) for the input at the origin, U(0) is later"))
        lag = Base.Checked.checked_add(t.lag, h - 1)
        return t.kind === :y ? Y(lag, t.channel) : U(lag, t.channel)
    end
    return Term(t.kind, t.channel, t.lag, t.key, t.f, Term[_direct_term(a, h) for a in t.args])
end

function _direct_spec(spec::NARX, d, h::Int; check_length = true, output_age = 0)
    age = _output_age(output_age)
    lists, w = _resolve(spec, d)
    if age > 0 && any(_undelivered(t, 1, age) for ts in lists for t in ts)
        throw(ArgumentError("direct dictionary reads an undelivered output with output_age=$age"))
    end
    # Even an intercept-only model starts with one observed sample.
    !check_length || max(1, w) <= length(d) - h ||
        throw(ArgumentError("no direct targets remain after history and horizon" * _orientation_hint((d,))))
    guard = Base.Checked.checked_add(max(1, w), h - 1)
    return NARX([[_direct_term(t, h) for t in ts] for ts in lists]; warmup = guard)
end

function _check_direct_term(t, h)
    if t.kind === :e || (t.kind in (:u, :y) && t.lag < h)
        throw(ArgumentError("term requires information unavailable at the forecast origin"))
    end
    return foreach(a -> _check_direct_term(a, h), t.args)
end

"""
    DirectModel

An equation for one fixed number of steps ahead, from [`fitdirect`](@ref). `model` holds the equation, `horizon` the steps, `warmup` the number of earlier samples that a forecast needs, and `scaling` the
[`ChannelScaling`](@ref) or `nothing`. The printed lags count back from the target. It cannot run freely, since it knows nothing about the steps between.
"""
struct DirectModel{T}
    model::Model{T}
    horizon::Int
    warmup::Int
    scaling::Union{Nothing, ChannelScaling}
    function DirectModel(m::Model{T}, h::Int, scaling = nothing) where {T}
        1 <= h <= m.warmup && isempty(m.contemporaneous) ||
            throw(ArgumentError("invalid direct horizon or contemporaneous input"))
        for eq in m.equations, t in eq.terms
            _check_direct_term(t, h)
        end
        if !isnothing(scaling)
            T == Float64 || throw(ArgumentError("standardized coefficients must be Float64"))
            _check_scaled(scaling, m)
        end
        return new{T}(m, h, m.warmup - h + 1, scaling)
    end
end
# One thing in a broadcast, as in predict.(model, records).
Base.broadcastable(x::Union{Experiment, NARX, Model, DirectModel, ChannelScaling, LeastSquares, FROLS, ELS}) = Ref(x)

function _direct_horizon(h)
    h isa Integer && !(h isa Bool) && 1 <= h < typemax(Int) ||
        throw(ArgumentError("horizon must be a positive sample count"))
    return Int(h)
end

"""
    fitdirect(spec, records, solver=LeastSquares(); horizon, output_age=0, weighting=:rows,
              preprocess=:none, blockrows=0, max_bytes=512*1024^2)

Fit an equation that jumps straight to the value `horizon` steps ahead and uses only what is known at the start of the forecast. It needs no later input.
Returns a [`DirectModel`](@ref) with the fields `model`, `horizon`, `warmup` and `scaling`.

Write the terms as seen from the start: `Y(1)` and `U(1)` are the newest values that are known there. The printed equation counts from the target, so `U(1)`
appears as `u[k-3]` for `horizon=3`. A delay of `d` samples becomes `U(d - horizon + 1)`. With `Y(1)` in the equation also offer all lags up to `U(d)`.

# Keywords
- `preprocess=:standardize` subtracts the mean of each channel and divides by its spread. Forecasts stay in the original units. The default is `preprocess=:none` here and in
  [`compare_direct`](@ref), but `preprocess=:standardize` in [`assess_direct`](@ref).
- `output_age=2`: the newest output is two samples old when you forecast. Terms that need a newer one are refused.
- `weighting`, `blockrows` and `max_bytes` as in [`fit`](@ref).

`predict(m, d)` forecasts every sample of a recording, and [`forecast`](@ref) the next one after its end. `E` terms and inputs at lag zero are not possible.
"""
function fitdirect(
        spec::NARX, records, solver::Union{LeastSquares, FROLS} = LeastSquares();
        horizon, output_age = 0, weighting = :rows, preprocess = :none, blockrows = 0, max_bytes = 512 * 1024^2
    )
    ds, h = _records(records), _direct_horizon(horizon)
    shifted = _direct_spec(spec, first(ds), h; output_age)
    return _fit_direct(shifted, ds, solver, (; horizon = h, preprocess, blockrows, max_bytes), weighting)
end

function _fit_direct(spec, ds, solver, opts, weighting)
    data, s, ignored = _prepare(ds, opts.preprocess)
    model = try
        fit(spec, data, solver; weighting, blockrows = opts.blockrows, max_bytes = opts.max_bytes)
    catch err
        err isa EstimationError && !isempty(ignored) || rethrow()
        throw(EstimationError(err.reason, string(err.message, "; ", _ignored_note(ignored))))
    end
    # Tell every equation. Selection drops a term of such a channel without a trace.
    isempty(ignored) || foreach(eq -> push!(eq.warnings, :variation_ignored), model.equations)
    return DirectModel(model, opts.horizon, s)
end
function equation(m::DirectModel; sigdigits = nothing)
    s = m.scaling
    isnothing(s) && return equation(m.model; sigdigits)
    shown(x) = _shown(x, sigdigits)
    return string(
        "Standardized channels in training order (z = (x - center) / scale)\n",
        "outputs ", s.ynames, " center ", shown(s.ycenter), " scale ", shown(s.yscale), "\n",
        "inputs ", s.unames, " center ", shown(s.ucenter), " scale ", shown(s.uscale), "\n", equation(m.model; sigdigits)
    )
end
_physical(m::DirectModel) = isnothing(m.scaling) ? m.model : m.scaling

function _direct_step!(buf, m, y, u, k, limit)
    s = m.scaling
    isnothing(s) && return _step!(buf, m.model, y, u, nothing, k, limit, false)
    status = _step!(buf, m.model, y, u, nothing, k, Inf, false)
    status === :ok || return status
    for j in eachindex(buf)
        buf[j] = muladd(buf[j], s.yscale[j], s.ycenter[j])
        isfinite(buf[j]) || return :nonfinite
        abs(buf[j]) <= limit || return :limit_exceeded
    end
    return :ok
end
selectionpath(m::DirectModel, output = 1) = selectionpath(m.model, output)
_equations(m::Model) = m.equations
_equations(m::DirectModel) = m.model.equations
function Base.show(io::IO, m::DirectModel)
    print(io, m.horizon, "-step direct forecast\n", m.model)
    isnothing(m.scaling) && return
    _show_scaling(io, m.scaling)
    return print(io, "\n  equation(m) prints the centers and scales in full")
end
function _fixed_horizon(m, h)
    _direct_horizon(h) == m.horizon ||
        throw(ArgumentError("this equation was fitted for $(m.horizon) steps, refit for a different horizon"))
    return m.horizon
end
input_requirements(m::DirectModel; horizon = m.horizon) =
    input_requirements(m.model; horizon = _fixed_horizon(m, horizon))

function _direct_window(m::DirectModel{T}, d, lo, hi, limit) where {T}
    _checklayout(_physical(m), d)
    h = m.horizon
    m.warmup <= lo <= hi <= length(d) - h ||
        throw(ArgumentError("no eligible origins for this history and horizon"))
    _check_prediction_limit(limit)
    S = promote_type(T, eltype(d.y))
    y, u = _zsignals(m.scaling, convert(Matrix{S}, d.y), convert(Matrix{S}, d.u), _spacings(d))
    v = fill(S(NaN), size(y))
    buf = Vector{S}(undef, size(y, 1))
    failure = nothing
    for target in (lo + h):(hi + h)
        code = _direct_step!(buf, m, y, u, target, limit)
        if code !== :ok
            failure = (target, target, code)
            break
        end
        copyto!(view(v, :, target), buf)
    end
    return _prediction(
        d, v, lo + h - 1, h, copy(d.timestamps), copy(d.availability),
        failure, d.id; mode = :forecast, evidence = :record,
        leads = zeros(Int, length(d.unames)), last = hi + h
    )
end

function predict(
        m::DirectModel, d::Experiment; horizon = m.horizon,
        first_origin::Integer = m.warmup, limit::Real = Inf
    )
    h = _fixed_horizon(m, horizon)
    first_origin isa Bool && throw(ArgumentError("first_origin must be a sample index"))
    return _direct_window(m, d, Int(first_origin), length(d) - h, limit)
end

function _output_age(age)
    age isa Integer && !(age isa Bool) && 0 <= age < typemax(Int) ||
        throw(ArgumentError("output_age must be a nonnegative sample count"))
    return Int(age)
end

# Direct signal lags are relative to the target, not the forecast origin.
# Check every retained term, including nested callbacks, before evaluating any.
function _undelivered(t::Term, h, age)
    t.kind === :y && return t.lag - h < age
    for a in t.args
        _undelivered(a, h, age) && return true
    end
    return false
end

# Keep the element type visible to inference on mixed-precision and
# view-backed histories. Convert only the delivered window.
@inline function _direct_slice(::Type{T}, x, lo, hi) where {T}
    a = view(x, :, lo:hi)
    return eltype(x) === T ? a : Matrix{T}(a)
end

function _observed_step!(buf, m, scaling, y, u, spacings, k, limit)
    a, b = _zsignals(scaling, y, u, spacings)
    return _direct_step!(buf, m, a, b, k, limit)
end

function _direct_point(m::DirectModel{T}, y, u, spacings, o, limit, age) where {T}
    n = m.warmup
    n <= o <= size(u, 2) && age <= o && o - age <= size(y, 2) ||
        throw(ArgumentError("origin or output age outside the available history"))
    _check_prediction_limit(limit)
    target = Base.Checked.checked_add(o, m.horizon)
    # Empty windows carry no measurements, even if a caller used Float64[].
    narrow_y = age >= n || eltype(y) === Float32
    narrow_u = isempty(u) || nonmissingtype(eltype(u)) === Float32
    S = T === Float32 && narrow_y && narrow_u ? Float32 : Float64
    buf = Vector{S}(undef, size(y, 1))
    if age > 0 && any(_undelivered(t, m.horizon, age) for eq in m.model.equations for t in eq.terms)
        return Report(
            :forecast, (;
                values = fill!(buf, S(NaN)), origin = o, target, horizon = m.horizon,
                status = :unavailable, reason = :output_not_delivered,
            )
        )
    end
    if Missing <: eltype(u) && any(ismissing, view(u, :, (o - n + 1):o))
        return Report(
            :forecast, (;
                values = fill!(buf, S(NaN)), origin = o, target, horizon = m.horizon,
                status = :unavailable, reason = :unknown_input,
            )
        )
    end
    # Slice before conversion or scaling. Keep the two windows left-aligned.
    a = _direct_slice(S, y, o - n + 1, o - age)
    b = _direct_slice(S, u, o - n + 1, o)
    code = _observed_step!(buf, m, m.scaling, a, b, spacings, n + m.horizon, limit)
    code === :ok || fill!(buf, S(NaN))
    return Report(
        :forecast, (;
            values = buf, origin = o, target, horizon = m.horizon,
            status = code === :ok ? :ok : :diverged, reason = code,
        )
    )
end

"""
    forecast(m::DirectModel, d::Experiment; origin=length(d), output_age=0, limit=Inf)
    forecast(m::DirectModel, y, u; output_age=0, limit=Inf)

Forecast the single value that a direct model was fitted for, `m.horizon` samples after `origin`. No later input is needed.

Returns the fields `values`, `origin`, `target`, `horizon`, `status` and `reason`. Check that `status` is `:ok` before you use `values`, one for each output.

With `output_age=2` the last two outputs of the recording are treated as not yet arrived. If the equation needs them, `status` is `:unavailable`. The form with arrays takes the newest samples, one row for each channel. Give
only the outputs that have arrived, so `u` has `output_age` more columns than `y`.
"""
function forecast(
        m::DirectModel, d::Experiment; origin::Integer = length(d),
        horizon = m.horizon, limit::Real = Inf, output_age = 0
    )
    _fixed_horizon(m, horizon)
    origin isa Bool && throw(ArgumentError("origin must be a sample index"))
    _checklayout(_physical(m), d)
    return _direct_point(m, d.y, d.u, _spacings(d), Int(origin), limit, _output_age(output_age))
end

const _DirectSignal = Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}}
const _DirectInput = Union{AbstractVector{<:Union{Missing, Real}}, AbstractMatrix{<:Union{Missing, Real}}}
function forecast(
        m::DirectModel, y::_DirectSignal, u::Union{Nothing, _DirectInput};
        horizon = m.horizon, limit::Real = Inf, output_age = 0
    )
    _fixed_horizon(m, horizon)
    age = _output_age(output_age)
    a = y isa AbstractVector ? reshape(y, 1, :) : y
    n = Base.Checked.checked_add(size(a, 2), age)
    b = isnothing(u) ? similar(a, 0, n) : u isa AbstractVector ? reshape(u, 1, :) : u
    size(a, 1) == length(m.model.ynames) && size(b) == (length(m.model.unames), n) ||
        throw(DimensionMismatch("give every channel and align histories with output_age"))
    Base.require_one_based_indexing(a, b)
    n >= m.warmup || throw(ArgumentError("insufficient measured history"))
    start = n - m.warmup + 1
    all(_record_signal, view(a, :, start:(n - age))) &&
        all(x -> ismissing(x) || _record_signal(x), view(b, :, start:n)) ||
        throw(ArgumentError("numeric history must stay finite and preserve nonzero values on conversion"))
    return _direct_point(m, a, b, (_array_spacing(a), _array_spacing(b)), n, limit, age)
end

"""
    compare_direct(candidates::NamedTuple, records; horizon, output_age=0, margin=0, max_loss=Inf,
                   split=:grouped, groups=nothing, cutoffs=nothing, scales=nothing,
                   warmup=nothing, weighting=:rows, limit=Inf, preprocess=:none,
                   blockrows=0, max_bytes=512*1024^2)

Compare equations that forecast `horizon` steps ahead directly, as [`fitdirect`](@ref) fits them, on recordings that their fit has not seen. Name the candidates and put the simplest first:
`(line=NARX([...]), curve=(NARX([...]), FROLS(max_terms=3)))`. The first one that is good enough is chosen and fitted to all recordings.

# Keywords
- `margin`: how much worse than the best a simpler candidate may be. `max_loss`: the largest loss that you accept at all. Decide both before you look.
- `preprocess=:standardize` subtracts the mean of each channel and divides by its spread, with numbers from the training recordings of each fold only.
- `output_age`: how many samples old the newest output is when you forecast. Candidates that would need a newer one are refused.
- `split`, `groups`, `cutoffs`, `scales`, `warmup`, `weighting` and `limit` as in [`tune`](@ref), `blockrows` and `max_bytes` as in [`fit`](@ref).

# Result
- `chosen`: the name of the choice, or `nothing` if none qualified. `best`: the name with the smallest loss. `model`: the choice, fitted to all recordings.
- `summary`: a table with `name`, `horizon`, `loss`, `failed_folds`, `acceptable`, `tied`, `selected` and `numerical_failure_folds`.
- `history`: for each candidate its `folds`, `frequency`, `trajectory_warnings` and `estimator_warnings`, as in [`tune`](@ref).
- `refit_warnings`, `refit_stops` and `refit_failure` of the last fit.
- The settings: `horizon`, `warmup`, `margin`, `max_loss`, `tolerance` (the larger of `margin` and `tie_tolerance`), `scales`, `weighting`, `split`, `limit`, `preprocess` and `output_age`.

The loss of the winner is too good, because it won. [`assess_direct`](@ref) adds a test on recordings that take no part. It uses `preprocess=:standardize` by default, while this
function and [`fitdirect`](@ref) use `preprocess=:none`.
"""
function compare_direct(candidates::NamedTuple, records; kwargs...)
    _check_keywords(
        :compare_direct, (
            :horizon, :output_age, :margin, :max_loss, :split, :groups, :cutoffs, :scales,
            :warmup, :weighting, :limit, :preprocess, :blockrows, :max_bytes,
        ), kwargs,
        "Options of an estimator go to it, as in (spec, LeastSquares(ridge=0.1))."
    )
    return Report(:compare_direct, _compare_direct(candidates, records, nothing; kwargs...))
end

function _compare_direct(
        candidates::NamedTuple, records, fold_counts; horizon, output_age = 0, margin::Real = 0,
        max_loss::Real = Inf, split::Symbol = :grouped, groups = nothing,
        cutoffs = nothing, scales = nothing, warmup = nothing,
        weighting::Symbol = :rows, limit::Real = Inf, preprocess = :none,
        blockrows = 0, max_bytes = 512 * 1024^2
    )
    isempty(candidates) && throw(ArgumentError("provide at least one named candidate"))
    !(margin isa Bool) && isfinite(Float64(margin)) && margin >= 0 || throw(ArgumentError("invalid margin"))
    !(max_loss isa Bool) && max_loss >= 0 || throw(ArgumentError("max_loss must be numeric and nonnegative"))
    ds, h = _records(records), _direct_horizon(horizon)
    names = keys(candidates)
    options = map(values(candidates)) do c
        pair = c isa NARX ? (c, LeastSquares()) : c
        pair isa Tuple{NARX, Union{LeastSquares, FROLS}} ||
            throw(ArgumentError("expected a NARX or (NARX, LeastSquares/FROLS) pair"))
        (_direct_spec(pair[1], first(ds), h; output_age), pair[2])
    end
    guard = if !isnothing(warmup)
        warmup isa Integer && !(warmup isa Bool) && 1 <= warmup <= minimum(length, ds) - h ||
            throw(ArgumentError("invalid common history"))
        Int(warmup) + h - 1
    end
    # A lag-h predictor for target k reads through k-h. Shifting the terms
    # gives exactly those training and validation rows in the existing tuner.
    if split === :chronological && output_age > 0
        # The cutoff is the last training label. The first validation
        # origin must be late enough for that label to have arrived.
        history = isnothing(guard) ? maximum(x -> first(x).warmup, options) : guard
        output_age <= history - h + 1 ||
            throw(ArgumentError("last training label unavailable at first validation origin, specify warmup >= output_age or revise the split"))
    end
    opts = (; horizon = h, preprocess, blockrows, max_bytes, fold_counts)
    cv = _tune(
        options, ds, opts; objective = :prediction, split, groups, cutoffs, scales,
        warmup = guard, weighting, limit
    )
    losses = [x.loss for x in cv.history]
    minimum_loss = minimum(losses)
    tolerance = isnothing(cv.best) ? Float64(margin) : max(Float64(margin), cv.tie_tolerance)
    acceptable = [isfinite(x) && x <= max_loss for x in losses]
    choice = findfirst(i -> acceptable[i] && losses[i] - minimum_loss <= tolerance, eachindex(losses))
    best = isnothing(cv.best) ? nothing : names[cv.best]
    chosen = isnothing(choice) ? nothing : names[choice]
    summary = Table(
        :candidates, [
            (;
                name = names[i], horizon = h, loss = losses[i],
                failed_folds = count(f -> !isfinite(f.loss), cv.history[i].folds),
                acceptable = acceptable[i], tied = i in cv.ties, selected = i == choice,
                numerical_failure_folds = count(f -> :numerical_failure in f.warnings, cv.history[i].folds),
            )
                for i in eachindex(losses)
        ]
    )
    refit_failure = nothing
    model = if !isnothing(choice)
        spec, solver = cv.history[choice].candidate
        try
            _fit_direct(spec, ds, solver, opts, weighting)
        catch err
            # A design over the memory limit must stop calibrate_runs and
            # selection_stability, which would count it as a rejected fit.
            err isa EstimationError || rethrow()
            refit_failure = err
            nothing
        end
    end
    history = NamedTuple{names}(
        Tuple(
            (;
                folds = x.folds, frequency = x.frequency,
                trajectory_warnings = x.trajectory_warnings,
                estimator_warnings = x.estimator_warnings,
            ) for x in cv.history
        )
    )
    refit_stops = isnothing(model) ? Symbol[] : _equation_stops(model.model.equations)
    refit_warnings = _stop_warnings(refit_stops)
    isnothing(model) || (refit_warnings = union(refit_warnings, _rank_warnings(model.model.equations)))
    return (;
        best, chosen, model, refit_failure, summary, history, horizon = h, warmup = cv.warmup - h + 1,
        margin, max_loss, tolerance, tie_tolerance = cv.tie_tolerance,
        scales = cv.scales, weighting, split, limit, preprocess, refit_stops, refit_warnings,
        output_age = Int(output_age),
    )
end
