# What the models share whose output follows from the inputs alone. They never read a measured output, so a prediction for any
# number of steps ahead and a free run give the same numbers. Such a model has the fields `warmup`, `Ts`, `ynames`, `unames`,
# `yunits`, `uunits`, `availability` and `urange`, the smallest and largest value of each input in the fit, and three methods:
#
#     _input_lags(m)            the lags that it reads, one list for each input
#     _response(m, u, samples)  its output at these samples, one row for each output
#     _equations(m)             one object for each output with its `warnings`

"""
    NonlinearIdentification.InputModel

A model whose output follows from its inputs alone, such as a [`VolterraModel`](@ref). It needs no measured output to start, only the inputs of its first `warmup` samples. [`predict`](@ref) for any number of
steps ahead and [`simulate`](@ref) therefore give the same numbers.
"""
abstract type InputModel end
const _AnyModel = Union{Model, DirectModel, InputModel}
Base.broadcastable(m::InputModel) = Ref(m)

# Outside the range of the fit nothing is known. A tenth of the range is normal for a new recording of the same kind.
function _leaves_range(m, u, samples)
    lags = _input_lags(m)
    return any(eachindex(lags)) do i
        lo, hi = m.urange[i]
        slack = (hi - lo) / 10
        window = max(1, first(samples) - last(lags[i])):(last(samples) - first(lags[i]))
        any(x -> x < lo - slack || x > hi + slack, view(u, i, window))
    end
end

# Write the response at these samples into `v`, up to the first number that is no use. Return the failure, if any, and
# whether the inputs left the range of the fit.
function _fill_response!(v, m, u, samples, limit)
    y = _response(m, u, samples)
    bad = findfirst(c -> !all(x -> isfinite(x) && abs(x) <= limit, c), eachcol(y))
    good = isnothing(bad) ? length(samples) : bad - 1
    copyto!(view(v, :, samples[1:good]), view(y, :, 1:good))
    failure = isnothing(bad) ? nothing :
        (samples[bad], samples[bad], all(isfinite, view(y, :, bad)) ? :limit_exceeded : :nonfinite)
    return failure, _leaves_range(m, u, samples)
end
function _input_prediction(m, v, n0, horizon, times, availability, (failure, outside), id; kwargs...)
    p = _prediction(m, v, n0, horizon, times, availability, failure, id; kwargs...)
    outside && push!(p.warnings, :outside_range)
    return p
end

function predict(
        m::InputModel, d::Experiment; horizon::Integer = 1, limit::Real = Inf,
        plan::Union{Nothing, InputPlan} = nothing, first_origin::Integer = m.warmup
    )
    _checklayout(m, d)
    h = _direct_horizon(horizon)
    h <= length(d) - m.warmup || throw(ArgumentError("a horizon of $h leaves no eligible rows" * _short_hint([d], m.warmup + h)))
    _check_prediction_limit(limit)
    !(first_origin isa Bool) && m.warmup <= first_origin <= length(d) - h || throw(ArgumentError("first origin outside the eligible range"))
    isnothing(plan) || return _plan_predict(m, d, plan, h, Int(first_origin), limit)
    first_origin == m.warmup || throw(ArgumentError("first_origin applies only with an input plan"))
    return _replay_window(m, d, h, m.warmup, length(d) - h, limit)
end

# All targets at once, with the inputs of the recording.
function _replay_window(m::InputModel, d, h, first_origin, last_origin, limit)
    v = fill(NaN, size(d.y))
    result = _fill_response!(v, m, d.u, (first_origin + h):(last_origin + h), limit)
    return _input_prediction(
        m, v, first_origin + h - 1, h, copy(d.timestamps), d.availability, result, d.id;
        evidence = :record, leads = _input_leads(m, h), last = last_origin + h
    )
end

# One target after the other, since every start of a forecast can have a plan of its own.
function _plan_predict(m::InputModel, d, plan::InputPlan, h, first_origin, limit; last_origin = length(d) - h)
    _check_plan(plan, d)
    need, v, u = _input_leads(m, h), fill(NaN, size(d.y)), Matrix{Float64}(d.u)
    failure, outside, lateness = nothing, false, 0.0
    for o in first_origin:last_origin
        lateness = max(lateness, _load_plan!(u, plan, d, need, o, h))
        failure, left = _fill_response!(v, m, u, (o + h):(o + h), limit)
        outside |= left
        isnothing(failure) || break
        # At the next start the input of its own sample has been measured.
        o < last_origin && copyto!(view(u, :, o + 1), view(d.u, :, o + 1))
    end
    return _input_prediction(
        m, v, first_origin + h - 1, h, copy(d.timestamps), plan.source, (failure, outside), d.id;
        mode = :forecast, evidence = :plan, leads = need, last = last_origin + h,
        clock_tolerance = plan.clock_tolerance, lateness
    )
end

simulate(m::InputModel, d::Experiment; start::Integer = m.warmup, kwargs...) =
    _simulate(m, d.u, prefix(d, start), :record; kwargs...)
simulate(m::InputModel, u; history = nothing, kwargs...) = _simulate(m, u, history, isnothing(history) ? :none : :history; kwargs...)
function _simulate(m::InputModel, given, history, evidence; limit::Real = Inf, noise = nothing)
    _check_prediction_limit(limit)
    u = Matrix{Float64}(_sim_input(m, given))
    n = size(u, 2)
    # No measured output is needed. A history gives the names, the clock and the sample at which the run starts.
    n0 = isnothing(history) ? m.warmup : _sim_prefix(m, history, n)
    n0 < n || throw(ArgumentError("the model reads $(m.warmup) samples of the inputs before its first output, so give more than that"))
    t0, observed = isnothing(history) ? (0.0, nothing) : (history.t0, history.timestamps)
    v = fill(NaN, length(m.ynames), n)
    result = _fill_response!(v, m, u, (n0 + 1):n, limit)
    isnothing(noise) || (v[:, (n0 + 1):n] .+= _sensor_noise(noise, (length(m.ynames), n - n0)))
    return _input_prediction(
        m, v, n0, nothing, _path_timestamps(t0, m.Ts, observed, n, Inf),
        isnothing(history) ? fill(:unknown, length(m.unames)) : history.availability, result,
        isnothing(history) ? nothing : history.id;
        evidence, leads = _input_leads(m, n - n0), supplied_innovations = !isnothing(noise)
    )
end
function _sensor_noise(noise, shape)
    z = _record_matrix(noise)
    size(z) == shape || throw(DimensionMismatch("supply noise only for the samples after the start"))
    all(x -> x isa Real && isfinite(x), z) || throw(ArgumentError("nonfinite noise"))
    return z
end

function forecast(m::InputModel, d::Experiment, plan::Union{Nothing, InputPlan} = nothing; horizon::Integer, limit::Real = Inf)
    _checklayout(m, d)
    h, n = _direct_horizon(horizon), length(d)
    n >= m.warmup || throw(ArgumentError("observed record is shorter than the model warm-up"))
    _check_prediction_limit(limit)
    need = _input_leads(m, h)
    isnothing(plan) ? _check_known_inputs(m, need, h) : _check_plan(plan, d)
    u = [Matrix{Float64}(d.u) fill(NaN, size(d.u, 1), h)]
    lateness = isnothing(plan) ? 0.0 : _load_plan!(u, plan, d, need, n, h)
    v = fill(NaN, size(d.y, 1), n + h)
    result = _fill_response!(v, m, u, (n + 1):(n + h), limit)
    return _input_prediction(
        m, v, n, nothing, _path_timestamps(first(d.timestamps), d.Ts, d.timestamps, n + h, d.atol),
        isnothing(plan) ? d.availability : plan.source, result, d.id;
        mode = :forecast, evidence = isnothing(plan) ? :record : :plan, leads = need,
        clock_tolerance = isnothing(plan) ? 0.0 : plan.clock_tolerance, lateness
    )
end

input_requirements(m::InputModel; horizon::Integer = 1) = _input_needs(m, horizon)

"""
    innovations(model::InputModel, d)

Measured output minus the output of a model that reads only the inputs. The first `model.warmup` samples are zero.
"""
function innovations(m::InputModel, d::Experiment)
    p = predict(m, d)
    e = d.y .- p.values
    e[:, 1:p.initialization] .= 0
    return e
end

# --- What such a model cannot do ---

_no_equation(what) = throw(ArgumentError("$what needs an equation with coefficients, and this model has none. Fit a NARX for that"))
equation(m::InputModel; kwargs...) = _no_equation("equation")
selectionpath(m::InputModel, output = 1) = _no_equation("selectionpath")
refine(m::InputModel, records; kwargs...) = _no_equation("refine")
innovation_check(m::InputModel, d::Experiment; kwargs...) = _no_equation("innovation_check")
ensemble(m::InputModel, args...; kwargs...) = throw(
    ArgumentError("the errors of this model never act on later outputs, so an ensemble shows nothing new. Draw the noise yourself and pass it as simulate(model, d; noise)")
)
