const _ScoreRow = @NamedTuple{
    model::String, record::String, output::String, unit::String,
    evaluation::Symbol, horizon::Union{Missing, Int}, mode::Symbol, evidence::Symbol,
    availability::Vector{Symbol}, input_leads::Vector{Int}, first_target::Int,
    last_target::Int, n::Int, nfinite::Int, excluded::Int, rmse::Float64, mae::Float64,
    bias::Float64, p95::Float64, fit::Union{Missing, Float64}, status::Symbol,
    first_invalid::Union{Nothing, Int}, failed_step::Union{Nothing, Int}, warnings::Vector{Symbol},
    clock_tolerance::Float64, lateness::Float64,
}

_as_model(x) = x isa Report ? _predicting_model(x) : x
_named_models(m::Union{Model, DirectModel, Report}) = Any["model" => _as_model(m)]
_named_models(p::Pair) = Any[first(p) => _as_model(last(p))]
_named_models(models::NamedTuple) = Any[String(k) => _as_model(v) for (k, v) in pairs(models)]
_named_models(models) = Any[x isa Pair ? first(x) => _as_model(last(x)) : "model-$i" => _as_model(x) for (i, x) in enumerate(models)]

"""
    scorecard(models, records; horizons=nothing, align=:targets, simulation=nothing, plans=nothing, limit=Inf)

Score models on recordings, one step ahead, several steps ahead and in a free run, and return a table. Give one model, several with names, `(; line, curve)` or `["line" => m1]`, or a result
that holds a model.

# Keywords
- `horizons=[1, 5]`: steps ahead. `simulation=false` leaves out the free run.
- `align=:targets` scores every row on the same samples. `align=:origins` starts every forecast at the same samples instead, without a free run.
- `plans`: one [`InputPlan`](@ref) for each recording. This adds rows in which the later inputs come from the plan.
- `limit`: as in [`predict`](@ref).

# Columns
- What was scored: `model`, `record`, `output`, `unit`, `evaluation` (`:prediction`, `:simulation` or `:direct`) and `horizon`.
- The errors `rmse`, `mae`, `bias`, `p95` and `fit`, as in [`metrics`](@ref).
- The samples: `n` were scored, from `first_target` to `last_target`, `excluded` were not.
- Where the later inputs came from: `mode`, `evidence`, `availability` and `input_leads`, as in [`Prediction`](@ref). For plans `clock_tolerance` and `lateness`.
- Trouble: `status`, `first_invalid`, `failed_step`, `nfinite` and `warnings`. A path that broke off has infinite errors.

Compare two rows only if they agree in record, output, samples and later inputs. Scores on recordings that were used for the fit are too good, and the table cannot know that.
"""
function scorecard(
        models, records; horizons = nothing, align::Symbol = :targets,
        simulation::Union{Bool, Nothing} = nothing, plans = nothing, limit::Real = Inf
    )
    align in (:targets, :origins) || throw(ArgumentError("align must be :targets or :origins"))
    named = _named_models(models)
    !isempty(named) && all(p -> last(p) isa Union{Model, DirectModel}, named) ||
        throw(
        ArgumentError(
            "expected one or more fitted models" *
                (_holds_model(models) || any(p -> _holds_model(last(p)), named) ? ", pass result.model" : "")
        )
    )
    direct = unique([m.horizon for (_, m) in named if m isa DirectModel])
    all_direct = all(p -> last(p) isa DirectModel, named)
    if isnothing(horizons)
        horizons = isempty(direct) ? (1,) : sort(direct)
    end
    isnothing(simulation) && (simulation = align === :targets && isempty(direct))
    simulation && !isempty(direct) && throw(ArgumentError("direct equations cannot simulate"))
    all_direct && !isnothing(plans) && throw(ArgumentError("direct equations need no input plans"))
    align === :origins && simulation &&
        throw(ArgumentError("a free simulation has a single origin, use align=:targets"))
    # Check each original value before collection can turn a Boolean into an Int.
    requested = horizons isa Integer ? (horizons,) : horizons
    hs = Int[_direct_horizon(h) for h in requested]
    !isempty(hs) && allunique(hs) ||
        throw(ArgumentError("horizons must be distinct positive integers"))
    issubset(direct, hs) && (!all_direct || issubset(hs, direct)) ||
        throw(ArgumentError("requested horizons do not match the direct models"))
    names = [string(first(p)) for p in named]
    allunique(names) || throw(ArgumentError("model names must be distinct"))
    _check_prediction_limit(limit)
    ds, table = _records(records), _plan_table(plans)
    w, far = maximum(p -> last(p).warmup, named), maximum(hs)
    for d in ds
        length(d) - w >= far ||
            throw(
            ArgumentError(
                "record $(d.id) needs at least $(big(w) + far) samples for the common window" *
                    _orientation_hint((d,))
            )
        )
    end
    rows = _ScoreRow[]
    function add!(name, m, d, p, evaluation, h, start, stop)
        for (j, s) in enumerate(metrics(p, d; start, stop))
            push!(
                rows, _ScoreRow(
                    (
                        name, d.id, d.ynames[j], d.yunits[j], evaluation, h,
                        p.mode, p.evidence, copy(p.availability), copy(p.input_leads), start, stop,
                        s.n, s.nfinite, length(d) - s.n, s.rmse, s.mae, s.bias, s.p95, s.fit,
                        p.status, p.first_invalid, p.failed_step, union(p.warnings, _equations(m)[j].warnings),
                        p.clock_tolerance, p.lateness,
                    )
                )
            )
        end
        return
    end
    for (name, pair) in zip(names, named), d in ds
        m = last(pair)
        if m isa DirectModel
            h = m.horizon
            start, stop = align === :targets ? (w + far, length(d)) : (w + h, length(d) - far + h)
            p = _direct_window(m, d, start - h, stop - h, limit)
            add!(name, m, d, p, :direct, h, start, stop)
            continue
        end
        _checklayout(m, d)
        for h in hs
            start, stop = align === :targets ? (w + far, length(d)) : (w + h, length(d) - far + h)
            # Evaluate the scored origins only. A failure elsewhere is not theirs,
            # and a plan needs no issue for other origins.
            add!(name, m, d, _replay_window(m, d, h, start - h, stop - h, limit), :prediction, h, start, stop)
            isnothing(table) && continue
            p = _plan_predict(m, d, _plan_for(table, d.id), h, start - h, limit; last_origin = stop - h)
            add!(name, m, d, p, :prediction, h, start, stop)
        end
        simulation && add!(
            name, m, d, simulate(m, d.u; history = prefix(d, w), limit),
            :simulation, missing, w + far, length(d)
        )
    end
    return Table(:scores, rows)
end
