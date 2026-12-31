const _ScoreRow = @NamedTuple{model::String, trial::String, output::String, unit::String,
    evaluation::Symbol, horizon::Union{Missing,Int}, mode::Symbol, evidence::Symbol,
    availability::Vector{Symbol}, input_leads::Vector{Int}, first_target::Int,
    last_target::Int, n::Int, nfinite::Int, excluded::Int, rmse::Float64, mae::Float64,
    bias::Float64, p95::Float64, fit::Union{Missing,Float64}, status::Symbol,
    first_invalid::Union{Nothing,Int}, failed_step::Union{Nothing,Int}, warnings::Vector{Symbol},
    clock_tolerance::Float64, lateness::Float64}

_as_model(x) = x isa Report ? _fitted_model(x) : x
_named_models(m::Union{Model,DirectModel,Report}) = Any["model" => _as_model(m)]
_named_models(p::Pair) = Any[first(p) => _as_model(last(p))]
_named_models(models::NamedTuple) = Any[String(k) => _as_model(v) for (k, v) in pairs(models)]
_named_models(models) = Any[x isa Pair ? first(x) => _as_model(last(x)) : "model-$i" => _as_model(x) for (i, x) in enumerate(models)]

"""
    scorecard(models, trials; horizons=nothing, align=:targets,
              simulation=nothing, plans=nothing, limit=Inf)

Score each model on each trial and return one named row per evaluation and
output. Each row has the fields `model`, `trial`, `output`, `unit`,
`evaluation`, `horizon`, `mode`, `evidence`, `availability`, `input_leads`,
`first_target`, `last_target`, `n`, `nfinite`, `excluded`, `rmse`, `mae`,
`bias`, `p95`, `fit`, `status`, `first_invalid`, `failed_step`, `warnings`,
`clock_tolerance` and `lateness`. The errors follow [`metrics`](@ref) and the
input information follows [`Prediction`](@ref). `n` counts the scored targets
from `first_target` to `last_target` and `excluded` the other samples of the trial. The rows form a Tables.jl-compatible vector. Pass one model, a
collection of models, or pairs such as `"linear" => m1`. A table package shows
the rows as a table. Without one, print the columns you need:
```julia
[(r.model, r.trial, r.evaluation, r.horizon, round(r.rmse; sigdigits=3), r.status) for r in rows]
```

A [`DirectModel`](@ref) contributes a single forecast row per output at its
fitted horizon, without consuming any plans. When direct models are present,
the default horizons are their fitted horizons and simulation is disabled.
`horizons=3` scores three steps ahead alone. Write `1:3` for all up to three.
Every requested horizon must have a model and every direct model must be
included. Otherwise the default is one step, with simulation for target
alignment. Recursive rows that read later recorded inputs are conditional
replays, even when they share targets with direct forecasts.

With `align=:targets` every row of a trial covers the same target samples,
including a free `simulation` started from the common warm-up. With
`align=:origins` every horizon starts from the same forecast origins, so the
targets shift with the horizon and simulation is unavailable. The common
warm-up is the largest one among the models.

Rows with `mode=:replay` use the recorded inputs. Supplying `plans`, one
[`InputPlan`](@ref) per trial, adds rows with `mode=:forecast`. A plan needs to
cover the scored origins only. Each row gives the plan's `clock_tolerance`
and largest accepted `lateness` in seconds, both zero for rows without a plan.
Compare errors only between rows that agree in trial, output, targets and input information.

A path that fails within its targets keeps its row with infinite errors, its `status`, the first
invalid target and the number `nfinite` of targets before the failure. No
average over trials is taken. `warnings` joins those of the prediction with
those of the fitted equation, such as `:rank_deficient`.

Scores on records used for fitting or selection are optimistic and carry no
warning, since a model does not store which records it has seen. Report the
error on records not used for either. On pure noise a 13-term model fitted to
four runs of 24 samples showed an RMSE 16% lower there than on fresh runs.

Evidence: **synthetic evidence**. Pure noise only, from `benchmarks/selection_optimism.jl`.
"""
function scorecard(models, trials; horizons=nothing, align::Symbol=:targets,
                   simulation::Union{Bool,Nothing}=nothing, plans=nothing, limit::Real=Inf)
    align in (:targets, :origins) || throw(ArgumentError("align must be :targets or :origins"))
    named = _named_models(models)
    !isempty(named) && all(p -> last(p) isa Union{Model,DirectModel}, named) ||
        throw(ArgumentError("expected one or more fitted models" *
            (_holds_model(models) || any(p -> _holds_model(last(p)), named) ? ", pass result.model" : "")))
    direct = unique([m.horizon for (_,m) in named if m isa DirectModel])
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
    issubset(direct,hs) && (!all_direct || issubset(hs,direct)) ||
        throw(ArgumentError("requested horizons do not match the direct models"))
    names = [string(first(p)) for p in named]
    allunique(names) || throw(ArgumentError("model names must be distinct"))
    _check_prediction_limit(limit)
    records, table = _records(trials), _plan_table(plans)
    w, far = maximum(p -> last(p).warmup, named), maximum(hs)
    for d in records
        length(d) - w >= far ||
            throw(ArgumentError("trial $(d.id) needs at least $(big(w)+far) samples for the common window" *
                                _orientation_hint((d,))))
    end
    rows = _ScoreRow[]
    function add!(name, m, d, p, evaluation, h, start, stop)
        for (j, s) in enumerate(metrics(p, d; start, stop))
            push!(rows, _ScoreRow((name, d.id, d.ynames[j], d.yunits[j], evaluation, h,
                p.mode, p.evidence, copy(p.availability), copy(p.input_leads), start, stop,
                s.n, s.nfinite, length(d)-s.n, s.rmse, s.mae, s.bias, s.p95, s.fit,
                p.status, p.first_invalid, p.failed_step, union(p.warnings,_equations(m)[j].warnings),
                p.clock_tolerance, p.lateness)))
        end
    end
    for (name, pair) in zip(names, named), d in records
        m = last(pair)
        if m isa DirectModel
            h = m.horizon
            start, stop = align === :targets ? (w+far, length(d)) : (w+h, length(d)-far+h)
            p = _direct_window(m,d,start-h,stop-h,limit)
            add!(name,m,d,p,:direct,h,start,stop)
            continue
        end
        _checklayout(m, d)
        for h in hs
            start, stop = align === :targets ? (w+far, length(d)) : (w+h, length(d)-far+h)
            # Evaluate the scored origins only. A failure elsewhere is not theirs,
            # and a plan needs no issue for other origins.
            add!(name, m, d, _replay_window(m, d, h, start-h, stop-h, limit), :prediction, h, start, stop)
            isnothing(table) && continue
            p = _plan_predict(m, d, _plan_for(table, d.id), h, start-h, limit; last_origin=stop-h)
            add!(name, m, d, p, :prediction, h, start, stop)
        end
        simulation && add!(name, m, d, simulate(m, d.u; history=prefix(d, w), limit),
                           :simulation, missing, w+far, length(d))
    end
    Table(:scores, rows)
end
