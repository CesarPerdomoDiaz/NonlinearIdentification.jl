# How results stand in for their model and what the console shows of them. No numbers are computed here.

# --- A report in place of its model ---

function _fitted_model(r::Report)
    haskey(r, :model) || throw(ArgumentError("this result holds no fitted model"))
    isnothing(r.model) && throw(ArgumentError(_choice_hint(r)))
    get(r, :converged, true) ||
        throw(ArgumentError("the fit did not converge ($(r.reason)). Pass result.model to use its last model anyway"))
    return r.model
end
_fitted_model(m::_AnyModel) = m
# One-step errors enter the next prediction through the noise terms. A free run sets them to zero and is safe.
function _predicting_model(r::Report)
    m = _fitted_model(r)
    any(list -> :possible_noninvertibility in get(r, list, ()), (:warnings, :refit_warnings)) &&
        @warn "The noise terms of this model may let errors grow without limit (:possible_noninvertibility). Predict with the other terms alone, or check the result on several recordings."
    return m
end

predict(r::Report, args...; kwargs...) = predict(_predicting_model(r), args...; kwargs...)
simulate(r::Report, args...; kwargs...) = simulate(_fitted_model(r), args...; kwargs...)
forecast(r::Report, args...; kwargs...) = forecast(_predicting_model(r), args...; kwargs...)
ensemble(r::Report, args...; kwargs...) = ensemble(_fitted_model(r), args...; kwargs...)
innovations(r::Report, args...; kwargs...) = innovations(_fitted_model(r), args...; kwargs...)
innovation_check(r::Report, args...; kwargs...) = innovation_check(_fitted_model(r), args...; kwargs...)
input_requirements(r::Report; kwargs...) = input_requirements(_fitted_model(r); kwargs...)
equation(r::Report; kwargs...) = equation(_fitted_model(r); kwargs...)
selectionpath(r::Report, args...) = selectionpath(_fitted_model(r), args...)
save_model(path, r::Report) = save_model(path, _fitted_model(r))
refine(r::Report, records; kwargs...) = refine(_fitted_model(r), records; kwargs...)
model_loss(r::Report, records; kwargs...) = model_loss(_fitted_model(r), records; kwargs...)
cadence_report(r::Report, records; kwargs...) = cadence_report(_fitted_model(r), records; kwargs...)

# --- The names that Julia's statistics packages share ---

_one_equation(m::Model) = length(m.equations) == 1 ? only(m.equations) :
    throw(ArgumentError("the model has $(length(m.equations)) outputs. Read model.equations[1].coefficients and so on"))
_one_equation(m::DirectModel) = _one_equation(m.model)

"""
    coef(model)
    coef(report)

The coefficients of a model with one output, in the order of [`coefnames`](@ref). For several
outputs read `model.equations[j].coefficients`. If a direct model was fitted with `preprocess=:standardize`, they belong to channels with their mean subtracted and divided by their spread.
"""
coef(m::Union{Model, DirectModel}) = copy(_one_equation(m).coefficients)
coef(r::Report) = haskey(r, :model) ? coef(_fitted_model(r)) : copy(r.coefficients)

_term_names(terms, layout) = [_format(t, layout.ynames, layout.unames) for t in terms]
"""
    coefnames(model)

The terms that belong to [`coef`](@ref) as text, such as `"speed[k-1]"`.
"""
coefnames(m::Model) = _term_names(_one_equation(m).terms, m)
coefnames(m::DirectModel) = coefnames(m.model)
coefnames(r::Report) = haskey(r, :model) ? coefnames(_fitted_model(r)) : copy(r.names)

"""
    stderror(report)

The standard errors that belong to [`coef`](@ref), from a [`fit`](@ref) with [`ELS`](@ref),
[`ols_uncertainty`](@ref) or [`hac_uncertainty`](@ref).
"""
stderror(r::Report) = haskey(r, :stderr) ? copy(r.stderr) :
    throw(ArgumentError("this result has no standard errors. Use ELS, ols_uncertainty or hac_uncertainty"))

"""
    vcov(report)

The covariance matrix behind [`stderror`](@ref).
"""
vcov(r::Report) = haskey(r, :covariance) ? copy(r.covariance) :
    throw(ArgumentError("this result has no covariance. Use ELS, ols_uncertainty or hac_uncertainty"))

# --- What the console shows ---

_cell(x::AbstractString) = String(x)
_cell(x::Bool) = x ? "yes" : "no"
_cell(x::Integer) = string(x)
function _cell(x::AbstractFloat)
    v = isfinite(x) ? round(x; sigdigits = 4) : x
    return isinteger(v) && abs(v) < 1.0e6 ? string(Int(v)) : string(v)
end
_cell(::Union{Nothing, Missing}) = "-"
_cell(x::AbstractVector) = isempty(x) ? "" : join(_cell.(x), ", ")
_cell(x) = string(x)

# Numbers end on the right, words begin on the left.
function _print_table(io::IO, header, columns; indent = "  ")
    n = length(first(columns))
    height = get(io, :limit, false) ? max(8, first(displaysize(io)) - 12) : n
    shown = n <= height ? n : height - 1
    text = [_cell.(c[1:shown]) for c in columns]
    right = [all(x -> x isa Union{Real, Missing, Nothing}, c) for c in columns]
    widths = [maximum(textwidth, [h; t]) for (h, t) in zip(header, text)]
    line(cells) = rstrip(join((right[j] ? lpad(c, widths[j]) : rpad(c, widths[j]) for (j, c) in enumerate(cells)), "  "))
    printstyled(io, "\n", indent, line(header); bold = true)
    for i in 1:shown
        print(io, "\n", indent, line([t[i] for t in text]))
    end
    shown < n && print(io, "\n", indent, "and ", n - shown, " more")
    return nothing
end
_print_table(io::IO, columns::Pair...; kwargs...) = _print_table(io, first.(columns), last.(columns); kwargs...)

# Break a long equation before a sign.
function _print_equation(io::IO, text::AbstractString; indent = "  ")
    width = max(60, last(displaysize(io))) - length(indent)
    for line in split(text, '\n')
        print(io, "\n", indent)
        used = 0
        for (i, part) in enumerate(split(line, r"(?= [+-] )"))
            if i > 1 && used + textwidth(part) > width
                print(io, "\n", indent, "   ")
                used = 3
            end
            print(io, part)
            used += textwidth(part)
        end
    end
    return
end
_print_warnings(io::IO, list) = isempty(list) || print(io, "\n  warnings: ", join(list, ", "))
function _print_fields(io::IO, names)
    get(io, :compact, false) && return
    width = max(60, last(displaysize(io)))
    line = "  fields: "
    for (i, name) in enumerate(names)
        word = i == length(names) ? string(name) : "$name, "
        if textwidth(line) + textwidth(rstrip(word)) > width
            print(io, "\n", rstrip(line))
            line = "    "
        end
        line *= word
    end
    return print(io, "\n", line)
end

function _equation_notes(io::IO, m::Model)
    any(_is_zunit, m.yunits) && print(io, "\n  in standardized channels, z = (x - center) / scale")
    for (name, eq) in zip(m.ynames, m.equations)
        isempty(eq.warnings) && continue
        r, p = eq.rank_range, length(eq.terms)
        # Selection marks a rejected candidate. The kept terms have one rank.
        note = eq.rank < 0 ? "" :
            length(r) > 1 ? " (rank $(first(r)) to $(last(r)) of $p)" :
            eq.rank < p ? " (rank $(eq.rank) of $p)" :
            :rank_ambiguous in eq.warnings ? " (a rejected candidate was within rounding of dependence)" : ""
        print(io, "\n  ", name, " warnings: ", join(eq.warnings, ", "), note)
    end
    return
end
_terms_in(m) = _count(sum(eq -> length(eq.terms), m.equations), "term")
function Base.show(io::IO, ::MIME"text/plain", m::Model)
    print(io, "Model with ", _terms_in(m), ", sampled every ", m.Ts, " s (coefficients rounded)")
    _print_equation(io, equation(m; sigdigits = 4))
    return _equation_notes(io, m)
end
function Base.show(io::IO, ::MIME"text/plain", m::DirectModel)
    print(io, "Model for ", _count(m.horizon, "step"), " ahead with ", _terms_in(m.model), ", sampled every ", m.model.Ts, " s (coefficients rounded)")
    _print_equation(io, equation(m.model; sigdigits = 4))
    _equation_notes(io, m.model)
    return isnothing(m.scaling) || _show_scaling(io, m.scaling)
end

Base.show(io::IO, r::Report{K}) where {K} = print(io, "Report(", K, ": ", join(keys(r), ", "), ")")
function Base.show(io::IO, ::MIME"text/plain", r::Report)
    _summary(io, r)
    return _print_fields(io, keys(r))
end
Base.show(io::IO, ::MIME"text/plain", t::Table) = _summary(io, t)
Base.show(io::IO, t::Table) = show(io, t.rows)

_summary(io::IO, r::Report{K}) where {K} = print(io, "Result of ", K)

_known(x) = isfinite(x) ? x : missing
function _summary(io::IO, r::Report{:ELS})
    if r.converged
        print(io, "Fit with noise terms, converged after ", _count(length(r.trace), "pass", "passes"))
    else
        print(io, "Fit with noise terms, NOT converged: ", r.reason)
    end
    _print_equation(io, equation(r.model; sigdigits = 4))
    r.converged && _print_table(io, "term" => coefnames(r), "coefficient" => coef(r), "std. error" => _known.(r.stderr))
    return _print_warnings(io, r.warnings)
end

function _summary(io::IO, r::Union{Report{:fitmap}, Report{:refine}})
    print(io, r.converged ? "Converged" : "NOT converged", " (", r.reason, "), loss ", _cell(r.loss))
    print(io, "\n  parameters: ", join(_cell.(r.parameters), ", "))
    r isa Report{:refine} && _print_equation(io, equation(r.model; sigdigits = 4))
    return _print_warnings(io, r.warnings)
end

function _summary(io::IO, r::Report{:fitiv})
    print(
        io, "Fit with ", _count(r.instruments, "instrument"), " on ", _count(r.nrows, "row"),
        ", strength ", _cell(r.strength), " of 1, first-stage F ", _cell(r.first_stage_F)
    )
    _print_equation(io, equation(r.model; sigdigits = 4))
    return _print_warnings(io, r.warnings)
end

const _TASKS = (simulation = "free run", prediction = "one step ahead", horizon = "steps ahead")
_task(objective, horizon) = objective === :horizon ? "$horizon steps ahead" : getfield(_TASKS, objective)
_estimator_name(x) = string(nameof(typeof(x)))
_estimator_name(x::FROLS) = "FROLS(max_terms=$(x.max_terms))"
_estimator_name(x::LeastSquares) = iszero(x.ridge) ? "LeastSquares" : "LeastSquares(ridge=$(x.ridge))"
# The terms of a candidate, and how many of them the folds kept.
_term_counts(x) = [sum(length, f.selected; init = 0) for f in x.folds if f.converged]
function _kept_terms(x)
    # A model of kernels has no terms to count.
    x.candidate[1] isa NARX || return missing
    offered, kept = sum(length, x.candidate[1].terms), _term_counts(x)
    return isempty(kept) || all(==(offered), kept) ? string(offered) :
        allequal(kept) ? "$(first(kept)) of $offered" : "$(minimum(kept)) to $(maximum(kept)) of $offered"
end
function _summary(io::IO, r::Report{:tune})
    print(
        io, _count(length(r.history), "candidate"), ", ", _count(length(r.folds), "fold"),
        ", loss on held-out records: ", _task(r.objective, r.horizon)
    )
    if isnothing(r.best)
        print(io, "\n  every candidate failed, see history[i].folds[1].reason")
        return
    end
    order = sortperm([h.loss for h in r.history])[1:min(end, 10)]
    h = r.history[order]
    warnings = [union(x.estimator_warnings, x.trajectory_warnings) for x in h]
    # Numbers end on the right, names begin on the left.
    label(i) = r.names[i] == string(i) ? i : r.names[i]
    columns = Pair{String, Vector}[
        "candidate" => label.(order), "loss" => [x.loss for x in h],
        "terms" => _kept_terms.(h),
        "estimator" => [_estimator_name(x.candidate[2]) for x in h],
    ]
    # Recorded inputs are read after the origin in every ordinary comparison.
    others = [setdiff(w, (:measured_inputs, :unknown_inputs)) for w in warnings]
    all(isempty, others) || push!(columns, "warnings" => others)
    _print_table(io, columns...)
    length(r.history) > 10 && print(io, "\n  and ", length(r.history) - 10, " more")
    folds = eachindex(first(r.history).folds)
    winners = [argmin(x.folds[j].loss for x in r.history) for j in folds]
    length(folds) <= 12 && print(io, "\n  best in each fold: ", join(label.(winners), ", "))
    print(
        io, "\n  best: ", label(r.best), length(r.ties) > 1 ? ", tied with $(join(label.(setdiff(r.ties, r.best)), ", "))" : "",
        !isnothing(r.model) ? ", refitted on all records" :
            isnothing(r.refit_failure) ? ". Use refit=true to fit it on all records" : ", the refit failed: $(sprint(showerror, r.refit_failure))"
    )
    shorter = _shorter(r)
    return isnothing(shorter) || print(io, "\n  shorter and less than 1 % worse: ", label(shorter))
end
# Among nearly equal losses the shorter equation is the better choice.
function _shorter(r)
    terms = [x.candidate[1] isa NARX ? maximum(_term_counts(x); init = 0) : typemax(Int) for x in r.history]
    good = findall(i -> r.history[i].loss <= 1.01r.history[r.best].loss && terms[i] < terms[r.best], eachindex(terms))
    return isempty(good) ? nothing : argmin(i -> (terms[i], r.history[i].loss), good)
end

function _summary(io::IO, r::Report{:compare_direct})
    print(io, _count(length(r.summary), "candidate"), ", ", _count(r.horizon, "step"), " ahead, loss on held-out records")
    _print_table(
        io, "candidate" => [string(x.name) for x in r.summary], "loss" => [x.loss for x in r.summary],
        "acceptable" => [x.acceptable ? "yes" : "no" for x in r.summary],
        "failed folds" => [x.failed_folds for x in r.summary]
    )
    print(
        io, "\n  chosen: ", isnothing(r.chosen) ? "none" : r.chosen,
        isnothing(r.model) ? "" : ", refitted on all records",
        isnothing(r.refit_failure) ? "" : ", the refit failed: $(sprint(showerror, r.refit_failure))"
    )
    return _print_warnings(io, r.refit_warnings)
end

function _summary(io::IO, r::Report{:assess_direct})
    held = unique(p.group for p in r.partition if p.held_out)
    print(io, "Assessment on ", join(held, ", "), ": ", r.status)
    isnothing(r.comparison.chosen) || print(
        io, "\n  chosen: ", r.comparison.chosen,
        r.comparison.preprocess === :standardize ? ", fitted on standardized channels" : ""
    )
    return isnothing(r.scores) || _summary_scores(io, r.scores)
end

function _summary(io::IO, r::Report{:design_report})
    print(
        io, _count(r.nterms, "term"), " on ", _count(r.nrows, "row"), " of ", r.output, ": ",
        :rank_ambiguous in r.warnings ? "rounding decides whether the data can tell them apart" :
            !r.full_rank ? "the data can only tell $(r.rank) apart" :
            r.condition > 30 ? "no exact copies, but some are similar" : "the data can tell them apart"
    )
    # Belsley, Kuh and Welsch (1980) take 30 as the start of strong dependence, for columns of equal length.
    print(io, "\n  condition number ", _cell(r.condition), r.condition > 30 ? ", above 30: single coefficients can be uncertain" : "")
    c = r.columns
    _print_table(
        io, "" => [x.index for x in c], "term" => [x.term for x in c], "minimum" => [x.minimum for x in c],
        "maximum" => [x.maximum for x in c], "closest" => [x.nearest for x in c], "cosine" => [x.cosine for x in c]
    )
    return _print_warnings(io, r.warnings)
end

function _summary(io::IO, r::Report{:split_gaps})
    rows = sum(length, r.ranges; init = 0) + length(r.dropped)
    print(io, _count(length(r.records), "record"), " from ", _count(rows, "row"), ", ", length(r.dropped), " dropped")
    return if !isempty(r.records)
        starts = [first(x) for x in r.ranges]
        why = Dict(b.index => b.reason for b in r.breaks)
        lost = Dict(b.index => b.reason for b in r.dropped)
        before = [get(why, s, get(lost, s - 1, i == 1 ? "" : :dropped)) for (i, s) in enumerate(starts)]
        _print_table(
            io, "record" => [d.id for d in r.records], "samples" => [length(d) for d in r.records],
            "starts at row" => starts, "because of" => string.(before)
        )
    end
end

function _summary(io::IO, r::Union{Report{:ols_uncertainty}, Report{:hac_uncertainty}})
    what = r isa Report{:ols_uncertainty} ? "independent errors of equal size" : "errors correlated over $(r.lags) lags"
    print(io, "Coefficients and standard errors for ", what, ", ", _count(r.dof, "degree"), " of freedom")
    names = haskey(r, :names) ? r.names : ["column $i" for i in eachindex(r.coefficients)]
    return _print_table(io, "term" => names, "coefficient" => r.coefficients, "std. error" => r.stderr)
end

function _summary(io::IO, r::Report{:paired_interval})
    return print(io, "Mean difference ", _cell(r.estimate), ", ", _cell(100r.level), " % interval ", _cell(r.lower), " to ", _cell(r.upper))
end

function _summary(io::IO, r::Report{:selection_stability})
    print(io, "Selection repeated on ", r.draws, " resampled sets of groups, ", r.accepted, " gave a choice")
    return _print_table(
        io, "candidate" => [string(x.name) for x in r.summary], "chosen" => [x.selected for x in r.summary],
        "share" => [x.frequency for x in r.summary]
    )
end

function _summary(io::IO, r::Report{:align_input})
    ok = count(==(:ok), r.status)
    print(io, ok, " of ", _count(length(r.status), "decision"), " had a reading that was not too old")
    for s in setdiff(unique(r.status), (:ok,))
        print(io, ", ", count(==(s), r.status), " ", s)
    end
    return
end

_point(r) = string("Forecast for sample ", r.target, ", ", _count(r.horizon, "step"), " after sample ", r.origin, ": ")
function _summary(io::IO, r::Report{:forecast})
    return print(io, _point(r), r.status === :ok ? join(_cell.(r.values), ", ") : "$(r.status), $(r.reason)")
end
function _summary(io::IO, r::Report{:run_interval})
    return print(
        io, _point(r), r.status === :ok ? join(
                (
                    "$(_cell(v)), between $(_cell(a)) and $(_cell(b))"
                    for (v, a, b) in zip(r.values, r.lower, r.upper)
                ), "; "
            ) : "$(r.status), $(r.reason)"
    )
end
_verdict(r) = r.failed ? "a forecast failed, which counts as a miss" : r.covered ? "stayed inside the band" : "left the band"
_summary(io::IO, r::Report{:assess_run}) = print(io, r.id, ": ", _verdict(r))
_summary(io::IO, r::Report{:assess_unit}) = print(io, r.unit, ", ", _count(length(r.ids), "visit"), ": ", _verdict(r))
function Base.show(io::IO, ::MIME"text/plain", b::_RunCalibration)
    m = b.selection.model
    widths = [string(name, " ± ", _cell(w), isempty(unit) ? "" : " $unit") for (name, w, unit) in zip(_physical(m).ynames, b.widths, _physical(m).yunits)]
    print(io, "Band for ", _count(m.horizon, "step"), " ahead, level ", _cell(Float64(b.level)), ", from ", _count(length(b.scores), "calibration unit"))
    return print(io, "\n  ", join(widths, ", "), "\n  chosen: ", b.selection.chosen)
end

# --- Tables of scores ---

_test_name(r) = r.evaluation === :simulation ? "free run" : string(_count(r.horizon, "step"), " ahead")
# A forecast that needs later inputs and got them from the record is a replay.
_input_note(r) = any(>(0), r.input_leads) ?
    (r.evidence === :plan ? "plan" : r.mode === :replay ? "recorded" : string(r.evidence)) : "none"
function _summary_scores(io::IO, t)
    rows = collect(t)
    columns = Pair{String, Vector}["model" => [r.model for r in rows], "record" => [r.record for r in rows]]
    allequal(r.output for r in rows) || push!(columns, "output" => [r.output for r in rows])
    push!(columns, "test" => _test_name.(rows), "later inputs" => _input_note.(rows), "RMSE" => [r.rmse for r in rows])
    all(r -> isempty(r.unit), rows) || push!(columns, "unit" => [r.unit for r in rows])
    push!(columns, "samples" => [r.n for r in rows])
    all(r -> r.status === :ok, rows) || push!(columns, "status" => [string(r.status) for r in rows])
    others = [setdiff(r.warnings, (:measured_inputs, :unknown_inputs)) for r in rows]
    all(isempty, others) || push!(columns, "warnings" => others)
    return _print_table(io, columns...)
end
function _summary(io::IO, t::Table{:scores})
    print(io, _count(length(t), "score"))
    return isempty(t) || _summary_scores(io, t)
end
function _summary(io::IO, t::Table{:metrics})
    print(io, "Errors of ", _count(length(t), "output"))
    return isempty(t) || _print_table(io, (string(k) => [getfield(r, k) for r in t] for k in keys(first(t)))...)
end
function _summary(io::IO, t::Table{:requirements})
    return if all(r -> r.max_lead == 0, t)
        print(io, "Needs no input after the forecast origin")
    else
        rows = filter(r -> r.max_lead > 0, t)
        print(io, "Inputs that are needed after the forecast origin")
        _print_table(io, "input" => [r.name for r in rows], "lags in the model" => [r.lags for r in rows], "samples after the origin" => [r.leads for r in rows])
    end
end
function _summary(io::IO, t::Table{:diagnostics})
    isempty(t) && return print(io, "No outputs")
    r = first(t)
    lags = 1:(length(r.acf) - 1)
    print(io, "Correlations of the errors with")
    columns = Pair{String, Vector}["lag" => collect(lags), "earlier errors" => r.acf[2:end]]
    for i in 1:min(3, size(r.input, 1))
        push!(columns, "input $i" => r.input[i, 2:end])
    end
    push!(columns, "95 % band" => r.band[2:end])
    _print_table(io, columns...)
    length(t) > 1 && print(io, "\n  for output 1 of ", length(t))
    return _print_fields(io, keys(r))
end
function _summary(io::IO, t::Table{:cadence})
    print(io, _count(length(t), "row"), ", errors by the offset of the origin")
    isempty(t) || _print_table(
        io, "record" => [r.record for r in t], "output" => [r.output for r in t], "offset" => [r.offset for r in t],
        "samples" => [r.n for r in t], "RMSE" => [r.rmse for r in t], "baseline" => [r.baseline_rmse for r in t],
        "99th percentile" => [r.p99 for r in t], "baseline" => [r.baseline_p99 for r in t]
    )
    return isempty(t) || print(io, "\n  baseline: ", first(t).baseline)
end
function _summary(io::IO, t::Table{:selection})
    print(io, _count(length(t), "selected term"))
    return isempty(t) || _print_table(
        io, "term" => [r.term for r in t], "share of the output explained" => [r.err for r in t],
        "remaining sum of squares" => [r.rss for r in t]
    )
end
function _summary(io::IO, t::Table)
    print(io, _count(length(t), "row"))
    return isempty(t) || _print_table(io, (string(k) => [getfield(r, k) for r in t] for k in keys(first(t)))...)
end
