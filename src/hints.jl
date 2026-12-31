# Julia reports the mistakes below as a missing method, which does not say
# what to do instead. Add one sentence where the argument types identify the
# mistake, and stay silent otherwise: the handler sees every MethodError of
# the session. Compare functions with === only, since == can be anything there.
_holds_model(x) = x isa Union{NamedTuple, Report} && haskey(x, :model) && x.model isa _AnyModel
function _result_hint(r)
    checks = ["result.$k" for k in (:converged, :warnings) if haskey(r, k)]
    return "This result holds the model. " * (isempty(checks) ? "Pass" : "Check $(join(checks, " and ")), then pass") * " result.model"
end

# Terms print as y1[k-1]. A remedy needs the form that the user can type.
function _constructor(t::Term)
    t.kind === :one && return "constant()"
    t.kind === :mul && return join(_constructor.(t.args), "*")
    t.kind === :basis && return string("basis(", repr(t.key), ", f, ", join(_constructor.(t.args), ", "), ")")
    return string(uppercase(string(t.kind)), "(", t.lag, t.channel == 1 ? "" : ", $(t.channel)", ")")
end
_constructor(x) = repr(x)
# Between operators a sign or a fraction needs parentheses: -2.0 ^ x means -(2.0 ^ x).
_operand(x) = x isa Union{Integer, AbstractFloat} && !signbit(x) ? repr(x) : "($(repr(x)))"

# Write the call as a function of its signals. Constants stay in the body and
# the user picks the name. `outer` is the function that Julia had yet to call.
function _wrapped(name, args; outer = identity)
    terms = [_constructor(x) for x in args if x isa Term]
    infix = Base.isoperator(name) && length(args) <= 2
    i = 0
    shown = [x isa Term ? (length(terms) == 1 ? "x" : "x$(i += 1)") : infix ? _operand(x) : repr(x) for x in args]
    head = length(terms) == 1 ? "x" : "(" * join(("x$j" for j in eachindex(terms)), ", ") * ")"
    body = !infix ? "$name(" * join(shown, ", ") * ")" :
        length(args) == 2 ? join(shown, " $name ") : "$name" * only(shown)
    return "basis(:name, $head -> $(outer(body)), " * join(terms, ", ") * ")"
end

function _term_hint(f, args)
    if f === (+) || f === (-)
        # An offset is one more term, so its number is estimated as well.
        terms = unique(x isa Term ? _constructor(x) : "constant()" for x in args)
        # Julia evaluates the sum before the function around it, for example a
        # saturation of the tracking error. Listing the terms would drop that.
        return "NARX fits one signed coefficient per term. List the terms instead of adding them, as in " *
            "NARX([" * join(terms, ", ") * "]). If the sum is the argument of a function f, use " *
            _wrapped(nameof(f), args; outer = x -> "f($x)")
    end
    # A number over a signal is a reciprocal and not a scaled signal.
    inverse = f === (/) && last(args) isa Term
    any(g -> f === g, (*, /, \)) && any(x -> x isa Number, args) && !inverse &&
        return "Leave out the number: fit estimates one coefficient per term. " *
        "Known coefficients belong in Model(spec, d, coefficients). " *
        "If the product is the argument of a function f, use " * _wrapped(nameof(f), args; outer = x -> "f($x)")
    f === isless && return "Terms stand for signals and have no order. To compare or limit a signal use basis, " *
        "for example basis(:positive, x -> max(x, 0), U(1)) for max(U(1), 0)"
    # Only functions that map numbers to a number can become a regressor.
    # The empty type is a subtype of all and stands for a call that fails.
    f isa Function || return nothing
    R = Base.promote_op(f, map(x -> x isa Term ? Float64 : typeof(x), args)...)
    R !== Union{} && R <: AbstractFloat || return nothing
    name = nameof(f)
    terms = [_constructor(x) for x in args if x isa Term]
    simple = Base.isidentifier(name)
    # An anonymous function has a name such as #12, which cannot be typed.
    label = simple || Base.isoperator(name) ? name : :f
    call = length(terms) == length(args) && !Base.isoperator(name) ?
        "basis(:$(simple ? name : :name), $label, " * join(terms, ", ") * ")" : _wrapped(label, args)
    return "Wrap a function of a signal with basis, as in " * call * (label === name ? "" : ", where f is your function")
end

_only_choice(x) = x isa Union{NamedTuple, Report} && haskey(x, :chosen) && haskey(x, :model) && isnothing(x.model)
function _choice_hint(r)
    isnothing(r.chosen) && return "No candidate could be fitted or was good enough, see result.history"
    haskey(r, :refit_failure) && !isnothing(r.refit_failure) &&
        return "The refit on all records failed, see result.refit_failure"
    return "This result holds a choice and no fitted model. Call tune with refit=true and pass result.model"
end

function _model_hint(f, args)
    i = findfirst(_only_choice, args)
    isnothing(i) || return f isa Function && parentmodule(f) === @__MODULE__() ? _choice_hint(args[i]) : nothing
    i = findfirst(_holds_model, args)
    if !isnothing(i)
        # Name only functions of this package that accept a model there.
        f isa Function && parentmodule(f) === @__MODULE__() || return nothing
        accepts = Tuple{ntuple(_ -> Any, i - 1)..., _AnyModel, Vararg}
        return isempty(methods(f, accepts)) ? nothing : _result_hint(args[i])
    end
    x = first(args)
    i = findfirst(a -> a isa Union{NamedTuple, Report} && haskey(a, :records), args)
    if x isa Union{_AnyModel, Prediction} && any(g -> f === g, (predict, metrics, diagnostics, innovation_check, simulate, forecast, scorecard))
        isnothing(i) || return "Pass one record of this result, as in result.records[1], or write a dot for all of them: $f.(..., result.records)"
        any(a -> a isa AbstractVector{<:Experiment}, args) && return "Pass one record, or write a dot for all of them, as in $f.(..., records)"
    end
    x isa DirectModel && f === simulate &&
        return "A direct model has one horizon and cannot be simulated. Use predict(model, d) for every target " *
        "or forecast(model, d) for the next one"
    x isa _AnyModel && any(g -> f === g, (metrics, diagnostics)) &&
        return "Score a prediction instead of the model: $f(predict(m, d), d)"
    return nothing
end

function _hint(f, args)
    if f === from_table || (
            f === split_gaps && length(args) == 2 && args[2] isa Real &&
                !(args[1] isa Union{Experiment, AbstractArray})
        )
        isnothing(Base.get_extension(@__MODULE__, :NonlinearIdentificationTablesExt)) &&
            return "Table import needs Tables.jl. Load it first with `using Tables`"
        return nothing
    end
    isempty(args) && return nothing
    f === Experiment && length(args) == 2 && all(x -> x isa Union{AbstractArray, Nothing}, args) &&
        return "The third argument is the sampling period in seconds: Experiment(y, u, Ts)"
    f === save_model && length(args) == 2 && args[2] isa AbstractString && return "The file comes first: save_model(path, model)"
    any(g -> f === g, (LeastSquares, FROLS, ELS)) && all(x -> x isa Real, args) &&
        return "Options of an estimator have names, as in LeastSquares(ridge=0.1), FROLS(max_terms=5) or ELS(maxiter=200)"
    any(g -> f === g, (fit, fitdirect)) && any(x -> any(g -> x === g, (LeastSquares, FROLS, ELS)), args) &&
        return "Pass the estimator with parentheses, as in FROLS() or FROLS(max_terms=5)"
    any(g -> f === g, (Y, U, E)) && first(args) isa AbstractVector{<:Integer} &&
        return "One term has one lag. For several write a dot, as in $f.($(join(repr.(args), ", "))), " *
        "or give NARX the keywords ylags and ulags"
    if any(x -> x isa Term, args) && all(x -> x isa Union{Term, Number}, args)
        f === NARX && return "Pass one vector of terms, as in NARX([" * join(_constructor.(args), ", ") * "])"
        return _term_hint(f, args)
    end
    if f === fit && length(args) > 1
        args[1] isa NARX && args[2] isa AbstractArray{<:Real} &&
            return "Collect the signals of one recording first: d = Experiment(y, u, Ts), then fit(spec, d)"
        args[1] isa Union{Experiment, AbstractVector{<:Experiment}} && args[2] isa Union{NARX, Volterra, Blocks} &&
            return "The specification comes first: fit(spec, records)"
    end
    f === Volterra && return "The lags have a name, as in Volterra(ulags=1:200, degree=2)"
    f === Blocks && return "The lags have a name, as in Blocks(ulags=1:200, curve=:before)"
    any(x -> x isa Union{Volterra, Blocks, SmoothDecay}, args) && return _volterra_hint(f, args)
    return _model_hint(f, args)
end

function _volterra_hint(f, args)
    f === fit && return "Volterra and Blocks are fitted by SmoothDecay(), as in fit(Volterra(ulags=1:200), records), and an equation by LeastSquares(), FROLS() or ELS()"
    any(g -> f === g, (fitdirect, compare_direct, assess_direct)) &&
        return "A model whose lags begin at the horizon needs no later input. For 5 steps ahead use ulags=5:200, as in fit(Volterra(ulags=5:200), records)"
    any(g -> f === g, (design_report, designmatrix, ols_uncertainty, hac_uncertainty)) &&
        return "It works on the terms of a NARX. What the data say about this model is in model.series[1].uncertainty and .warnings after the fit"
    return nothing
end

function _method_hint(io, exc, argtypes, kwargs)
    # `invoke` stores argument types instead of values.
    exc.args isa Tuple || return
    f, args = exc.f === Core.kwcall ? (exc.args[2], exc.args[3:end]) : (exc.f, exc.args)
    text = _hint(f, args)
    isnothing(text) || print(io, "\n", text, ".")
    return nothing
end

# Hints live in a table of the running session, not in the package image.
__init__() = isdefined(Base.Experimental, :register_error_hint) &&
    Base.Experimental.register_error_hint(_method_hint, MethodError)
