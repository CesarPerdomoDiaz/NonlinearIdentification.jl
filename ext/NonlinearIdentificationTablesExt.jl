module NonlinearIdentificationTablesExt

import NonlinearIdentification as NI
import Tables

function _name(x)
    x isa Union{AbstractString, Symbol} ||
        throw(ArgumentError("select columns by string or symbol"))
    return Symbol(x)
end

function _names(spec)
    spec isa Union{AbstractString, Symbol} && return [_name(spec)]
    applicable(iterate, spec) || throw(ArgumentError("expected column names"))
    return Symbol[_name(x) for x in spec]
end

function _import(construct, table, Ts, run; outputs, inputs = Symbol[], time = nothing, kwargs...)
    Tables.istable(table) || throw(ArgumentError("expected a Tables.jl source"))
    any(k -> haskey(kwargs, k), (:orientation, :timestamps, :ynames, :unames, :runs)) &&
        throw(ArgumentError("column selection determines names, time and orientation"))
    parts = construct === NI._split_gaps
    NI._check_keywords(
        parts ? :split_gaps : :from_table,
        (:outputs, :inputs, :time, :id, :yunits, :uunits, :availability, :atol, (parts ? (:run, :min_samples) : ())...), kwargs,
        "Name the columns with outputs, inputs and time."
    )
    ys, us = _names(outputs), _names(inputs)
    isempty(ys) && throw(ArgumentError("select at least one output"))
    cols = Tables.columns(table)
    names = Symbol.(collect(Tables.columnnames(cols)))
    keys = [ys;us]
    isnothing(time) || push!(keys, _name(time))
    isnothing(run) || push!(keys, _name(run))
    allunique(keys) || throw(ArgumentError("a column cannot be reused"))
    for key in keys
        key in names || throw(ArgumentError("missing column $key"))
    end
    column(k) = collect(Tables.getcolumn(cols, k))
    # Say which column holds text while its name is known.
    foreach(k -> NI._check_elements(column(k), "the values of column $k"), [ys;us])
    # `Any` stops Julia from promoting the columns here.
    channels(ks) = isempty(ks) ? nothing : NI._join_channels(Any[column(k) for k in ks])
    ts = isnothing(time) ? nothing : column(Symbol(time))
    labels = isnothing(run) ? (;) : (; runs = column(Symbol(run)))
    return construct(channels(ys), channels(us), Ts; ynames = ys, unames = us, timestamps = ts, labels..., kwargs...)
end

# A record or a prediction as a table, for `DataFrame(d)` and files.
function _columns(time, channels...)
    taken = any(c -> "time" in first(c), channels)
    names, columns = [taken ? :time_s : :time], Any[copy(time)]
    for (labels, values) in channels, (i, label) in enumerate(labels)
        push!(names, Symbol(label))
        push!(columns, values[i, :])
    end
    return NamedTuple{Tuple(names)}(Tuple(columns))
end
Tables.istable(::Type{<:Union{NI.Experiment, NI.Prediction}}) = true
Tables.columnaccess(::Type{<:Union{NI.Experiment, NI.Prediction}}) = true
Tables.columns(d::NI.Experiment) = _columns(d.timestamps, (d.ynames, d.y), (d.unames, d.u))
Tables.columns(p::NI.Prediction) = _columns(p.timestamps, (p.ynames, p.values))

NI.from_table(table, Ts; kwargs...) = _import(NI._experiment, table, Ts, nothing; kwargs...)
NI.split_gaps(table, Ts; run = nothing, kwargs...) = NI.Report(:split_gaps, _import(NI._split_gaps, table, Ts, run; kwargs...))

end
