# The two containers in which functions return their results. What the console shows of them is in summaries.jl.

"""
    NonlinearIdentification.Report

The result of a function that finds out several things at once, such as [`tune`](@ref),
[`design_report`](@ref) or a [`fit`](@ref) with [`ELS`](@ref). The console shows a summary.
Every detail is a field, as in `r.best`, and `propertynames(r)` lists them.

A report that holds a fitted model can stand in for it, as in `predict(r, d)`,
`simulate(r, d)`, `equation(r)` or `save_model("model.toml", r)`. If the fit did not
converge this is an error. `r.model` still returns the last model.

Your own methods can ask for one kind of result, as in `f(r::NonlinearIdentification.Report{:tune})`.
"""
struct Report{K}
    # Not a type parameter, or the name of the type would list every field and its type.
    fields::NamedTuple
end
Report(kind::Symbol, fields::NamedTuple) = Report{kind}(fields)

_fields(r::Report) = getfield(r, :fields)
Base.getproperty(r::Report, name::Symbol) = getproperty(_fields(r), name)
Base.propertynames(r::Report, private::Bool = false) = propertynames(_fields(r))
Base.keys(r::Report) = keys(_fields(r))
Base.haskey(r::Report, name::Symbol) = haskey(_fields(r), name)
Base.get(r::Report, name::Symbol, default) = get(_fields(r), name, default)
Base.pairs(r::Report) = pairs(_fields(r))
Base.NamedTuple(r::Report) = _fields(r)
Base.merge(a::NamedTuple, r::Report) = merge(a, _fields(r))
Base.merge(r::Report, b::NamedTuple) = merge(_fields(r), b)
Base.:(==)(a::Report, b::Report) = _fields(a) == _fields(b)
Base.isequal(a::Report, b::Report) = isequal(_fields(a), _fields(b))
Base.hash(r::Report, h::UInt) = hash(_fields(r), hash(:Report, h))

"""
    NonlinearIdentification.Table

Rows of named values, such as the scores of [`scorecard`](@ref). It is a vector of named
tuples, so `rows[1].rmse`, `filter(r -> r.record == "test", rows)` and `DataFrame(rows)` work.
The console shows the main columns. `keys(rows[1])` lists all of them.
"""
struct Table{K, R <: NamedTuple} <: AbstractVector{R}
    rows::Vector{R}
end
Table(kind::Symbol, rows::Vector{R}) where {R <: NamedTuple} = Table{kind, R}(rows)

Base.size(t::Table) = size(t.rows)
Base.IndexStyle(::Type{<:Table}) = IndexLinear()
Base.getindex(t::Table, i::Int) = t.rows[i]
Base.getindex(t::Table{K}, i::AbstractVector) where {K} = Table(K, t.rows[i])
Base.setindex!(t::Table, row, i::Int) = setindex!(t.rows, row, i)
Base.similar(t::Table{K, R}, ::Type{R}, dims::Dims{1}) where {K, R} = Table(K, Vector{R}(undef, dims))
Base.filter(f, t::Table{K}) where {K} = Table(K, filter(f, t.rows))
