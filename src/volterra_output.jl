# What the console shows of a Volterra series, and how a file holds it.

function Base.show(io::IO, ::MIME"text/plain", s::Volterra)
    print(io, "Volterra series up to degree ", s.degree, ", input lags ", first(s.ulags), " to ", last(s.ulags))
    return s.warmup > last(s.ulags) ? print(io, ", warmup ", s.warmup) : nothing
end
_percent(x) = isfinite(x) ? string(round(100x; sigdigits = 2), " %") : "-"
Base.show(io::IO, m::VolterraModel) = print(io, "VolterraModel(", join(m.ynames, ", "), " from ", join(m.unames, ", "), ", degree ", m.degree, ", lags ", m.ulags, ")")
function Base.show(io::IO, ::MIME"text/plain", m::VolterraModel)
    print(
        io, "Volterra series up to degree ", m.degree, ", sampled every ", m.Ts, " s\n  ", _brief_list(m.ynames), " from ", _brief_list(m.unames),
        ", lags ", first(m.ulags), " to ", last(m.ulags)
    )
    rows = [(j, d) for j in eachindex(m.series) for d in 1:m.degree]
    columns = Pair{String, Vector}[
        "kernel" => [d for (_, d) in rows], "moves the output by" => [_percent(m.series[j].share[d]) for (j, d) in rows],
        "likely error of the kernel" => [_percent(m.series[j].uncertainty[d]) for (j, d) in rows],
    ]
    length(m.series) > 1 && pushfirst!(columns, "output" => [m.ynames[j] for (j, _) in rows])
    _print_table(io, columns...)
    for (name, unit, s) in zip(m.ynames, m.yunits, m.series)
        print(io, "\n  ", name, ": kernels end after about ", _count(s.memory, "sample"), ", unexplained ", _with_unit(_digits(s.noise), unit))
        isempty(s.warnings) || print(io, "\n  ", name, " warnings: ", join(s.warnings, ", "))
    end
    return
end

const _VOLTERRA_FORMAT = "NonlinearIdentification.Volterra"

"""
    save_model(path, model::VolterraModel)

Write a [`VolterraModel`](@ref) to a text file. The file holds the smooth functions and their weights, from which the kernels follow. [`load_model`](@ref) reads it.
"""
function save_model(path::AbstractString, m::VolterraModel)
    doc = Dict(
        "format" => _VOLTERRA_FORMAT, "schema_version" => 1, "Ts" => m.Ts, "warmup" => m.warmup,
        "ulags" => [first(m.ulags), last(m.ulags)], "degree" => m.degree,
        "ynames" => m.ynames, "unames" => m.unames, "yunits" => m.yunits, "uunits" => m.uunits,
        "availability" => String.(m.availability), "contemporaneous" => m.contemporaneous,
        "ucenter" => m.ucenter, "uscale" => m.uscale, "umin" => first.(m.urange), "umax" => last.(m.urange),
        "series" => [_pack_series(s) for s in m.series]
    )
    return _write_model(path, doc, Dict{Symbol, Any}())
end
_pack_series(s) = Dict(
    "filters" => collect.(eachcol(s.basis.filters)), "counts" => s.basis.counts, "early" => s.basis.early, "followed" => s.basis.followed,
    "offset" => s.offset, "weights" => s.weights, "memory" => s.memory, "smoothness" => s.smoothness, "correlation" => s.correlation,
    "noise" => s.noise, "share" => s.share, "uncertainty" => s.uncertainty, "warnings" => String.(s.warnings)
)

function _unpack_volterra(d)
    _model_fields(
        d, "format", "schema_version", "Ts", "warmup", "ulags", "degree", "ynames", "unames", "yunits", "uunits",
        "availability", "contemporaneous", "ucenter", "uscale", "umin", "umax", "series"
    )
    d["schema_version"] == 1 || _bad_model("unknown schema of a Volterra series")
    lags, degree, warmup, Ts = _model_ints(d["ulags"]), _model_int(d["degree"]), _model_int(d["warmup"]), _model_real(d["Ts"])
    length(lags) == 2 && 0 <= lags[1] <= lags[2] <= warmup < typemax(Int) && 1 <= degree <= 3 && Ts > 0 || _bad_model("invalid memory")
    yn, un = _model_strings(d["ynames"]), _model_strings(d["unames"])
    yu, uu, av = _model_strings(d["yunits"]), _model_strings(d["uunits"]), _model_strings(d["availability"])
    names, raw = [yn; un], _model_array(d["series"])
    allunique(names) && all(n -> !isempty(strip(n)), names) || _bad_model("invalid channel names")
    all(in(("measured", "scheduled", "forecast")), av) || _bad_model("unknown input availability")
    center, scale, low, high = (_model_vector(Float64, d[k]) for k in ("ucenter", "uscale", "umin", "umax"))
    length(yn) == length(yu) == length(raw) > 0 && length(un) == length(uu) == length(av) == length(center) == length(scale) == length(low) == length(high) > 0 ||
        _bad_model("channel count mismatch")
    all(>(0), scale) && all(low .<= high) || _bad_model("invalid range of an input")
    series = VolterraSeries[_unpack_series(s, lags[2] - lags[1] + 1, length(un), degree) for s in raw]
    return VolterraModel(
        series, lags[1]:lags[2], degree, warmup, Ts, yn, un, yu, uu, Symbol.(av), _model_ints(d["contemporaneous"]),
        center, scale, collect(zip(low, high))
    )
end
function _unpack_series(d, n, nu, degree)
    _model_fields(d, "filters", "counts", "early", "followed", "offset", "weights", "memory", "smoothness", "correlation", "noise", "share", "uncertainty", "warnings")
    counts, early = _model_ints(d["counts"]), _model_ints(d["early"])
    followed, weights = _model_vector(Float64, d["followed"]), _model_vector(Float64, d["weights"])
    filters = [_model_vector(Float64, f) for f in _model_array(d["filters"])]
    length(counts) == length(early) == length(followed) == degree && counts[1] == early[1] == length(filters) && issorted(counts; rev = true) &&
        counts[end] > 0 && all(counts .<= early .<= counts[1]) && all(f -> length(f) == n, filters) || _bad_model("invalid functions of a Volterra series")
    basis = _KernelBasis(reduce(hcat, filters), counts, early, followed, nu)
    length(weights) == sum(_group_sizes(basis)) || _bad_model("invalid number of weights")
    share = _model_vector(Float64, d["share"])
    uncertainty = Float64[_model_real(x; condition = true) for x in _model_array(d["uncertainty"])]
    length(share) == length(uncertainty) == degree || _bad_model("invalid quality of a Volterra series")
    warnings = Symbol.(_model_strings(d["warnings"]))
    issubset(warnings, _VOLTERRA_WARNINGS) || _bad_model("unknown warning")
    memory = _model_int(d["memory"])
    smoothness, correlation, noise, offset = (_model_real(d[k]) for k in ("smoothness", "correlation", "noise", "offset"))
    memory >= 0 && smoothness > 0 && 0 <= correlation <= 1 && noise >= 0 || _bad_model("invalid settings of a Volterra series")
    return VolterraSeries(basis, offset, weights, memory, smoothness, correlation, noise, share, uncertainty, warnings)
end
const _VOLTERRA_WARNINGS = (:weak_excitation, :few_levels, :short_memory, :rough_kernel, :dependent_errors, :late_start, :feedback, :variation_ignored)
