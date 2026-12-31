# What the console shows of the models that read only the inputs, and how a file holds them.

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

function Base.show(io::IO, ::MIME"text/plain", s::Blocks)
    print(io, "Block model, a curve ", s.curve, " the memory, input lags ", first(s.ulags), " to ", last(s.ulags))
    return s.warmup > last(s.ulags) ? print(io, ", warmup ", s.warmup) : nothing
end
Base.show(io::IO, m::BlockModel) = print(io, "BlockModel(", join(m.ynames, ", "), " from ", only(m.unames), ", curve ", m.curve, " the memory, lags ", m.ulags, ")")
function Base.show(io::IO, ::MIME"text/plain", m::BlockModel)
    print(
        io, "Block model, a curve ", m.curve, " the memory, sampled every ", m.Ts, " s\n  ", _brief_list(m.ynames), " from ", only(m.unames),
        ", lags ", first(m.ulags), " to ", last(m.ulags)
    )
    for (name, unit, s) in zip(m.ynames, m.yunits, m.series)
        print(io, "\n  ", name, ", steady output for a constant ", only(m.unames))
        points = round.(Int, range(1, _CURVE_POINTS; length = 5))
        _print_table(
            io, _with_unit(only(m.unames), only(m.uunits)) => s.input[points], _with_unit(name, unit) => s.output[points],
            "likely error" => s.error[points]; indent = "    "
        )
        print(io, "\n  ", name, ": memory ends after about ", _count(s.memory, "sample"), ", likely error ", _percent(s.uncertainty), ", unexplained ", _with_unit(_digits(s.noise), unit))
        s.steady || print(io, "\n  ", name, ": the memory adds up to about zero, so only the shape of the curve is known, not its size and sign")
        isempty(s.warnings) || print(io, "\n  ", name, " warnings: ", join(s.warnings, ", "))
    end
    return
end
function _summary(io::IO, t::Table{:curve})
    print(io, "Curve with ", _count(length(t), "point"))
    shown = round.(Int, range(1, length(t); length = min(length(t), 7)))
    return _print_table(io, (string(k) => [getfield(t[i], k) for i in shown] for k in (:input, :output, :error))...)
end

# --- Files ---

const _VOLTERRA_FORMAT = "NonlinearIdentification.Volterra"
const _BLOCKS_FORMAT = "NonlinearIdentification.Blocks"
const _INPUT_MODEL_WARNINGS = (
    :weak_excitation, :few_levels, :short_memory, :rough_kernel, :dependent_errors, :late_start, :feedback, :variation_ignored, :not_converged,
)

"""
    save_model(path, model::InputModel)

Write a [`VolterraModel`](@ref) or a [`BlockModel`](@ref) to a text file, with its kernels or its curve, the channels and the warnings. [`load_model`](@ref) reads it.
"""
save_model(path::AbstractString, m::VolterraModel) =
    _write_model(path, merge(_pack_channels(m, _VOLTERRA_FORMAT), Dict("degree" => m.degree)), Dict{Symbol, Any}())
save_model(path::AbstractString, m::BlockModel) =
    _write_model(path, merge(_pack_channels(m, _BLOCKS_FORMAT), Dict("curve" => String(m.curve))), Dict{Symbol, Any}())
_pack_channels(m, format) = Dict{String, Any}(
    "format" => format, "schema_version" => 1, "Ts" => m.Ts, "warmup" => m.warmup, "ulags" => [first(m.ulags), last(m.ulags)],
    "ynames" => m.ynames, "unames" => m.unames, "yunits" => m.yunits, "uunits" => m.uunits,
    "availability" => String.(m.availability), "contemporaneous" => m.contemporaneous,
    "ucenter" => m.ucenter, "uscale" => m.uscale, "umin" => first.(m.urange), "umax" => last.(m.urange),
    "series" => [_pack_series(s) for s in m.series]
)
_pack_series(s::VolterraSeries) = Dict(
    "filters" => collect.(eachcol(s.basis.filters)), "counts" => s.basis.counts, "early" => s.basis.early, "followed" => s.basis.followed,
    "offset" => s.offset, "weights" => s.weights, "memory" => s.memory, "smoothness" => s.smoothness, "correlation" => s.correlation,
    "noise" => s.noise, "share" => s.share, "uncertainty" => s.uncertainty, "warnings" => String.(s.warnings)
)
_pack_series(s::BlockSeries) = Dict(
    "memory_values" => s.model.memory, "curve_values" => s.model.values, "low" => s.model.low, "high" => s.model.high, "offset" => s.model.offset,
    "center" => s.center, "scale" => s.scale, "kernel" => s.kernel, "input" => s.input, "output" => s.output, "error" => s.error,
    "uncertainty" => s.uncertainty, "steady" => s.steady, "memory" => s.memory, "correlation" => s.correlation, "noise" => s.noise,
    "warnings" => String.(s.warnings)
)

# What both kinds of files share. `extra` is the field that only one of them has.
function _unpack_channels(d, extra)
    _model_fields(
        d, "format", "schema_version", "Ts", "warmup", "ulags", "ynames", "unames", "yunits", "uunits",
        "availability", "contemporaneous", "ucenter", "uscale", "umin", "umax", "series", extra
    )
    d["schema_version"] == 1 || _bad_model("unknown schema")
    lags, warmup, Ts = _model_ints(d["ulags"]), _model_int(d["warmup"]), _model_real(d["Ts"])
    length(lags) == 2 && 0 <= lags[1] <= lags[2] <= warmup < typemax(Int) && Ts > 0 || _bad_model("invalid memory")
    yn, un = _model_strings(d["ynames"]), _model_strings(d["unames"])
    yu, uu, av = _model_strings(d["yunits"]), _model_strings(d["uunits"]), _model_strings(d["availability"])
    names = [yn; un]
    allunique(names) && all(n -> !isempty(strip(n)), names) || _bad_model("invalid channel names")
    all(in(("measured", "scheduled", "forecast")), av) || _bad_model("unknown input availability")
    center, scale, low, high = (_model_vector(Float64, d[k]) for k in ("ucenter", "uscale", "umin", "umax"))
    length(yn) == length(yu) == length(_model_array(d["series"])) > 0 || _bad_model("channel count mismatch")
    length(un) > 0 && all(x -> length(x) == length(un), (uu, av, center, scale, low, high)) || _bad_model("channel count mismatch")
    all(>(0), scale) && all(low .<= high) || _bad_model("invalid range of an input")
    channels = (Ts, yn, un, yu, uu, Symbol.(av), _model_ints(d["contemporaneous"]), center, scale, collect(zip(low, high)))
    return lags[1]:lags[2], warmup, channels
end
function _unpack_volterra(d)
    lags, warmup, channels = _unpack_channels(d, "degree")
    degree = _model_int(d["degree"])
    1 <= degree <= 3 || _bad_model("invalid degree")
    series = VolterraSeries[_unpack_series(s, length(lags), length(channels[3]), degree) for s in d["series"]]
    return VolterraModel(series, lags, degree, warmup, channels...)
end
function _unpack_blocks(d)
    lags, warmup, channels = _unpack_channels(d, "curve")
    place = _model_string(d["curve"])
    place in ("before", "after") && length(channels[3]) == 1 || _bad_model("invalid block model")
    return BlockModel(BlockSeries[_unpack_block(s, place == "before", length(lags)) for s in d["series"]], lags, Symbol(place), warmup, channels...)
end
function _unpack_block(d, before, n)
    _model_fields(
        d, "memory_values", "curve_values", "low", "high", "offset", "center", "scale", "kernel", "input", "output", "error",
        "uncertainty", "steady", "memory", "correlation", "noise", "warnings"
    )
    memory, kernel = _model_vector(Float64, d["memory_values"]), _model_vector(Float64, d["kernel"])
    values, input, output, error = (_model_vector(Float64, d[k]) for k in ("curve_values", "input", "output", "error"))
    length(memory) == length(kernel) == n && all(x -> length(x) == _CURVE_POINTS, (values, input, output, error)) && issorted(input) ||
        _bad_model("invalid curve or memory")
    low, high, offset, center, scale, correlation, noise = (_model_real(d[k]) for k in ("low", "high", "offset", "center", "scale", "correlation", "noise"))
    low < high && scale > 0 && 0 <= correlation <= 1 && noise >= 0 && d["steady"] isa Bool || _bad_model("invalid settings of a block model")
    return BlockSeries(
        _FixedCurve(before, memory, values, low, high, offset), center, scale, kernel, input, output, error,
        _model_real(d["uncertainty"]; condition = true), d["steady"], _model_int(d["memory"]), correlation, noise, _unpack_warnings(d)
    )
end
function _unpack_warnings(d)
    warnings = Symbol.(_model_strings(d["warnings"]))
    issubset(warnings, _INPUT_MODEL_WARNINGS) || _bad_model("unknown warning")
    return warnings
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
    memory = _model_int(d["memory"])
    smoothness, correlation, noise, offset = (_model_real(d[k]) for k in ("smoothness", "correlation", "noise", "offset"))
    memory >= 0 && smoothness > 0 && 0 <= correlation <= 1 && noise >= 0 || _bad_model("invalid settings of a Volterra series")
    return VolterraSeries(basis, offset, weights, memory, smoothness, correlation, noise, share, uncertainty, _unpack_warnings(d))
end
