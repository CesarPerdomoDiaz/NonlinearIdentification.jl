# Portable, data-only model files. Keep this schema independent of Julia's
# object layouts. A file cannot name executable code outside the registry.
# Schema 2 adds the rank range and warnings of each equation. It is written
# only if schema 1 could not reproduce them, so other files stay unchanged.
const _MODEL_SCHEMA = 2
const _MODEL_LIMIT = 64 * 1024^2

_bad_model(msg) = throw(ArgumentError("invalid model: $msg"))
function _model_fields(d, names...)
    d isa AbstractDict && length(d) == length(names) && all(k -> haskey(d, k), names) ||
        _bad_model("expected exactly the fields " * join(names, ", "))
    return d
end
_model_array(x) = x isa AbstractVector ? x : _bad_model("expected an array")
_model_string(x) = x isa String && isvalid(x) && !occursin('\0', x) ? x : _bad_model("expected text")
_model_int(x) = x isa Int ? x : _bad_model("expected an integer")
_model_strings(x) = String[_model_string(v) for v in _model_array(x)]
_model_ints(x) = Int[_model_int(v) for v in _model_array(x)]
function _model_real(x; condition = false)
    x isa Union{Int, Float64} || _bad_model("expected a number")
    if condition
        x >= 0 || isnan(x) || _bad_model("negative condition estimate")
    else
        isfinite(x) || _bad_model("expected a finite number")
    end
    return Float64(x)
end
function _model_vector(T, xs)
    v = T[_model_real(x) for x in _model_array(xs)]
    all(isfinite, v) || _bad_model("coefficient overflow")
    any(iszero(a) && !iszero(x) for (a, x) in zip(v, xs)) && _bad_model("coefficient underflow")
    return v
end

function _pack_term(t::Term, registry, depth = 0)
    depth < 32 || _bad_model("term nesting exceeds 32 levels")
    d = Dict{String, Any}("kind" => String(t.kind))
    if t.kind in (:y, :u, :e)
        d["channel"], d["lag"] = t.channel, t.lag
    elseif t.kind in (:mul, :basis)
        d["args"] = [_pack_term(a, registry, depth + 1) for a in t.args]
        if t.kind === :basis
            d["key"] = String(t.key)
            f = t.f
            if f isa BoundMap
                d["parameters"] = Float64[f.parameters...]
                f = f.f
            end
            get!(registry, t.key, f) === f || _bad_model("conflicting functions for $(t.key)")
        end
    elseif t.kind !== :one
        _bad_model("unknown term")
    end
    return d
end

function _unpack_term(d, context, depth = 0)
    depth < 32 || _bad_model("term nesting exceeds 32 levels")
    d isa AbstractDict && haskey(d, "kind") || _bad_model("term missing kind")
    kind = _model_string(d["kind"])
    if kind == "one"
        _model_fields(d, "kind")
        return constant()
    elseif kind in ("y", "u", "e")
        _model_fields(d, "kind", "channel", "lag")
        ch, lag = _model_int(d["channel"]), _model_int(d["lag"])
        return kind == "u" ? U(lag, ch) : kind == "y" ? Y(lag, ch) : E(lag, ch)
    end
    if kind == "mul"
        _model_fields(d, "kind", "args")
    elseif kind == "basis"
        if haskey(d, "parameters")
            _model_fields(d, "kind", "args", "key", "parameters")
        else
            _model_fields(d, "kind", "args", "key")
        end
    else
        _bad_model("unknown term kind")
    end
    raw = _model_array(d["args"])
    1 <= length(raw) <= 1024 || _bad_model("invalid argument count")
    args = Term[_unpack_term(a, context, depth + 1) for a in raw]
    if kind == "mul"
        length(args) >= 2 && all(t -> !(t.kind in (:one, :mul)), args) ||
            _bad_model("product must contain at least two ungrouped factors")
        return foldl(*, args)
    end
    name = _model_string(d["key"])
    1 <= ncodeunits(name) <= 256 || _bad_model("invalid function key")
    key = Symbol(name)
    haskey(context.registry, key) || _bad_model(
        "provide a trusted function for $name, " *
            "for example registry=Dict($(repr(key)) => f)"
    )
    f = context.registry[key]
    if haskey(d, "parameters")
        params = _model_vector(Float64, d["parameters"])
        1 <= length(params) <= 1024 || _bad_model("invalid parameter count")
        f = BoundMap(f, Tuple(params))
    end
    return basis(key, f, args...)
end

_plain_diagnostics(eq) = eq.rank_range == eq.rank:eq.rank &&
    eq.warnings == _default_warnings(eq.terms, eq.rank)

function _pack_equation(eq, registry, schema)
    d = Dict{String, Any}(
        "terms" => [_pack_term(t, registry) for t in eq.terms],
        "coefficients" => Float64.(eq.coefficients), "selected" => eq.selected,
        "rank" => eq.rank, "condition" => eq.condition, "stop" => String(eq.stop),
        "path" => [
            Dict(
                String(k) => (k === :coefficients ? Float64.(v) : v)
                    for (k, v) in pairs(step)
            ) for step in eq.path
        ]
    )
    if schema == 2
        d["rank_range"] = [first(eq.rank_range), last(eq.rank_range)]
        d["warnings"] = String.(eq.warnings)
    end
    return d
end

function _unpack_equation(T, d, context, schema)
    extra = schema == 2 ? ("rank_range", "warnings") : ()
    _model_fields(d, "terms", "coefficients", "selected", "rank", "condition", "stop", "path", extra...)
    terms = Term[_unpack_term(t, context) for t in _model_array(d["terms"])]
    b = _model_vector(T, d["coefficients"])
    selected = _model_ints(d["selected"])
    rank = _model_int(d["rank"])
    length(terms) == length(b) == length(selected) || _bad_model("equation length mismatch")
    allunique(selected) && all(>(0), selected) || _bad_model("invalid support indices")
    -1 <= rank <= length(b) || _bad_model("rank outside support")
    cond = _model_real(d["condition"]; condition = true)
    stop = _model_string(d["stop"])
    forward = stop in ("budget", "zero_energy", "exact", "exhausted", "threshold", "numerical_failure")
    forward || stop in ("specified", "refined", "rank_deficient", "ridge", "fixed") ||
        _bad_model("invalid stopping reason")
    path = NamedTuple[]
    steps = _model_array(d["path"])
    # Only refinement can carry a forward trace into a different kind of fit.
    isempty(steps) || forward || stop == "refined" ||
        _bad_model("unexpected selection path for $stop")
    (!forward && isempty(steps)) || length(steps) == length(b) || _bad_model("incomplete selection path")
    for (i, s) in enumerate(steps)
        _model_fields(
            s, "index", "err", "rss", "coefficients", "forced", "rank", "condition",
            "pivot", "reduction"
        )
        index, forced, r = _model_int(s["index"]), s["forced"], _model_int(s["rank"])
        c = _model_vector(T, s["coefficients"])
        index == selected[i] && index == _model_int(s["pivot"]) &&
            length(c) == i && forced isa Bool && 0 <= r <= i ||
            _bad_model("inconsistent selection path")
        err, rss, reduction = _model_real(s["err"]), _model_real(s["rss"]), _model_real(s["reduction"])
        min(err, rss, reduction) >= 0 || _bad_model("negative selection statistic")
        push!(
            path, (;
                index, err, rss,
                coefficients = c, forced, rank = r, condition = _model_real(s["condition"]; condition = true),
                pivot = index, reduction,
            )
        )
    end
    # FROLS retains its last accepted fit, even on a numerical stop.
    # A refined model keeps the earlier trace and has new coefficients.
    if forward && !isempty(path)
        final = last(path)
        isequal(final.coefficients, b) && final.rank == rank && isequal(final.condition, cond) ||
            _bad_model("last selection step disagrees with retained fit")
    elseif stop == "refined"
        # Earlier schema-1 writers copied the original fit diagnostics.
        # Validate them above before clearing only the equation-level values.
        rank, cond = -1, NaN
    end
    schema == 1 && return Equation(terms, b, selected, rank, cond, Symbol(stop), path)
    bounds = _model_ints(d["rank_range"])
    length(bounds) == 2 && -1 <= bounds[1] <= rank <= bounds[2] <= length(b) ||
        _bad_model("rank outside its range")
    warnings = _model_strings(d["warnings"])
    allunique(warnings) && all(in(("rank_deficient", "rank_ambiguous", "ill_conditioned", "variation_ignored")), warnings) ||
        _bad_model("unknown equation warning")
    return Equation(terms, b, selected, rank, cond, Symbol(stop), path, bounds[1]:bounds[2], Symbol.(warnings))
end

function _decode_model(d, registry)
    if get(d, "format", nothing) == "NonlinearIdentification.Direct"
        version = _model_int(get(d, "schema_version", nothing))
        version in (1, 2) || _bad_model("unknown direct schema")
        extra = version == 2 ? ("scaling",) : ()
        _model_fields(d, "format", "schema_version", "horizon", "model", extra...)
        m = _unpack_model(d["model"], registry)
        s = if version == 2
            a = _model_fields(d["scaling"], "yunits", "uunits", "ycenter", "ucenter", "yscale", "uscale")
            ChannelScaling(
                m.Ts, copy(m.ynames), copy(m.unames), _model_strings(a["yunits"]),
                _model_strings(a["uunits"]), _model_vector(Float64, a["ycenter"]),
                _model_vector(Float64, a["ucenter"]), _model_vector(Float64, a["yscale"]),
                _model_vector(Float64, a["uscale"])
            )
        end
        # A direct file has exactly one ordinary equation document inside.
        return DirectModel(m, _model_int(d["horizon"]), s)
    end
    get(d, "format", nothing) == _VOLTERRA_FORMAT && return _unpack_volterra(d)
    get(d, "format", nothing) == _BLOCKS_FORMAT && return _unpack_blocks(d)
    return _unpack_model(d, registry)
end

function _unpack_model(d, registry)
    _model_fields(
        d, "format", "schema_version", "numeric_type", "transform", "Ts", "warmup",
        "ynames", "unames", "yunits", "uunits", "availability", "contemporaneous", "equations"
    )
    schema = _model_int(d["schema_version"])
    d["format"] == "NonlinearIdentification" && schema in 1:_MODEL_SCHEMA || _bad_model("unknown schema")
    d["transform"] == "identity" || _bad_model("unknown transform")
    T = d["numeric_type"] == "Float64" ? Float64 :
        d["numeric_type"] == "Float32" ? Float32 : _bad_model("unsupported precision")
    Ts, warmup = _model_real(d["Ts"]), _model_int(d["warmup"])
    Ts > 0 && 0 <= warmup < typemax(Int) || _bad_model("invalid time base")
    yn, un = _model_strings(d["ynames"]), _model_strings(d["unames"])
    yu, uu = _model_strings(d["yunits"]), _model_strings(d["uunits"])
    av, current = _model_strings(d["availability"]), _model_ints(d["contemporaneous"])
    ny, nu = length(yn), length(un)
    raw = _model_array(d["equations"])
    ny > 0 && ny == length(yu) == length(raw) && nu == length(uu) == length(av) ||
        _bad_model("channel count mismatch")
    names = [yn; un]
    allunique(names) && all(n -> !isempty(strip(n)), names) ||
        _bad_model("invalid channel names")
    all(x -> x in ("measured", "scheduled", "forecast"), av) || _bad_model("unknown input availability")
    context = (; registry)
    equations = Equation{T}[_unpack_equation(T, eq, context, schema) for eq in raw]
    model = Model{T}(equations, warmup, Ts, yn, un, yu, uu, Symbol.(av), current)
    # Apply the same regressor, registry, and channel checks used for fitting.
    spec = NARX([eq.terms for eq in equations]; contemporaneous = current)
    _, required = _resolve(spec, model)
    required <= warmup || _bad_model("lag outside initialization window")
    return model
end

"""
    save_model(path, model)

Write a model to a text file (TOML) with its terms, coefficients, units, sampling period, the warnings of its equations and, for a [`DirectModel`](@ref), its scaling. The warnings of [`ELS`](@ref), [`fitiv`](@ref) and
[`fitmap`](@ref) belong to their result and not to the model, so note them separately. An existing file is replaced. The file holds no recorded data and no code: a
function in a [`basis`](@ref) term is saved by its name only. [`load_model`](@ref) reads it.
"""
function save_model(path::AbstractString, model::Union{Model{T}, DirectModel{T}}) where {T}
    m = model isa DirectModel ? model.model : model
    registry = Dict{Symbol, Any}()
    schema = all(_plain_diagnostics, m.equations) ? 1 : _MODEL_SCHEMA
    doc = Dict(
        "format" => "NonlinearIdentification", "schema_version" => schema,
        "numeric_type" => string(T), "transform" => "identity", "Ts" => m.Ts,
        "warmup" => m.warmup, "ynames" => m.ynames, "unames" => m.unames,
        "yunits" => m.yunits, "uunits" => m.uunits, "availability" => String.(m.availability),
        "contemporaneous" => m.contemporaneous,
        "equations" => [_pack_equation(eq, registry, schema) for eq in m.equations]
    )
    if model isa DirectModel
        doc = Dict(
            "format" => "NonlinearIdentification.Direct", "schema_version" => 1,
            "horizon" => model.horizon, "model" => doc
        )
        if !isnothing(model.scaling)
            # Scaling names are reconstructed from the inner model on load.
            # Reject drift now, before discarding the original names.
            _check_scaled(model.scaling, m)
            doc["schema_version"] = 2
            doc["scaling"] = Dict(
                string(k) => getfield(model.scaling, k)
                    for k in (:yunits, :uunits, :ycenter, :ucenter, :yscale, :uscale)
            )
        end
    end
    return _write_model(path, doc, registry)
end

# Read the text back before anything is replaced.
function _write_model(path, doc, registry)
    io = IOBuffer()
    TOML.print(io, doc; sorted = true)
    content = String(take!(io))
    ncodeunits(content) <= _MODEL_LIMIT || _bad_model("model exceeds 64 MiB")
    _decode_model(TOML.parse(content), registry)
    _replace_file(path, content)
    return path
end

# Write beside the destination and rename. A full disk or a stopped process
# then leaves an earlier model whole.
function _replace_file(path, content)
    ispath(path) && !isfile(path) && return write(path, content)
    target = isfile(path) ? realpath(path) : abspath(path)
    # Renaming would also replace a file that must not be written.
    isfile(target) && close(open(target, "r+"))
    part = tempname(dirname(target); cleanup = false)
    return try
        write(part, content)
        isfile(target) && chmod(part, filemode(target) & 0o777)
        Base.Filesystem.rename(part, target)
    finally
        rm(part; force = true)
    end
end

"""
    load_model(path; registry=Dict{Symbol,Any}())

Read a model that [`save_model`](@ref) wrote. If it contains functions of your own, hand them over by name, as in `registry=Dict(:sat => tanh)`. The file can never run code. A file that is damaged, or that names a function
missing in `registry`, is refused.
"""
function load_model(path::AbstractString; registry = Dict{Symbol, Any}())
    filesize(path) <= _MODEL_LIMIT || _bad_model("model exceeds 64 MiB")
    parsed = TOML.tryparsefile(path)
    parsed isa AbstractDict || _bad_model("malformed TOML")
    return _decode_model(parsed, registry)
end
