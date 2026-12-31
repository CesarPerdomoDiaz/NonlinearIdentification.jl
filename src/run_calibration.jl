# Split calibration on complete, exchangeable units. Each contributes
# one score, even when it supplies several dependent visits.
struct _RunCalibration{S, L}
    selection::S
    level::L
    rank::Int
    scores::Vector{Float64}
    radius::Float64
    widths::Vector{Float64}
    training_ids::Vector{String}
    calibration_ids::Vector{String}
    availability::Vector{Symbol}
    samples::Int
    training_units::Union{Nothing, Vector{String}}
    calibration_units::Union{Nothing, Vector{String}}
    score_units::Vector{String}
    visits::Int
    # Sources of the split_gaps fragments seen, empty if labels name the units.
    sources::Vector{String}
    # Where in their runs the visits of every unit start, empty if units differ.
    starts::Vector{Int}
    # The first and the last of these samples over all units, for each visit in the order of its start.
    start_ranges::Vector{Tuple{Int, Int}}
end

# A band holds for the part of a run that the calibration scored.
_starts(records) = sort!(Int[d.origin.start for d in records])
function _common_starts(units, indices, records; quiet = false)
    starts = [_starts(records[j] for j in eachindex(records) if indices[j] == i) for i in eachindex(units)]
    a, b = extrema(reduce(vcat, starts))
    # Every unit has the same number of visits.
    ranges = [extrema(s[v] for s in starts) for v in eachindex(first(starts))]
    allequal(starts) && return first(starts), ranges
    quiet || @warn "Calibration units start at different samples of their runs, from $a to $b. The band then holds for new runs that " *
        "are cut by the same rule. For the first samples of a new run, take the first samples of every calibration run."
    return Int[], ranges
end
# One visit can be any of those of a unit. All visits together have to start as theirs did. A piece of a used run has had
# its warning already.
function _check_starts(b, records; once = false)
    any(d -> !isempty(intersect(_lineage(d), b.sources)), records) && return
    starts = _starts(records)
    said(x) = join(unique(x), " and ")
    if isempty(b.starts)
        # The units differ, and the calibration said so. A start between theirs can come from the same rule, any other cannot.
        ranges = b.start_ranges
        within(k, (lo, hi)) = lo <= k <= hi
        (length(starts) == length(ranges) ? all(within.(starts, ranges)) : all(k -> any(r -> within(k, r), ranges), starts)) && return
        theirs, held = said(lo == hi ? "$lo" : "$lo to $hi" for (lo, hi) in ranges), "new runs that are cut by the same rule"
    else
        (length(starts) == length(b.starts) ? starts == b.starts : issubset(starts, b.starts)) && return
        theirs, held = said(b.starts), "the same samples of a new run"
    end
    return _warn_once(
        "A record starts at sample $(said(starts)) of its run, those of the calibration at $theirs. The band holds for $held. If the record is a run of its own, build it from its signals with Experiment(y, u, Ts).",
        once ? Symbol(objectid(b), _without_prefix(first(records)), starts) : nothing
    )
end
# A growing prefix `Experiment(d, 1:o)` is the same record. Runs from one table share a source and are not.
_without_prefix(d) = replace(strip(d.id), r"(\[1-[0-9]+\])+$" => "")

# Use the stored level's precision, even if the caller changed the
# ambient precision after constructing it. Converting a Rational directly
# at low precision can round each integer before dividing. With an Int
# denominator, a non-midpoint lies at least half a target ulp divided by
# that denominator from a rounding boundary. One extra word plus a bit
# preserves that side of the midpoint. Exact midpoints are representable.
function _run_fraction(q, level::BigFloat)
    p = precision(level)
    wide = BigFloat(q, RoundNearest; precision = p + 8 * sizeof(Int) + 1)
    return BigFloat(wide, RoundNearest; precision = p)
end
_run_fraction(q, level::Rational) = q
_run_fraction(q, level::AbstractFloat) = typeof(level)(q)

function _run_rank(level, n)
    level isa Union{Rational, AbstractFloat} && 0 < level < 1 ||
        throw(ArgumentError("choose a rational or floating level strictly between zero and one"))
    # Compare attainable fractions rather than rounding (n+1)*level at
    # integer boundaries. Convert a fraction only for a floating request.
    k = findfirst(1:n) do i
        q = i // (n + 1)
        _run_fraction(q, level) >= level
    end
    isnothing(k) && throw(
        ArgumentError(
            "$n independent calibration units are too few for this level, use n with n/(n+1) >= level, such as 9 for 9//10"
        )
    )
    return k
end

function _run_unit_label(x)
    x isa Bool && throw(ArgumentError("a Boolean flag is not a unit identifier"))
    return _assessment_label(x)
end

function _run_units(labels, records)
    labels isa Union{AbstractVector, Tuple} ||
        throw(ArgumentError("supply training_units and calibration_units as vectors or tuples"))
    length(labels) == length(records) || throw(DimensionMismatch("one unit label per record required"))
    return String[_run_unit_label(x) for x in labels]
end

# A positive discrepancy can round to zero when its channel scale is huge.
# Reserve score zero for exact equality, including on zero-width bands.
function _run_error(x, y, scale)
    delta = abs(x - y)
    # A finite normalized error may have an unrepresentable numerator
    # for measurements near opposite Float64 limits.
    e = isinf(delta) && isfinite(x) && isfinite(y) ?
        abs(0.5x - 0.5y) / (0.5scale) : delta / scale
    return iszero(e) && x != y ? nextfloat(0.0) : e
end

# Ordered Float64 codes, identifying the two signed zeros. Bisection in
# codes takes at most 64 steps even when a bound is close to cancellation.
_run_code(x) = signbit(x) ? -reinterpret(Int64, -x) : reinterpret(Int64, x)
_run_value(i) = i < 0 ? -reinterpret(Float64, -i) : reinterpret(Float64, i)

function _run_upper(x::Float64, width, scale, radius)
    isnan(x) && return x
    iszero(radius) && return x
    inside(y) = _run_error(x, y, scale) <= radius
    # Invert the actual rounded score. x + radius*scale can be just
    # inside or outside the last admissible measurement.
    y = min(x + width, floatmax(Float64))
    if inside(y)
        z = nextfloat(y)
        inside(z) || return y
        inside(nextfloat(z)) || return z
        lo, hi = _run_code(z), _run_code(Inf)
    else
        inside(prevfloat(y)) && return prevfloat(y)
        lo, hi = _run_code(x), _run_code(y)
    end
    while lo + 1 < hi
        mid = Int64((Int128(lo) + hi) >> 1)
        if inside(_run_value(mid))
            lo = mid
        else
            hi = mid
        end
    end
    return _run_value(lo)
end

function _run_peak(selection, d)
    model = selection.model
    stop = length(d) - model.horizon
    model.warmup <= stop || throw(ArgumentError("no eligible target in run"))
    peak = 0.0
    # Evaluate exactly the same origin-by-origin forecast as run_interval.
    # A failed forecast makes the whole path a failure, even late in a run.
    for origin in model.warmup:stop
        p = forecast(model, d; origin, limit = selection.limit)
        p.status === :ok || return Inf
        for j in eachindex(p.values)
            e = _run_error(Float64(p.values[j]), Float64(d.y[j, p.target]), selection.scales[j])
            isfinite(e) || return Inf
            peak = max(peak, e)
        end
    end
    return peak
end

"""
    calibrate_runs(candidates, training, calibration; horizon, level=9//10, training_units=nothing,
                   calibration_units=nothing, visits=nothing, kwargs...)

Make a band around the forecasts of a direct model that contains a complete new run with probability `level`. The model is chosen and fitted on `training` alone, with [`compare_direct`](@ref).
Then every calibration run contributes its largest error, and the band is as wide as the `ceil((n + 1) * level)`-th smallest of these `n` numbers (split conformal prediction).

# Keywords
- `level`: best as a fraction such as `9//10`. It needs at least `level / (1 - level)` calibration units, 9 for 90 % and 19 for 95 %.
- `calibration_units`, `training_units` and `visits`: if each machine was recorded several times, give one machine label for each recording and the number of recordings per machine. A machine then counts once.
- `horizon`, `preprocess`, `scales`, `limit` and all others go to [`compare_direct`](@ref).

# Result
Print it for a summary. It has the fields `selection` (the comparison with the model), `level`, `rank`, `scores`, `radius`, `widths` (half of the width for each output), `training_ids`, `calibration_ids`,
`availability`, `samples` (the length of a run), `training_units`, `calibration_units`, `score_units`, `visits`, `sources`, `starts` and `start_ranges`. Use it with [`run_interval`](@ref),
[`assess_run`](@ref) and [`assess_unit`](@ref).

# When it holds
- The calibration runs and the new one are of the same kind and equally long, and no run is a piece of another one. Pieces of one run, or pieces that start at different points, raise a warning.
- Nothing was changed after a look at the calibration runs, and no failed run was dropped. A forecast that breaks off counts as an infinite error.
- The probability is an average over calibrations and new runs. It does not hold for a special kind of run, and not after conditions have changed.

In our only test on real devices, battery cells, a 90 % band covered 114 of 140 new cells and 1 of 54 in another laboratory (independent experimental validation, see
[the study](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/cells/README.md)).
"""
function calibrate_runs(
        candidates::NamedTuple, training, calibration;
        horizon, level = 9 // 10, training_units = nothing,
        calibration_units = nothing, visits = nothing, kwargs...
    )
    train, cal = _records(training), _records(calibration)
    records = _records(vcat(train, cal))
    train_ids = String[strip(d.id) for d in train]
    cal_ids = String[strip(d.id) for d in cal]
    allunique(vcat(train_ids, cal_ids)) ||
        throw(ArgumentError("record IDs must remain unique after trimming whitespace"))
    samples = length(first(cal))
    if !all(d -> length(d) == samples, cal)
        shortest, longest = extrema(length, cal)
        throw(
            ArgumentError(
                "calibration runs have $shortest to $longest samples, " *
                    "cut all to a common length with Experiment(d, 1:$shortest). Take one piece of each run, from the same sample on " *
                    "if you can, or label the pieces"
            )
        )
    end
    grouped = !isnothing(training_units) || !isnothing(calibration_units) || !isnothing(visits)
    if grouped
        visits isa Integer && !(visits isa Bool) && 1 <= visits <= length(cal) ||
            throw(ArgumentError("prespecify a positive visit count per calibration unit"))
        haskey(kwargs, :groups) && throw(ArgumentError("training_units already defines the folds"))
        tr = _run_units(training_units, train)
        ca = _run_units(calibration_units, cal)
        isdisjoint(tr, ca) || throw(ArgumentError("training and calibration units overlap"))
        units = unique(ca)
        position = Dict(u => i for (i, u) in enumerate(units))
        indices = [position[u] for u in ca]
        counts = zeros(Int, length(units))
        for i in indices
            counts[i] += 1
        end
        all(==(visits), counts) || throw(ArgumentError("each calibration unit needs exactly $visits visits"))
    else
        tr = ca = nothing
        units = copy(cal_ids)
        indices = eachindex(cal)
        visits = 1
    end
    k = _run_rank(level, length(units))
    shared = String[]
    if !grouped
        # Training folds are checked in compare_direct. Labels for those folds
        # say nothing about the independence of a calibration record.
        shared = intersect(_shared_sources(records), _all_sources(cal))
        _warn_fragments(shared, "Calibration units must be independent of each other and of training. Pass training_units, calibration_units and visits.")
    end
    # Pieces of one run start at different samples of it. That is said already.
    starts, start_ranges = _common_starts(units, indices, cal; quiet = !isempty(shared))
    selection = grouped ? compare_direct(candidates, train; horizon, groups = tr, kwargs...) :
        compare_direct(candidates, train; horizon, kwargs...)
    isnothing(selection.model) && throw(ArgumentError("no successful training fit"))
    scores = zeros(length(units))
    for (i, d) in zip(indices, cal)
        scores[i] = max(scores[i], _run_peak(selection, d))
    end
    radius = partialsort(copy(scores), k)
    widths = Float64[radius * s for s in selection.scales]
    all(isfinite, widths) || throw(ArgumentError("cannot issue finite widths at this rank"))
    return _RunCalibration(
        selection, level, k, scores, radius, widths, train_ids, cal_ids,
        copy(first(records).availability), samples, tr, ca, units, Int(visits),
        grouped ? String[] : _all_sources(records), starts, start_ranges
    )
end

function _fresh_unit(b, unit)
    if isnothing(b.training_units)
        isnothing(unit) || throw(ArgumentError("unit labels require grouped calibration"))
        return nothing
    end
    isnothing(unit) && throw(ArgumentError("identify the fresh unit explicitly"))
    label = _run_unit_label(unit)
    (label in b.training_units || label in b.score_units) &&
        throw(ArgumentError("use a unit outside training and calibration"))
    return label
end

function _fresh_run(b, d; once = false)
    id = strip(d.id)
    (id in b.training_ids || id in b.calibration_ids) &&
        throw(ArgumentError("use a fresh record with a distinct ID"))
    d.availability == b.availability || throw(ArgumentError("input availability changed"))
    return _warn_fragments(
        intersect(_lineage(d), b.sources),
        "The fresh run must be independent of training and calibration, or its coverage looks too good."; once = once ? Symbol(objectid(b), _without_prefix(d), :used) : nothing
    )
end

"""
    assess_run(band, d::Experiment; unit=nothing)

Did a complete new recording stay inside the band of [`calibrate_runs`](@ref)? Returns the fields `id`, `score`, `covered` and `failed`. One sample outside is enough for `covered=false`, and so is a forecast that broke
off. `score` is the largest scaled error, to compare with `band.radius`.

The recording must not have been used for the band, and it must be as long as the calibration runs. A warning comes if it looks like a piece of a run that was used, or starts at another point of its run. If the band was
made with labels of machines, `unit` is the label of the new one. This covers one recording, [`assess_unit`](@ref) all recordings of a machine.
"""
function assess_run(b::_RunCalibration, d::Experiment; unit = nothing)
    _fresh_unit(b, unit)
    _fresh_run(b, d)
    _check_starts(b, [d])
    length(d) == b.samples || throw(
        ArgumentError(
            "expected a run of $(b.samples) samples as in the calibration, got $(length(d))"
        )
    )
    score = _run_peak(b.selection, d)
    return Report(:assess_run, (; id = d.id, score, covered = score <= b.radius, failed = !isfinite(score)))
end

"""
    assess_unit(band, records; unit)

Did all recordings of a new machine stay inside the band? For a band from [`calibrate_runs`](@ref) with labels of machines. Give as many recordings as each calibration machine had, and the label `unit` of the new one.

Returns the fields `unit`, `ids`, `scores`, `score`, `covered` and `failed`. `score` is the largest of the `scores`, and `covered` holds only if every recording stayed inside. If a recording is missing, report that instead.
"""
function assess_unit(b::_RunCalibration, records; unit = nothing)
    isnothing(b.training_units) && throw(ArgumentError("assess_unit requires grouped calibration"))
    label = _fresh_unit(b, unit)
    ds = _records(records)
    length(ds) == b.visits || throw(ArgumentError("supply exactly $(b.visits) visits"))
    ids = String[strip(d.id) for d in ds]
    allunique(ids) || throw(ArgumentError("visit IDs must remain unique after trimming whitespace"))
    for d in ds
        _fresh_run(b, d)
        length(d) == b.samples || throw(
            ArgumentError(
                "expected visits of $(b.samples) samples as in the calibration, got $(length(d))"
            )
        )
    end
    _check_starts(b, ds)
    scores = Float64[_run_peak(b.selection, d) for d in ds]
    score = maximum(scores)
    return Report(:assess_unit, (; unit = label, ids, scores, score, covered = score <= b.radius, failed = !isfinite(score)))
end

"""
    run_interval(band, d::Experiment; origin=length(d), unit=nothing)

One forecast with its limits, from a band of [`calibrate_runs`](@ref). `d` is the new recording so far, or a complete one with the start of the forecast in `origin`. If the band was made with labels of machines, `unit` is
the label of the new one.

Returns the fields `values`, `origin`, `target`, `horizon`, `status`, `reason`, `lower` and `upper`, in the units of the outputs. Check that `status` is `:ok` first. The band holds for the whole run at once, so it is wider than
one for a single forecast.
"""
function run_interval(b::_RunCalibration, d::Experiment; origin::Integer = length(d), unit = nothing)
    _fresh_unit(b, unit)
    # Called for one origin after the other, also with a longer and longer prefix. One warning for each run and band is enough.
    _fresh_run(b, d; once = true)
    _check_starts(b, [d]; once = true)
    m = b.selection.model
    length(d) <= b.samples && !(origin isa Bool) &&
        m.warmup <= origin <= min(length(d), b.samples - m.horizon) ||
        throw(
        ArgumentError(
            "the band holds for runs of $(b.samples) samples and origins from $(m.warmup) to " *
                "$(b.samples - m.horizon), got a record of $(length(d)) and the origin $origin"
        )
    )
    p = forecast(m, d; origin, limit = b.selection.limit)
    lower, upper = similar(b.widths), similar(b.widths)
    for j in eachindex(p.values)
        x = Float64(p.values[j])
        w, s = b.widths[j], b.selection.scales[j]
        lower[j] = -_run_upper(-x, w, s, b.radius)
        upper[j] = _run_upper(x, w, s, b.radius)
    end
    return Report(:run_interval, (; p..., lower, upper))
end
