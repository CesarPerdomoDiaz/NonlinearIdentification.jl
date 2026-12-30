# Split calibration on complete, exchangeable units. Each contributes
# one score, even when it supplies several dependent visits.
struct _RunCalibration{S,L}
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
    training_units::Union{Nothing,Vector{String}}
    calibration_units::Union{Nothing,Vector{String}}
    score_units::Vector{String}
    visits::Int
    # Sources of the split_gaps fragments seen, empty if labels name the units.
    sources::Vector{String}
    # Where in their runs the visits of every unit start, empty if units differ.
    starts::Vector{Int}
    # The first and the last of these samples over all units, for each visit in the order of its start.
    start_ranges::Vector{Tuple{Int,Int}}
end

# A band holds for the part of a run that the calibration scored.
_starts(records) = sort!(Int[d.origin.start for d in records])
function _common_starts(units,indices,records;quiet=false)
    starts = [_starts(records[j] for j in eachindex(records) if indices[j] == i) for i in eachindex(units)]
    a,b = extrema(reduce(vcat,starts))
    # Every unit has the same number of visits.
    ranges = [extrema(s[v] for s in starts) for v in eachindex(first(starts))]
    allequal(starts) && return first(starts),ranges
    quiet || @warn "Calibration units start at different samples of their runs, from $a to $b. The band then holds for new runs that " *
          "are cut by the same rule. For the first samples of a new run, take the first samples of every calibration run."
    Int[],ranges
end
# One visit can be any of those of a unit. All visits together have to start as theirs did. A piece of a used run has had
# its warning already.
function _check_starts(b,records;once=false)
    any(d -> !isempty(intersect(_lineage(d),b.sources)),records) && return
    starts = _starts(records)
    said(x) = join(unique(x)," and ")
    if isempty(b.starts)
        # The units differ, and the calibration said so. A start between theirs can come from the same rule, any other cannot.
        ranges = b.start_ranges
        within(k,(lo,hi)) = lo <= k <= hi
        (length(starts) == length(ranges) ? all(within.(starts,ranges)) : all(k -> any(r -> within(k,r),ranges),starts)) && return
        theirs,held = said(lo == hi ? "$lo" : "$lo to $hi" for (lo,hi) in ranges),"new runs that are cut by the same rule"
    else
        (length(starts) == length(b.starts) ? starts == b.starts : issubset(starts,b.starts)) && return
        theirs,held = said(b.starts),"the same samples of a new run"
    end
    _warn_once("A record starts at sample $(said(starts)) of its run, those of the calibration at $theirs. The band holds for $held. If the record is a run of its own, build it from its signals with Experiment(y, u, Ts).",
        once ? Symbol(objectid(b),_without_prefix(first(records)),starts) : nothing)
end
# A growing prefix `Experiment(d, 1:o)` is the same record. Runs from one table share a source and are not.
_without_prefix(d) = replace(strip(d.id), r"(\[1-[0-9]+\])+$" => "")

# Use the stored level's precision, even if the caller changed the
# ambient precision after constructing it. Converting a Rational directly
# at low precision can round each integer before dividing. With an Int
# denominator, a non-midpoint lies at least half a target ulp divided by
# that denominator from a rounding boundary. One extra word plus a bit
# preserves that side of the midpoint. Exact midpoints are representable.
function _run_fraction(q,level::BigFloat)
    p = precision(level)
    wide = BigFloat(q,RoundNearest;precision=p+8*sizeof(Int)+1)
    BigFloat(wide,RoundNearest;precision=p)
end
_run_fraction(q,level::Rational) = q
_run_fraction(q,level::AbstractFloat) = typeof(level)(q)

function _run_rank(level,n)
    level isa Union{Rational,AbstractFloat} && 0 < level < 1 ||
        throw(ArgumentError("choose a rational or floating level strictly between zero and one"))
    # Compare attainable fractions rather than rounding (n+1)*level at
    # integer boundaries. Convert a fraction only for a floating request.
    k = findfirst(1:n) do i
        q = i // (n+1)
        _run_fraction(q,level) >= level
    end
    isnothing(k) && throw(ArgumentError(
        "$n independent calibration units are too few for this level, use n with n/(n+1) >= level, such as 9 for 9//10"))
    k
end

function _run_unit_label(x)
    x isa Bool && throw(ArgumentError("a Boolean flag is not a unit identifier"))
    _assessment_label(x)
end

function _run_units(labels,records)
    labels isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("supply training_units and calibration_units as vectors or tuples"))
    length(labels) == length(records) || throw(DimensionMismatch("one unit label per record required"))
    String[_run_unit_label(x) for x in labels]
end

# A positive discrepancy can round to zero when its channel scale is huge.
# Reserve score zero for exact equality, including on zero-width bands.
function _run_error(x,y,scale)
    delta = abs(x-y)
    # A finite normalized error may have an unrepresentable numerator
    # for measurements near opposite Float64 limits.
    e = isinf(delta) && isfinite(x) && isfinite(y) ?
        abs(0.5x-0.5y) / (0.5scale) : delta / scale
    iszero(e) && x != y ? nextfloat(0.) : e
end

# Ordered Float64 codes, identifying the two signed zeros. Bisection in
# codes takes at most 64 steps even when a bound is close to cancellation.
_run_code(x) = signbit(x) ? -reinterpret(Int64,-x) : reinterpret(Int64,x)
_run_value(i) = i < 0 ? -reinterpret(Float64,-i) : reinterpret(Float64,i)

function _run_upper(x::Float64,width,scale,radius)
    isnan(x) && return x
    iszero(radius) && return x
    inside(y) = _run_error(x,y,scale) <= radius
    # Invert the actual rounded score. x + radius*scale can be just
    # inside or outside the last admissible measurement.
    y = min(x+width,floatmax(Float64))
    if inside(y)
        z = nextfloat(y)
        inside(z) || return y
        inside(nextfloat(z)) || return z
        lo,hi = _run_code(z),_run_code(Inf)
    else
        inside(prevfloat(y)) && return prevfloat(y)
        lo,hi = _run_code(x),_run_code(y)
    end
    while lo+1 < hi
        mid = Int64((Int128(lo)+hi) >> 1)
        if inside(_run_value(mid))
            lo = mid
        else
            hi = mid
        end
    end
    _run_value(lo)
end

function _run_peak(selection,d)
    model = selection.model
    stop = length(d) - model.horizon
    model.warmup <= stop || throw(ArgumentError("no eligible target in run"))
    peak = 0.0
    # Evaluate exactly the same origin-by-origin forecast as run_interval.
    # A failed forecast makes the whole path a failure, even late in a run.
    for origin in model.warmup:stop
        p = forecast(model,d;origin,limit=selection.limit)
        p.status === :ok || return Inf
        for j in eachindex(p.values)
            e = _run_error(Float64(p.values[j]),Float64(d.y[j,p.target]),selection.scales[j])
            isfinite(e) || return Inf
            peak = max(peak,e)
        end
    end
    peak
end

"""
    calibrate_runs(candidates, training, calibration; horizon, level=9//10,
                   training_units=nothing, calibration_units=nothing,
                   visits=nothing, kwargs...)

Select and refit a direct model with [`compare_direct`](@ref) on training
records alone. Lags count back from the origin, as in [`fitdirect`](@ref), and not
from the target as in `tune`: with past outputs in the equation, a delay of `d` samples
needs every lag from `U(max(1, d-horizon+1))` to `U(d)`.
Additional options such as `preprocess=:standardize`,
`limit` and fixed output `scales` go to that comparison. Freeze the result.
Each of the n calibration units contributes one score, the largest
absolute error divided by its channel scale over all outputs and eligible
rolling targets across its visits. Rank `ceil((n+1)*level)` gives the normalized radius.
Use rational levels for exact rank comparisons. For a floating level the
attainable fractions are compared in the precision of the supplied level.
For a `BigFloat` level, the stored precision and round-to-nearest apply
independently of the current arithmetic settings.

By default each calibration record represents an independent unit. Passing
`groups` alone controls training folds only. Without labels, [`split_gaps`](@ref)
fragments that share a source raise a warning. Labels are taken as given, so
check that no source supplies two groups or units. The band holds for the part of a run that the calibration
scored. If the pieces start at different samples of their runs, as after gaps, it holds only for new runs that are cut by
the same rule, and a warning says so. A record knows where it starts if [`split_gaps`](@ref) or `Experiment(d, samples)` made it.
In a table with several runs that needs the column of the runs. Without it a new run counts from where the clock returns to its first time,
also in the log of a single run. If a logger can restart during a run, say that the run goes on: `split_gaps(...; runs=fill("run 3", n))`.
Any other record counts as starting with its run. Rows that you removed before the import are not seen, also by `split_gaps`: if the first
ones of a run are missing in the table, its first row counts as its start. Leave rows without a reading in, as `NaN` or `missing`. For repeated calibration
visits, pass all three keywords `training_units`, `calibration_units`
and `visits`. Supply one unit ID per record as a string, symbol or integer.
Labels are compared as strings after trimming outer whitespace. Training
folds leave out each entire training unit. Do not also pass `groups`.
Declare a fixed positive number of visits per calibration and future unit.
The training roster can have different visit counts.

Returns a calibration record with the fields `selection`, `level`, `rank`,
`scores`, `radius`, `widths`, `training_ids`, `calibration_ids`,
`availability`, `samples`, `training_units`, `calibration_units`,
`score_units`, `visits`, `sources`, `starts` and `start_ranges`. Its type is internal: read the fields and pass the
object on. `selection` is the [`compare_direct`](@ref) result, `widths` are the
nominal half-widths in output units and `samples` is the common run length.
Use `run_interval` for the inclusive bounds used by the score comparison.
`scores` follow `score_units` in order of first appearance. In grouped mode,
`training_units` and `calibration_units` retain the per-record labels. Otherwise
`sources` lists the runs whose fragments must not return as a fresh run.
`starts` has the first sample of each visit within its run, empty if units differ in that. `start_ranges` has the smallest and the largest over the units, for each visit in the order of its start.
Treat these and the fitted model as read-only. Use [`run_interval`](@ref)
online, [`assess_run`](@ref) for one visit and [`assess_unit`](@ref) for a
complete grouped assessment. In grouped mode pass `unit` to each call.

Fix the protocol, candidate set, level, scales and failure policy in advance.
Use independent training data and exchangeable calibration and future
units under the same visit protocol with equal-length runs. Dependence
within a unit is allowed. Distinct labels cannot certify independence.
The caller must ensure roster completeness and identity. Check the planned
IDs and sample count first. A wholly missing unit or equally truncated
records cannot be detected from the observed records alone. Never drop
or replace a unit after seeing its outcomes.

With finite scores and attainable finite bands the split conformal guarantee is marginal over
calibration and one new unit, simultaneously across its visits, targets
and outputs. It does not apply conditional on an operating regime or after
distribution shift. Failed paths score infinity. An unattainable or
nonfinite radius throws `ArgumentError`. Report these abstentions separately.
In the only test on measured units, battery cells, the band failed twice: it covered too few new
cells of the laboratories that the calibration had used to show what was asked, and almost none of another laboratory
(independent experimental validation). The counts are in `experiments/cells/README.md`.
There is no nominal coverage claim conditional on successful issuance.
"""
function calibrate_runs(candidates::NamedTuple,training,calibration;
                        horizon,level=9//10,training_units=nothing,
                        calibration_units=nothing,visits=nothing,kwargs...)
    train,cal = _records(training),_records(calibration)
    records = _records(vcat(train,cal))
    train_ids = String[strip(d.id) for d in train]
    cal_ids = String[strip(d.id) for d in cal]
    allunique(vcat(train_ids,cal_ids)) ||
        throw(ArgumentError("record IDs must remain unique after trimming whitespace"))
    samples = length(first(cal))
    if !all(d -> length(d) == samples,cal)
        shortest,longest = extrema(length,cal)
        throw(ArgumentError("calibration runs have $shortest to $longest samples, " *
            "cut all to a common length with Experiment(d, 1:$shortest). Take one piece of each run, from the same sample on " *
            "if you can, or label the pieces"))
    end
    grouped = !isnothing(training_units) || !isnothing(calibration_units) || !isnothing(visits)
    if grouped
        visits isa Integer && !(visits isa Bool) && 1 <= visits <= length(cal) ||
            throw(ArgumentError("prespecify a positive visit count per calibration unit"))
        haskey(kwargs,:groups) && throw(ArgumentError("training_units already defines the folds"))
        tr = _run_units(training_units,train)
        ca = _run_units(calibration_units,cal)
        isdisjoint(tr,ca) || throw(ArgumentError("training and calibration units overlap"))
        units = unique(ca)
        position = Dict(u => i for (i,u) in enumerate(units))
        indices = [position[u] for u in ca]
        counts = zeros(Int,length(units))
        for i in indices
            counts[i] += 1
        end
        all(==(visits),counts) || throw(ArgumentError("each calibration unit needs exactly $visits visits"))
    else
        tr = ca = nothing
        units = copy(cal_ids)
        indices = eachindex(cal)
        visits = 1
    end
    k = _run_rank(level,length(units))
    shared = String[]
    if !grouped
        # Training folds are checked in compare_direct. Labels for those folds
        # say nothing about the independence of a calibration record.
        shared = intersect(_shared_sources(records),_all_sources(cal))
        _warn_fragments(shared,"Calibration units must be independent of each other and of training. Pass training_units, calibration_units and visits.")
    end
    # Pieces of one run start at different samples of it. That is said already.
    starts,start_ranges = _common_starts(units,indices,cal;quiet=!isempty(shared))
    selection = grouped ? compare_direct(candidates,train;horizon,groups=tr,kwargs...) :
                          compare_direct(candidates,train;horizon,kwargs...)
    isnothing(selection.model) && throw(ArgumentError("no successful training fit"))
    scores = zeros(length(units))
    for (i,d) in zip(indices,cal)
        scores[i] = max(scores[i],_run_peak(selection,d))
    end
    radius = partialsort(copy(scores),k)
    widths = Float64[radius * s for s in selection.scales]
    all(isfinite,widths) || throw(ArgumentError("cannot issue finite widths at this rank"))
    _RunCalibration(selection,level,k,scores,radius,widths,train_ids,cal_ids,
                    copy(first(records).availability),samples,tr,ca,units,Int(visits),
                    grouped ? String[] : _all_sources(records),starts,start_ranges)
end

function _fresh_unit(b,unit)
    if isnothing(b.training_units)
        isnothing(unit) || throw(ArgumentError("unit labels require grouped calibration"))
        return nothing
    end
    isnothing(unit) && throw(ArgumentError("identify the fresh unit explicitly"))
    label = _run_unit_label(unit)
    (label in b.training_units || label in b.score_units) &&
        throw(ArgumentError("use a unit outside training and calibration"))
    label
end

function _fresh_run(b,d;once=false)
    id = strip(d.id)
    (id in b.training_ids || id in b.calibration_ids) &&
        throw(ArgumentError("use a fresh record with a distinct ID"))
    d.availability == b.availability || throw(ArgumentError("input availability changed"))
    _warn_fragments(intersect(_lineage(d),b.sources),
        "The fresh run must be independent of training and calibration, or its coverage looks too good."; once=once ? Symbol(objectid(b),_without_prefix(d),:used) : nothing)
end

"""
    assess_run(band, d::Experiment; unit=nothing)

Assess one fresh, complete run using a frozen [`calibrate_runs`](@ref)
result. Returns the fields `id`, `score`, `covered` and `failed`.
A single missed target misses the run. A forecast failure counts
as a miss and sets `failed=true`. Keep assessment runs out of model tuning.
A [`split_gaps`](@ref) fragment of a training or calibration run is not fresh.
Without unit labels it raises a warning here and in [`run_interval`](@ref).
With labels this is not checked, because the label states where the record belongs.
A piece that starts at another sample of its run than the calibration pieces raises a warning in both cases.
Grouped calibration requires the fresh `unit` label. This diagnostic covers
one visit only. Use [`assess_unit`](@ref) to score all visits jointly.
"""
function assess_run(b::_RunCalibration,d::Experiment;unit=nothing)
    _fresh_unit(b,unit)
    _fresh_run(b,d)
    _check_starts(b,[d])
    length(d) == b.samples || throw(ArgumentError(
        "expected a run of $(b.samples) samples as in the calibration, got $(length(d))"))
    score = _run_peak(b.selection,d)
    (;id=d.id,score,covered=score <= b.radius,failed=!isfinite(score))
end

"""
    assess_unit(band, records; unit)

Assess a complete fresh unit using a grouped [`calibrate_runs`](@ref)
result. Pass the declared number of equal-length visits with distinct
acquisition IDs and a fresh unit ID. The caller must ensure all records
belong to this unit and follow the planned visit protocol. Returns the
fields `unit`, `ids`, `scores`, `score`, `covered` and `failed`. The IDs and
`scores` follow the input order, `score` is the maximum and `covered` holds
for all visits jointly. Any failed path scores infinity.
Incomplete units raise an error. Report missing visits separately.
"""
function assess_unit(b::_RunCalibration,records;unit=nothing)
    isnothing(b.training_units) && throw(ArgumentError("assess_unit requires grouped calibration"))
    label = _fresh_unit(b,unit)
    ds = _records(records)
    length(ds) == b.visits || throw(ArgumentError("supply exactly $(b.visits) visits"))
    ids = String[strip(d.id) for d in ds]
    allunique(ids) || throw(ArgumentError("visit IDs must remain unique after trimming whitespace"))
    for d in ds
        _fresh_run(b,d)
        length(d) == b.samples || throw(ArgumentError(
            "expected visits of $(b.samples) samples as in the calibration, got $(length(d))"))
    end
    _check_starts(b,ds)
    scores = Float64[_run_peak(b.selection,d) for d in ds]
    score = maximum(scores)
    (;unit=label,ids,scores,score,covered=score <= b.radius,failed=!isfinite(score))
end

"""
    run_interval(band, d::Experiment; origin=length(d), unit=nothing)

Forecast one target of a fresh run from the prefix through `origin` using
a [`calibrate_runs`](@ref) result. Pass a prefix with the fresh record ID
or specify an origin in the full record. Returns the
fields `values`, `origin`, `target`, `horizon`, `status`, `reason`, `lower` and
`upper`: a [`forecast`](@ref) result and its bounds in original units. Inspect `status` first.
A failed forecast yields NaN bounds. The target must lie in the planned run.
The inclusive bounds invert the same Float64 error calculation as
[`assess_run`](@ref). Rounding can move the endpoints away from the
forecast plus or minus `band.widths`, especially near cancellation.
Grouped calibration requires the fresh `unit` label for this visit.
"""
function run_interval(b::_RunCalibration,d::Experiment;origin::Integer=length(d),unit=nothing)
    _fresh_unit(b,unit)
    # Called for one origin after the other, also with a longer and longer prefix. One warning for each run and band is enough.
    _fresh_run(b,d;once=true)
    _check_starts(b,[d];once=true)
    m = b.selection.model
    length(d) <= b.samples && !(origin isa Bool) &&
        m.warmup <= origin <= min(length(d),b.samples-m.horizon) ||
        throw(ArgumentError("the band holds for runs of $(b.samples) samples and origins from $(m.warmup) to " *
            "$(b.samples-m.horizon), got a record of $(length(d)) and the origin $origin"))
    p = forecast(m,d;origin,limit=b.selection.limit)
    lower,upper = similar(b.widths),similar(b.widths)
    for j in eachindex(p.values)
        x = Float64(p.values[j])
        w,s = b.widths[j],b.selection.scales[j]
        lower[j] = -_run_upper(-x,w,s,b.radius)
        upper[j] = _run_upper(x,w,s,b.radius)
    end
    (;p...,lower,upper)
end
