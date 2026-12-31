# How coarse the recorded signals are, which a scaling or a wider type hides. `y` and `u` have the
# spacing of the numbers in which each channel came, relative to their size. A scaling has taken `ylevel`
# and `ulevel` off the channels, in units of their spread. Zeros and numbers below the smallest normal one are
# rounded by half the smallest step, as if they were that normal number. `yfloor` and `ufloor` have it, in the
# units of the record, for channels that hold such numbers. `ysmall` and `usmall` have the smallest number other than
# zero that the recording showed, also in a part that has been cut off, if it is below the smallest normal one of
# any type. Vectors that have nothing to say are empty. `start` is the sample of its run at which the record starts. It is
# one unless a cut or `split_gaps` knows better.
struct _Origin
    y::Vector{Float64}
    u::Vector{Float64}
    ylevel::Vector{Float64}
    ulevel::Vector{Float64}
    yfloor::Vector{Float64}
    ufloor::Vector{Float64}
    ysmall::Vector{Float64}
    usmall::Vector{Float64}
    start::Int
end
_Origin(y, u, ylevel, ulevel, yfloor, ufloor, ysmall, usmall) = _Origin(y, u, ylevel, ulevel, yfloor, ufloor, ysmall, usmall, 1)
_starting(o::_Origin, start) = _Origin(o.y, o.u, o.ylevel, o.ulevel, o.yfloor, o.ufloor, o.ysmall, o.usmall, start)
_Origin(y, u) = _Origin(_spacings(y), _spacings(u), Float64[], Float64[], _floors(y), _floors(u), _smalls(y), _smalls(u))
_floor(v) = 0.0
_floor(v::Union{Float16, Float32, Float64}) = iszero(v) || issubnormal(v) ? Float64(floatmin(v)) : 0.0
# Other types become Float64 here, with that rounding.
_floor(v::AbstractFloat) = !iszero(v) && issubnormal(Float64(v)) ? floatmin(Float64) : 0.0
# Rows that hold no number are still among them when `split_gaps` asks.
_least(v) = Inf
_least(v::Real) = isnan(v) || iszero(Float64(v)) ? Inf : abs(Float64(v))
_smalls(x) = any(v -> _least(v) < floatmin(Float16), x) ? Float64[minimum(_least, row) for row in eachrow(x)] : Float64[]
_floors(x) = any(v -> _floor(v) > 0, x) ? Float64[maximum(_floor, row) for row in eachrow(x)] : Float64[]
# Whole numbers, and types wider than Float64, count as Float64.
_spacing(::Type{T}) where {T} = Base.nonmissingtype(T) <: Union{Float16, Float32} && Base.nonmissingtype(T) !== Union{} ?
    Float64(eps(Base.nonmissingtype(T))) : eps()
_spacings(x::AbstractMatrix{T}) where {T} = isconcretetype(Base.nonmissingtype(T)) ? fill(_spacing(T), size(x, 1)) :
    [maximum(v -> _spacing(typeof(v)), row; init = eps()) for row in eachrow(x)]

# One matrix for the columns of a table, in which every number keeps its type. Promotion would round counts and
# ratios beside `Float32`, and hide in what precision the other channels came.
function _join_channels(columns)
    all(c -> c isa AbstractVector, columns) || throw(ArgumentError("a column of a table must hold one number in each row"))
    n = length(first(columns))
    all(c -> length(c) == n, columns) || throw(DimensionMismatch("the columns of a table need the same number of rows"))
    x = Matrix{Union{map(eltype, columns)...}}(undef, length(columns), n)
    foreach((i, c) -> _set_channel!(x, i, c), eachindex(columns), columns)
    return x
end
function _set_channel!(x, i, column)
    for (j, v) in enumerate(column)
        x[i, j] = v
    end
    return
end

"""
    Experiment(y, u, Ts; id="record", ynames=nothing, yunits=nothing, unames=nothing, uunits=nothing,
               orientation=:channels, timestamps=nothing, availability=nothing, atol=0)

One uninterrupted recording: the output `y`, the input `u` and the time `Ts` between two samples in seconds. Use vectors for one channel and matrices with one channel per row for several. Without an input
pass `nothing`. The numbers are copied.

# Keywords
- `id`: a different one for each recording.
- `ynames`, `yunits`, `unames`, `uunits`: names and units, one for each channel.
- `orientation=:samples`: the matrices have one channel per *column*, as from a table or MATLAB.
- `timestamps`: the time of each sample in seconds. A gap is an error here, and [`split_gaps`](@ref) cuts at gaps. `atol` is the tolerance of the clock in seconds, less than half a period. Count from the start of the
  recording, since seconds since 1970 are too coarse for fast signals.
- `availability`: `:measured` (the default), `:scheduled` or `:forecast` for each input, a note about its origin.
"""
struct Experiment{T <: Union{Float32, Float64}}
    y::Matrix{T}
    u::Matrix{T}
    Ts::Float64
    id::String
    ynames::Vector{String}
    unames::Vector{String}
    yunits::Vector{String}
    uunits::Vector{String}
    availability::Vector{Symbol}
    timestamps::Vector{Float64}
    atol::Float64
    origin::_Origin
end
Experiment(y::Matrix, u::Matrix, Ts, id, ynames, unames, yunits, uunits, availability, timestamps, atol) =
    Experiment(y, u, Ts, id, ynames, unames, yunits, uunits, availability, timestamps, atol, _Origin(y, u))

"""
    History

Initial measured outputs and channel metadata, detached from the source
record. Create one with [`prefix`](@ref) and pass it to [`simulate`](@ref).
"""
struct History{T <: Union{Float32, Float64}}
    y::Matrix{T}
    Ts::Float64
    id::String
    ynames::Vector{String}
    unames::Vector{String}
    yunits::Vector{String}
    uunits::Vector{String}
    availability::Vector{Symbol}
    timestamps::Vector{Float64}
    t0::Float64
end

Base.length(d::Union{Experiment, History}) = size(d.y, 2)

function _record_matrix(x, orientation = :channels)
    orientation in (:channels, :samples) ||
        throw(ArgumentError("choose orientation=:channels or :samples"))
    x isa AbstractVector && return reshape(x isa Vector ? x : collect(x), 1, :)
    x isa AbstractMatrix || throw(ArgumentError("expected a vector or matrix. For a table use from_table"))
    orientation === :channels && x isa Matrix && return x
    return orientation === :channels ? Matrix(x) : permutedims(x)
end

# A table column or a MATLAB vector arrives as an n x 1 matrix, which the
# default orientation reads as one sample of n channels. That is a valid
# record, so never transpose it silently. Name the keyword in later errors.
const _ORIENTATION_HINT = ". Check the shape of the matrices: one channel per row is the default, " *
    "one sample per row needs orientation=:samples"
_tall(x, orientation) = orientation === :channels && x isa AbstractMatrix && size(x, 1) > size(x, 2)
_orientation_hint(y, u, orientation) = _tall(y, orientation) || _tall(u, orientation) ? _ORIENTATION_HINT : ""
# A forecast needs only the last few samples, so a record with 3 outputs and 2
# samples is normal. A transposed recording has far more channels than that.
function _warn_transposed(ny, n)
    ny > max(n, 20) &&
        @warn "This recording has $ny outputs and only $n sample$(n == 1 ? "" : "s")" * _ORIENTATION_HINT maxlog = 3
    return nothing
end
_orientation_hint(ds) = any(d -> max(size(d.y, 1), size(d.u, 1)) > length(d), ds) ? _ORIENTATION_HINT : ""

# These columns can never become a signal. Report them before the general check
# for finite values, whose advice would drop every row.
function _check_elements(x, name)
    (isempty(x) || eltype(x) <: Union{Real, Missing}) && return nothing
    any(v -> v isa Union{AbstractArray, Tuple}, x) && throw(
        ArgumentError(
            "$name must be a vector of numbers or one matrix. Use stack(signals; dims=1) to join a list of channels " *
                "and stack(samples) to join a list of samples"
        )
    )
    any(v -> v isa AbstractString, x) && !any(v -> v isa Real, x) && throw(
        ArgumentError(
            "$name are text. Convert them to numbers first, as in parse.(Float64, x), or something.(tryparse.(Float64, x), NaN) if cells such as n/a are among them"
        )
    )
    k = any(v -> v isa Real, x) ? nothing : findfirst(v -> !(v isa Union{Missing, Nothing}), x)
    isnothing(k) || throw(ArgumentError("$name are of type $(typeof(x[k])). A signal needs real numbers"))
    return nothing
end

_record_finite(x) = x isa Real && isfinite(x) && isfinite(Float64(x))

# A finite nonzero sample must not silently become a known zero on import.
# Keep clocks and tolerances on their own validation path.
_record_signal(x) = false
_record_signal(x::Union{Float32, Float64}) = isfinite(x)
function _record_signal(x::Real)
    v = Float64(x)
    return isfinite(x) && isfinite(v) && (iszero(x) || !iszero(v))
end

function _check_period(Ts)
    Ts isa Real || throw(ArgumentError("give the sampling period as a number of seconds, for example 0.5, not as $(typeof(Ts))"))
    return !(Ts isa Bool) && _record_finite(Ts) && Float64(Ts) > 0 ||
        throw(ArgumentError("sampling period must be positive and finite"))
end

# A keyword of another function would otherwise end in a MethodError about
# an internal one.
function _check_keywords(f, allowed, given, hint)
    for name in keys(given)
        name in allowed || throw(ArgumentError("$f has no keyword `$name`. It takes $(join(allowed, ", ")). $hint"))
    end
    return
end

function _record_arrays(y, u, Ts, timestamps, orientation, atol)
    _check_period(Ts)
    dt = Float64(Ts)
    !(atol isa Bool) && _record_finite(atol) && 0 <= atol < dt / 2 ||
        throw(ArgumentError("time tolerance must be nonnegative and below half a sample"))
    Ydata = _record_matrix(y, orientation)
    _check_elements(Ydata, "outputs")
    n = size(Ydata, 2)
    isempty(Ydata) && throw(ArgumentError("a record requires outputs and samples"))
    Udata = isnothing(u) ? similar(Ydata, 0, n) : _record_matrix(u, orientation)
    _check_elements(Udata, "inputs")
    size(Udata, 2) == n || throw(
        DimensionMismatch(
            "input and output sample counts differ, " *
                "$(size(Udata, 2)) and $n" * _orientation_hint(y, u, orientation)
        )
    )
    t = if isnothing(timestamps)
        collect(range(0.0; step = dt, length = n))
    else
        timestamps isa AbstractVector || throw(ArgumentError("timestamps must be a vector"))
        length(timestamps) == n || throw(
            DimensionMismatch(
                "expected one timestamp per sample" *
                    _orientation_hint(y, u, orientation)
            )
        )
        any(t -> t isa Union{Real, Missing}, timestamps) || throw(
            ArgumentError(
                "timestamps must be numbers in seconds. For times of day and dates load Dates and use " *
                    "(t .- first(t)) ./ Dates.Second(1)"
            )
        )
        # A rounded-up decision time can admit a later issue, even on a
        # perfectly regular grid. Leave invalid rows for split_gaps to audit.
        for (i, t) in enumerate(timestamps)
            t isa Bool && throw(ArgumentError("timestamp at sample $i must be numeric time"))
            if t isa Real && isfinite(t) && t != Float64(t)
                throw(
                    ArgumentError(
                        "timestamp at sample $i is not exact in Float64 seconds. " *
                            "Rebase clocks before conversion or explicitly quantize decision times"
                    )
                )
            end
        end
        collect(timestamps)
    end
    return Ydata, Udata, dt, t
end

# A coarse epoch clock can make the rounding allowance exceed half a
# period. At that boundary two adjacent samples are equally plausible.
# The times of a clock with an offset keep the rounding of the offset, also near zero. Far below
# any use, 1e-8 of a period always counts as such rounding. It comes on top of `atol`: the same deviation computed on
# another way, as in a forecast from the last measured time, differs in the last digits.
_within_grid(error, dt, atol, resolution) =
    error < dt / 2 && error <= atol + max(resolution, 1.0e-8dt)

function _grid_step(a, b, dt, atol)
    delta = Float64(b) - Float64(a)
    resolution = 8 * eps(max(abs(Float64(a)), abs(Float64(b)), dt))
    return delta > 0 && _within_grid(abs(delta - dt), dt, atol, resolution)
end

# Keep the tolerance identical for import and evaluation of a simulated grid.
_grid_aligned(t, nominal, dt, atol) =
    _within_grid(abs(t - nominal), dt, atol, 8eps(max(abs(t), dt)))

_grid_times(d, rows) = [first(d.timestamps) + (k - 1) * d.Ts for k in rows]

function _grid_break(t, start, k, dt, atol)
    nominal = Float64(t[start]) + (k - start) * dt
    return _grid_discontinuity(Float64(t[k - 1]), Float64(t[k]), nominal, dt, atol)
end

function _grid_discontinuity(previous, current, nominal, dt, atol)
    if !_grid_step(previous, current, dt, atol)
        return current <= previous ? :clock_reset : :irregular_step
    end
    return _grid_aligned(current, nominal, dt, atol) ? nothing : :clock_drift
end

# What to do about a clock that no step of which is off by half a period: its steps are all a little longer or shorter than
# the period, or they jitter. Only `atol` helps with jitter. Any sample can be the first of a piece, so take the whole spread.
function _clock_hint(t, dt)
    low = high = spread = total = off = 0.0
    steps = 0
    for k in 2:length(t)
        error = _record_finite(t[k]) && _record_finite(t[k - 1]) ? Float64(t[k]) - Float64(t[k - 1]) - dt : NaN
        if !(abs(error) < dt / 2)
            low = high = off
            continue
        end
        steps += 1
        total += abs(error)
        off += error
        low, high = min(low, off), max(high, off)
        spread = max(spread, high - low, abs(error))
    end
    # Rounding that is allowed anyway is not the reason.
    spread <= 1.0e-8dt && return ""
    # A clock that a program adds up, t += dt, drifts too, by the sum of its roundings.
    abs(off) > total / 2 && steps > 2 && abs(off) > 1.0e-6 * steps * dt &&
        return ". The steps are $(round(dt + off / steps; sigdigits = 6)) s on average. If that is the sampling period, give it as Ts"
    atol = round(spread, RoundUp; sigdigits = 2)
    atol < dt / 2 || return ""
    return atol < 1.0e-5dt ? ". A clock that a program adds up as t += dt gathers rounding. Calculate t0 + k*dt, or allow it with atol=$atol, in seconds" :
        ". If the clock only jitters or is rounded, allow that with atol=$atol, in seconds"
end

# If the time jumps at almost every row, by about the same amount, it has another unit than seconds or the period is wrong.
const _TIME_UNITS = (1.0e3 => "milliseconds", 1.0e6 => "microseconds", 1.0e9 => "nanoseconds", 1 / 60 => "minutes", 1 / 3600 => "hours", 1 / 86400 => "days")
function _warn_time_unit(t, dt, breaks)
    jumps = [Float64(t[b.index]) - Float64(t[b.index - 1]) for b in breaks if b.reason === :irregular_step]
    length(jumps) > max(2, length(t) / 2) || return
    step = sort!(jumps)[(length(jumps) + 1) ÷ 2]
    ratio = step / dt
    # Steps of about one period are cut for jitter, which has a warning of its own.
    0.5 < ratio < 1.5 && return
    unit = findfirst(u -> isapprox(ratio, first(u); rtol = 0.01), _TIME_UNITS)
    return @warn "The record was cut at almost every row, because the time advances by about $(round(step; sigdigits = 4)) from row to row and not by $dt s" *
        (
        isnothing(unit) ? ". Give times in seconds and the period between two samples as Ts" :
            ". The times seem to be in $(last(_TIME_UNITS[unit])). Convert them to seconds"
    )
end

function _record_labels(values, default::Vector{String}, label, hint = "")
    isnothing(values) && return default
    items = values isa Union{Symbol, AbstractString} ? (values,) : values
    items isa Union{AbstractVector, Tuple} || throw(ArgumentError("invalid $label"))
    length(items) == length(default) ||
        throw(DimensionMismatch("$(length(items)) $label given for $(length(default)) channels" * hint))
    all(x -> x isa Union{Symbol, AbstractString}, items) ||
        throw(ArgumentError("$label must contain strings or symbols"))
    return String[String(x) for x in items]
end

function _check_record_id(id)
    id isa Union{AbstractString, Symbol, Integer} && !isempty(strip(string(id))) ||
        throw(ArgumentError("expected a nonempty record identifier"))
    return nothing
end

function Experiment(
        y, u, Ts; id = "record", orientation = :channels, timestamps = nothing,
        ynames = nothing, unames = nothing, yunits = nothing, uunits = nothing,
        availability = nothing, atol = 0
    )
    d = _experiment(y, u, Ts; id, orientation, timestamps, ynames, unames, yunits, uunits, availability, atol)
    # Such a record is valid. Fitted, it gives one equation per sample of the
    # signal, each with hardly any data and often with no error at all.
    _warn_transposed(size(d.y)...)
    return d
end

# Name the first value that is no usable number, with its channel and sample.
function _not_finite(out, inputs, t, ynames, unames)
    remedy = ". split_gaps leaves out such rows and cuts the recording there"
    for (signals, names, kind) in ((out, ynames, "output"), (inputs, unames, "input"))
        bad = findfirst(!_record_signal, signals)
        isnothing(bad) && continue
        channel, k = Tuple(bad)
        given = names isa Union{AbstractString, Symbol} ? [names] : names
        name = given isa Union{AbstractVector, Tuple} && channel <= length(given) ? "\"$(given[channel])\"" : "$channel"
        value = signals[bad]
        return "$kind $name is $value at sample $k" *
            (value isa Real && isfinite(value) ? ", which leaves the range of Float64" : "") * remedy
    end
    k = findfirst(!_record_finite, t)
    return "the time of sample $k is $(t[k])" * remedy
end

# The package cuts and copies records itself, and a table names its columns.
# Only matrices from the user can be transposed.
function _experiment(
        y, u, Ts; id = "record", orientation = :channels, timestamps = nothing,
        ynames = nothing, unames = nothing, yunits = nothing, uunits = nothing,
        availability = nothing, atol = 0, origin = nothing
    )
    out, inputs, dt, t = _record_arrays(y, u, Ts, timestamps, orientation, atol)
    all(_record_signal, out) && all(_record_signal, inputs) && all(_record_finite, t) ||
        throw(ArgumentError(_not_finite(out, inputs, t, ynames, unames)))
    for k in 2:length(t)
        reason = _grid_break(t, 1, k, dt, Float64(atol))
        isnothing(reason) && continue
        # split_gaps cuts wherever the clock steps back and never sorts.
        remedy = issorted(t) ? "" : ". The clock also steps back. If the rows are only out of order, sort " *
            "every column with p = sortperm(timestamps) first"
        step = Float64(t[k]) - Float64(t[k - 1])
        throw(
            ArgumentError(
                "irregular timestamp at sample $k ($reason): $step s after the one before, with a sampling " *
                    "period of $dt s. See split_gaps" * (isempty(remedy) ? _clock_hint(t, dt) : remedy)
            )
        )
    end
    ny, nu = size(out, 1), size(inputs, 1)
    hint = _orientation_hint(y, u, orientation)
    yn = _record_labels(ynames, ["y$i" for i in 1:ny], "output names", hint)
    un = _record_labels(unames, ["u$i" for i in 1:nu], "input names", hint)
    yu = _record_labels(yunits, fill("", ny), "output units", hint)
    uu = _record_labels(uunits, fill("", nu), "input units", hint)
    names = [yn; un]
    allunique(names) && all(s -> !isempty(strip(s)), names) ||
        throw(ArgumentError("channel names must be distinct and nonempty"))
    _check_record_id(id)
    available = if isnothing(availability)
        fill(:measured, nu)
    elseif availability isa Symbol
        fill(availability, nu)
    elseif availability isa Union{AbstractVector, Tuple}
        collect(availability)
    else
        throw(ArgumentError("input availability must be a symbol or a collection of symbols"))
    end
    length(available) == nu || throw(DimensionMismatch("expected one availability per input"))
    all(a -> a isa Symbol && a in (:scheduled, :measured, :forecast), available) ||
        throw(ArgumentError("input availability must be :scheduled, :measured or :forecast"))
    T = Base.nonmissingtype(eltype(out)) === Float32 &&
        (nu == 0 || Base.nonmissingtype(eltype(inputs)) === Float32) ? Float32 : Float64
    return Experiment(
        Matrix{T}(out), Matrix{T}(inputs), dt, string(id),
        yn, un, yu, uu, Symbol[available...], Vector{Float64}(t), Float64(atol),
        isnothing(origin) ? _Origin(out, inputs) : origin
    )
end

Experiment(y, Ts::Real; kwargs...) = Experiment(y, nothing, Ts; kwargs...)

# A name such as "run 3[1-500]".
const _ROW_RANGE = r"^(.+)\[([0-9]+)-([0-9]+)\]$"s

"""
    Experiment(d::Experiment, samples; id)

A piece of a recording, for example `Experiment(d, 1:500)`, with its times, names and units. Its `id` gets the range, as in `"run 3[1-500]"`, so that the functions that compare recordings notice pieces of the same run.
Pieces of one run are not independent. Give them the same group label.
"""
function Experiment(
        d::Experiment, samples::AbstractUnitRange{<:Integer};
        id = string(strip(d.id), "[", first(samples), "-", last(samples), "]")
    )
    !isempty(samples) && checkindex(Bool, 1:length(d), samples) ||
        throw(ArgumentError("choose samples within 1 to $(length(d))"))
    _check_record_id(id)
    _starts_later(d, first(samples), strip(string(id))) && throw(
        ArgumentError(
            "this piece starts later than $id and needs " *
                "another ID: an input plan is found by the ID and counts from the first sample"
        )
    )
    t, atol = _times_of(d, samples, d.Ts)
    return Experiment(
        d.y[:, samples], d.u[:, samples], d.Ts, string(id), copy(d.ynames), copy(d.unames), copy(d.yunits),
        copy(d.uunits), copy(d.availability), t, atol, _starting(d.origin, d.origin.start + first(samples) - 1)
    )
end

# The times of some samples that are `Ts` apart, with the tolerance that they need.
function _times_of(d, samples, Ts)
    t = d.timestamps[samples]
    # Each time may be `atol` off the grid of the first sample. A piece has another first sample, so
    # its times can be twice as far from a grid of its own. Keep them as measured, since input plans are
    # judged by them, and widen the tolerance of the piece by what it needs.
    atol = d.atol
    if any(k -> !isnothing(_grid_break(t, 1, k, Ts, atol)), 2:length(t))
        atol = maximum(k -> max(abs(t[k] - (t[1] + (k - 1) * Ts)), abs(t[k] - t[k - 1] - Ts)), 2:length(t))
        atol < Ts / 2 || throw(
            ArgumentError(
                "the clock of $(d.id) wanders by $atol s between sample $(first(samples)) and " *
                    "$(last(samples)), half a sampling period or more. Cut from another sample"
            )
        )
    end
    return t, atol
end

Experiment(::Experiment, ::AbstractVector{<:Integer}; kwargs...) =
    throw(ArgumentError("a record holds consecutive samples, so cut it with a range such as 1:500. For fewer readings use downsample(d, 10)"))

"""
    downsample(d::Experiment, n; id=d.id)

Turn every `n` readings into one, their mean, for the outputs and the inputs alike. Use it if the signals hardly move from one reading to the next, but keep about ten means in the time that the output needs to react, see [Too many readings](@ref).
Calculate squares and products of signals before.

`Ts` grows to `n*Ts`, and the time of a mean is that of its last reading. Readings at the end that do not fill a mean are left out. An input of the same instant is now the mean over the time in which the output moved, so allow it in the
equation: `NARX(ylags=1:2, ulags=0:2, contemporaneous=1)`.
"""
function downsample(d::Experiment{T}, n::Integer; id = d.id) where {T}
    !(n isa Bool) && 1 <= n <= length(d) || throw(ArgumentError("downsample takes the number of readings for one mean, 1 to $(length(d)) here"))
    _check_record_id(id)
    blocks = [((j - 1) * n + 1):(j * n) for j in 1:(length(d) ÷ n)]
    means(x) = T[sum(Float64, view(x, i, block)) / n for i in axes(x, 1), block in blocks]
    # Three periods of 0.1 s are 0.3 s and not 0.30000000000000004 s, which would not fit to another recording.
    exact, short = n * d.Ts, round(n * d.Ts; sigdigits = 12)
    Ts = abs(exact - short) <= 4eps(exact) ? short : exact
    t, atol = _times_of(d, n:n:last(last(blocks)), Ts)
    # A mean is not rounded more than the readings were, so what is known about their rounding stays true.
    return Experiment(
        means(d.y), means(d.u), Ts, string(id), copy(d.ynames), copy(d.unames), copy(d.yunits), copy(d.uunits),
        copy(d.availability), t, atol, d.origin
    )
end

# Does the piece of `d` from this sample on start later than the run or the piece of it with this ID?
function _starts_later(d, sample, id)
    name, later = strip(d.id), sample > 1
    while name != id
        m = match(_ROW_RANGE, name)
        isnothing(m) && return false
        later |= m[2] != "1"
        name = m[1]
    end
    return later
end

"""
    prefix(d::Experiment, n)

Copy only the first `n` measured outputs, their timestamps, the time origin
and channel metadata. A zero-length prefix is valid for memoryless models.
"""
function prefix(d::Experiment, n::Integer)
    n isa Bool && throw(ArgumentError("prefix length must be a sample count"))
    0 <= n <= length(d) || throw(ArgumentError("prefix outside record"))
    return History(
        d.y[:, 1:n], d.Ts, d.id, copy(d.ynames), copy(d.unames),
        copy(d.yunits), copy(d.uunits), copy(d.availability),
        d.timestamps[1:n], first(d.timestamps)
    )
end

# Which record is too short, and what to do about it. Gaps often leave pieces of a few samples.
function _short_hint(ds, needed)
    d = ds[argmin(length.(ds))]
    return ". Trial $(repr(d.id)) has $(length(d)) of the $needed samples that it needs. Drop short pieces of a record " *
        "with split_gaps(...; min_samples=$needed)" * _orientation_hint(ds)
end

function _checklayout(a, b)
    a.Ts == b.Ts || throw(ArgumentError("sample periods differ, $(a.Ts) and $(b.Ts) s"))
    a.ynames == b.ynames && a.unames == b.unames ||
        throw(ArgumentError("channel names or their order differ"))
    a.yunits == b.yunits && a.uunits == b.uunits ||
        throw(ArgumentError("channel units differ: $(join([a.yunits; a.uunits], ", ")) and $(join([b.yunits; b.uunits], ", "))"))
    return nothing
end

function _records(given)
    given isa AbstractSet &&
        throw(ArgumentError("provide records in a fixed order so their metadata stay aligned"))
    given isa Union{NamedTuple, Report} && haskey(given, :records) &&
        throw(ArgumentError("pass the records of this result, as in split_gaps(...).records"))
    records = given isa Experiment ? [given] : collect(given)
    records isa AbstractVector && !isempty(records) && all(d -> d isa Experiment, records) ||
        throw(
        ArgumentError(
            "expected one experiment or a nonempty collection of experiments, " *
                "each built with Experiment(y, u, Ts). If split_gaps kept no record, see its breaks and dropped"
        )
    )
    seen = Set{String}()
    for d in records
        d.id in seen && throw(
            ArgumentError(
                "duplicate record identifier $(d.id), " *
                    "give every Experiment its own id=\"...\""
            )
        )
        push!(seen, d.id)
        _checklayout(first(records), d)
        first(records).availability == d.availability ||
            throw(ArgumentError("input availability differs within the fitting records"))
    end
    return records
end

# Julia equates true with 1 and false with 0. They identify distinct
# runs in the string-based assessment interface.
_same_run(a, b) = isequal(a, b) && (a isa Bool) == (b isa Bool)


# What is known of a run so far: the sample that its last row was, its first time, and the last two rows with a time, `(row, time, sample)`.
mutable struct _RunClock
    rows::Int
    sample::Int
    first::Float64
    before::Tuple{Int, Float64, Int}
    last::Tuple{Int, Float64, Int}
end
const _NO_TIME = (0, NaN, 0)

_RunClock() = _RunClock(0, 0, NaN, _NO_TIME, _NO_TIME)

# Which sample of its run is each row? Rows can be missing without a trace, so the clock counts, but never less than the rows do.
# A clock that steps back was set back, or the time before was wrong. Neither starts a new run. Without a column of the
# runs a new one starts where the clock returns to its first time.
function _samples_in_runs(t, dt::Float64, runs)
    samples = Vector{Int}(undef, length(t))
    clocks, clock = Dict{Any, _RunClock}(), _RunClock()
    for k in eachindex(t)
        time = _record_finite(t[k]) ? Float64(t[k])::Float64 : NaN
        if isnothing(runs)
            time <= clock.last[2] && abs(time - clock.first) <= dt / 2 && (clock = _RunClock())
        elseif k == 1 || !_same_run(runs[k], runs[k - 1])
            clock = get!(_RunClock, clocks, (runs[k] isa Bool, runs[k]))
        end
        samples[k] = _next_sample!(clock, time, dt)
    end
    return samples
end
function _next_sample!(c::_RunClock, time::Float64, dt::Float64)
    c.rows += 1
    c.sample += 1
    isnan(time) && return c.sample
    if time > c.last[2]
        c.sample = _sample_since(c, c.last, time, dt)
    elseif time > c.before[2]
        c.sample = _sample_since(c, c.before, time, dt)
        c.last = c.before
    end
    isnan(c.first) && (c.first = time)
    c.before = time > c.last[2] ? c.last : _NO_TIME
    c.last = (c.rows, time, c.sample)
    return c.sample
end
function _sample_since(c, (row, earlier, sample), time, dt)
    steps = (time - earlier) / dt
    return sample + max(c.rows - row, steps < 2.0^52 ? round(Int, steps) : 2^52)
end

"""
    split_gaps(table, Ts; outputs, inputs=Symbol[], time=nothing, run=nothing, kwargs...)
    split_gaps(y, u, Ts; timestamps=nothing, runs=nothing, min_samples=1, id=nothing,
               orientation=:channels, atol=0, kwargs...)

Cut a raw log into [`Experiment`](@ref)s at missing values, jumps of the clock and changes of the run. Nothing is interpolated or sorted. The first form needs a package that provides tables, such as DataFrames.jl.

# Keywords
- `outputs`, `inputs`, `time` and `run` name columns of the table. `timestamps` and `runs` are the same as vectors.
- `min_samples` drops shorter pieces. Take at least the largest lag plus one.
- `atol` is the tolerance of the clock in seconds. If the log is cut at almost every row, the clock jitters or its times are rounded.
- `id` names the pieces, with their rows, as in `"log 3[7-240]"`. Without it they are named after their run, as in `"A1[7-240]"`.
- All others, such as `yunits`, go to [`Experiment`](@ref).

# Result
The fields `records`, `ranges`, `dropped` and `breaks`: the pieces, their rows in the log, the rows left out and the places where the clock or the run jumped, the last two with `index` and `reason`. If you named
the runs, also `groups`, the run of each piece, and `source_runs`. Use `groups` to keep the pieces of one run together when you compare models.
"""
function split_gaps(
        y, u, Ts; timestamps = nothing, min_samples::Integer = 1, runs = nothing,
        id = nothing, orientation = :channels, atol = 0, kwargs...
    )
    audit = _split_gaps(y, u, Ts; timestamps, min_samples, runs, id, orientation, atol, kwargs...)
    if isempty(audit.ranges)
        hint = _orientation_hint(y, u, orientation)
        isempty(hint) || @warn "No record was retained" * hint
    else
        # One transposed matrix is worth one warning, not one per fragment.
        _warn_transposed(size(_record_matrix(y, orientation))...)
    end
    return Report(:split_gaps, audit)
end

function _check_runs(runs)
    runs isa AbstractVector || throw(ArgumentError("runs must be a vector of identifiers"))
    return all(r -> r isa Union{AbstractString, Symbol, Integer} && !isempty(strip(string(r))), runs) ||
        throw(
        ArgumentError(
            "run identifiers must be nonempty strings, symbols or integers" *
                (all(r -> r isa Real && isinteger(r), runs) ? ", as in runs=Int.(runs)" : "")
        )
    )
end

function _split_gaps(
        y, u, Ts; timestamps = nothing, min_samples::Integer = 1, runs = nothing,
        id = nothing, orientation = :channels, atol = 0, kwargs...
    )
    isnothing(runs) || _check_runs(runs)
    isnothing(id) || _check_record_id(id)
    !(min_samples isa Bool) && min_samples >= 1 || throw(ArgumentError("min_samples must be positive"))
    out, inputs, dt, t = _record_arrays(y, u, Ts, timestamps, orientation, atol)
    if !isnothing(runs)
        length(runs) == length(t) || throw(DimensionMismatch("one run label per source row"))
        runs = collect(runs)
    end
    ranges = UnitRange{Int}[]
    dropped = NamedTuple{(:index, :reason), Tuple{Int, Symbol}}[]
    breaks = NamedTuple{(:index, :reason), Tuple{Int, Symbol}}[]
    function finish(r)
        return if length(r) >= min_samples
            push!(ranges, r)
        else
            for i in r
                push!(dropped, (index = i, reason = :short_segment))
            end
        end
    end
    start = 1
    for k in eachindex(t)
        time_ok = _record_finite(t[k])
        if !time_ok || !all(_record_signal, @view(out[:, k])) ||
                !all(_record_signal, @view(inputs[:, k]))
            finish(start:(k - 1))
            push!(dropped, (index = k, reason = time_ok ? :invalid_signal : :invalid_time))
            start = k + 1
        elseif k > start
            changed = !isnothing(runs) && !_same_run(runs[k], runs[k - 1])
            reason = changed ? :run_change : _grid_break(t, start, k, dt, Float64(atol))
            isnothing(reason) && continue
            finish(start:(k - 1))
            push!(breaks, (index = k, reason = reason))
            start = k
        end
    end
    finish(start:length(t))
    # A gap is a long step. Many cuts at steps of about one period come from the clock itself.
    small_steps = count(b -> b.reason in (:irregular_step, :clock_drift) && abs(Float64(t[b.index]) - Float64(t[b.index - 1]) - dt) < dt / 2, breaks)
    if small_steps > max(2, length(t) / 10)
        hint = _clock_hint(t, dt)
        isempty(hint) || @warn "The record was cut $small_steps times at steps of about one sampling period, $dt s" * hint
    end
    _warn_time_unit(t, dt, breaks)
    # A zero in one part can stand for a small number that another part of the recording still shows.
    small = _smalls(out), _smalls(inputs)
    samples = _samples_in_runs(t, dt, runs)
    # A piece is named after its run, or after the log if the runs have no labels.
    source(r) = strip(string(isnothing(id) ? (isnothing(runs) ? "record" : runs[first(r)]) : id))
    records = map(ranges) do r
        o = _Origin(out[:, r], inputs[:, r])
        _experiment(
            out[:, r], inputs[:, r], dt; id = string(source(r), "[", first(r), "-", last(r), "]"),
            timestamps = t[r], atol = atol, origin = _Origin(
                o.y, o.u, o.ylevel, o.ulevel, o.yfloor, o.ufloor, small...,
                samples[first(r)]
            ), kwargs...
        )
    end
    audit = (; records, ranges, dropped, breaks)
    isnothing(runs) && return audit
    groups = runs[first.(ranges)]
    source_runs = [(record = d.id, run = string(g)) for (d, g) in zip(records, groups)]
    return (; audit..., groups, source_runs)
end

"""
    from_table(table, Ts; outputs, inputs=Symbol[], time=nothing, kwargs...)

After loading Tables.jl, copy named columns from one table into an experiment.
Use symbols or strings in the intended channel order. The optional time column
must give numeric seconds. Each table row represents one sample.
"""
function from_table end

# Test later - earlier <= limit on the supplied seconds. Subtraction can
# round an overrun back to the bound. At equality, FastTwoSum recovers the
# sign of the discarded part by subtracting from the larger-magnitude term.
function _within_duration(later::Float64, earlier::Float64, elapsed::Float64, limit::Real)
    elapsed == Float64(limit) || return elapsed < limit
    # A higher-precision age bound can fall inside the same rounding interval.
    elapsed == limit || return Rational{BigInt}(later) - Rational{BigInt}(earlier) <= limit
    return abs(later) >= abs(earlier) ? later - elapsed <= earlier : -earlier - elapsed <= -later
end

"""
    align_input(grid, measured_at, samples; received_at, max_age)

What did a program know at each moment of `grid`? For a sensor whose readings arrive late, this returns the newest reading that had arrived by then. All times are in seconds on one clock. Call it for one run at a
time.

A reading older than `max_age` seconds is not used. The result has the fields `values`, `source` (the row of the reading), `age` in seconds and `status`: `:ok`, `:unavailable` before the first arrival, `:stale` if it is
too old, `:invalid` if the newest reading is not a number. Without a usable reading the value is `missing`, and [`split_gaps`](@ref) cuts there.

Use the result to judge forecasts. To learn how the plant works, take the readings at the time when they were measured, see [Load your recordings](@ref).
"""
function align_input(
        grid::AbstractVector, measured_at::AbstractVector, samples::AbstractVector;
        received_at::AbstractVector, max_age::Real
    )
    Base.require_one_based_indexing(grid, measured_at, samples, received_at)
    length(measured_at) == length(samples) == length(received_at) ||
        throw(DimensionMismatch("one acquisition and receipt time per input sample"))
    !(max_age isa Bool) && _record_finite(max_age) && max_age >= 0 ||
        throw(ArgumentError("choose a finite nonnegative maximum age"))
    for times in (grid, measured_at, received_at)
        all(t -> !(t isa Bool) && _record_finite(t) && t == Float64(t), times) ||
            throw(ArgumentError("use finite seconds representable in Float64, rebase large clocks"))
    end
    for times in (grid, measured_at)
        all(i -> times[i - 1] < times[i], 2:length(times)) ||
            throw(ArgumentError("decision and acquisition times must each increase strictly"))
    end
    all(i -> measured_at[i] <= received_at[i], eachindex(samples)) ||
        throw(ArgumentError("receipt cannot precede acquisition"))
    all(x -> ismissing(x) || x isa Real, samples) ||
        throw(ArgumentError("expected numeric measurements or missing"))
    # A late old packet cannot replace a newer measurement. Process each
    # packet once after ordering by arrival, preserving original indices.
    order = issorted(received_at) ? (1:length(samples)) : sortperm(received_at)
    T = Base.nonmissingtype(eltype(samples)) === Float32 ? Float32 : Float64
    n = length(grid)
    values = Vector{Union{Missing, T}}(missing, n)
    source = Vector{Union{Missing, Int}}(missing, n)
    age = Vector{Union{Missing, Float64}}(missing, n)
    status = fill(:unavailable, n)
    j, latest = 1, 0
    for (i, t) in enumerate(grid)
        while j <= length(order) && received_at[order[j]] <= t
            latest = max(latest, order[j])
            j += 1
        end
        iszero(latest) && continue
        decision, acquired = Float64(t), Float64(measured_at[latest])
        elapsed = decision - acquired
        source[i], age[i] = latest, elapsed
        if !_within_duration(decision, acquired, elapsed, max_age)
            status[i] = :stale
        elseif !_record_signal(samples[latest])
            status[i] = :invalid
        else
            values[i] = samples[latest]
            status[i] = :ok
        end
    end
    return Report(:align_input, (; values, source, age, status))
end
