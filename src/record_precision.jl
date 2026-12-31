# The rank decision needs to know how coarse the records are. A scaling, or one signal in Float64
# beside another in Float32, hides that in the design. `_Origin` in records.jl keeps it.

# Spacing of the coarsest signal in a term, relative to its size, and zero for a constant, which is
# exact. Innovations come from the outputs. `y` and `u` have one spacing for each channel.
_term_spacing(t::Term, y, u) = t.kind === :u ? u[t.channel] : t.kind === :y ? y[t.channel] :
    t.kind === :e ? maximum(y) : maximum(a -> _term_spacing(a, y, u), t.args; init = 0.0)
_term_spacings(ts, y, u) = Float64[_term_spacing(t, y, u) for t in ts]
# The coarsest record counts for every channel.
_term_spacings(ts, ds) = _term_spacings(ts, _coarsest_channels(ds, :y), _coarsest_channels(ds, :u))
_coarsest_channels(ds, side) = reduce((a, b) -> max.(a, b), (getfield(d.origin, side) for d in ds))

# The spacing that decides the rank: that of the coarsest signal, and at least that of the design.
_design_spacing(T, ::Nothing) = Float64(eps(T))
_design_spacing(T, spacings) = max(Float64(eps(T)), maximum(spacings; init = 0.0))
_finest_spacing(T, ::Nothing) = Float64(eps(T))
function _finest_spacing(T, spacings)
    v = minimum(v -> iszero(v) ? Inf : v, spacings; init = Inf)
    return isinf(v) ? Float64(eps(T)) : max(Float64(eps(T)), v)
end

# A design can hold signals of unlike precision. In columns of unit length the rounding of the coarsest
# one would then set the limit for every direction, also for one that it has no part in. So a finer
# column is made longer by the ratio of the spacings. Then half a spacing of the coarsest signal is what
# rounding does to any column, and one limit fits all directions. The ratios are powers of two. A
# constant counts as the finest signal beside it. Empty for signals that are alike.
_grades(T, ::Nothing) = Int[]
function _grades(T, spacings)
    top, low = _design_spacing(T, spacings), _finest_spacing(T, spacings)
    top == low && return Int[]
    return Int[exponent(top) - exponent(iszero(v) ? low : max(v, Float64(eps(T)))) for v in spacings]
end

# What rounding of the recorded signals can change in the columns of a design beyond one rounding of
# each entry, which every rank decision counts anyway. A scaling has subtracted a level, whose rounding
# stays behind. A product carries that of each factor, and a function can make anything of it.
#
# Each number moves by half its spacing, but at least by half the smallest step of its type. That depends on no
# other number, so no question about the size of a signal can go wrong.
#
# Nothing for terms that are plain signals without a level. A product of raw signals has a `fixed` share of
# its column, unless one of them holds such small numbers. The others have a norm in `found`. For a plain signal it is
# known. A function is called again for every row, since it can make anything of a rounding. The norm of a product
# takes a pass over the records too, so it waits until a rank can depend on it. `peaks` has the largest value of each
# channel, which bounds a product without that pass, and `digits` the digits that each channel uses. A fit or report
# counts the smallest steps of the numbers in its columns itself. `floor` is the smallest normal number of their
# type then, and a plain signal with that one needs no more.
#
# `ELS` takes its innovations as exact, and `errors` holds them once they are known. A signal that multiplies one
# is as coarse as anywhere else. Before that a term with an innovation counts as exact.
struct _RecordRounding
    ts::Vector{Term}
    ds::Vector{Experiment}
    w::Int
    weighted::Bool
    columns::Vector{Int}
    share::Vector{Float64}
    fixed::Vector{Bool}
    found::Vector{Float64}
    peaks::Vector{NTuple{3, Vector{Float64}}}
    digits::Vector{Tuple{Matrix{Int}, Matrix{Int}}}
    errors::Vector{Matrix{Float64}}
    floor::Float64
    small::NTuple{2, Vector{Bool}} # has any record of the channel shown a number below the smallest normal one?
end
_leveled(d) = any(!iszero, d.origin.ylevel) || any(!iszero, d.origin.ulevel)
_compound(t) = t.kind in (:mul, :basis)
_has_function(t) = t.kind === :basis || any(_has_function, t.args)
_factors(t) = t.kind === :mul ? sum(_factors, t.args; init = 0) : t.kind === :one ? 0 : 1
function _record_rounding(ts, ds, w, weighting; stored = true)
    T = mapreduce(d -> eltype(d.y), promote_type, ds)
    floor = stored ? Float64(floatmin(T)) : 0.0
    leveled = any(_leveled, ds)
    leveled || any(_compound, ts) || any(t -> any(d -> !(_floor_of(d, t) in (0.0, floor)), ds), ts) || return nothing
    fixed = [t.kind === :mul && !leveled && !_has_function(t) && !any(d -> _holds_floor(t, d), ds) for t in ts]
    share = _product_shares(ts, _term_spacings(ts, ds) .* fixed, T)
    return _RecordRounding(
        ts, ds, w, weighting === :records, collect(eachindex(ts)), share, fixed, fill(NaN, length(ts)), [], [], [], floor,
        (_shown_small(ds, :y, :ysmall, :yfloor), _shown_small(ds, :u, :usmall, :ufloor))
    )
end
# A zero in one record can stand for a small number that another one shows, or a part of it that has been cut off.
_shown_small(ds, side, small, floor) = Bool[
    _shows_small(
        minimum(_smallest(getfield(d.origin, small), i) for d in ds),
        maximum(_level(getfield(d.origin, floor), i) for d in ds)
    ) for i in axes(getfield(first(ds), side), 1)
]
_shows_small(least, floor) = floor > 0 && least <= floor
_smallest(v, i) = isempty(v) ? Inf : v[i]
_flag(v, i) = !isempty(v) && v[i]
# m factors carry m roundings of the record, one of which counts anyway, and forming their product in T takes m-1.
_product_shares(ts, spacings, T) = Float64[
    t.kind === :mul && !_has_function(t) ?
        max(_factors(t) - 1, 0) * (s + Float64(eps(T))) / 2 : 0.0 for (t, s) in zip(ts, spacings)
]
Base.getindex(r::_RecordRounding, kept) =
    _RecordRounding(r.ts, r.ds, r.w, r.weighted, r.columns[kept], r.share, r.fixed, r.found, r.peaks, r.digits, r.errors, r.floor, r.small)
_with_innovations(r::_RecordRounding, errors) =
    _RecordRounding(r.ts, r.ds, r.w, r.weighted, r.columns, r.share, r.fixed, fill(NaN, length(r.ts)), [], r.digits, errors, 0.0, r.small)
# Does a term hold a recorded signal, and can we follow it?
_recorded(t) = t.kind in (:y, :u) || any(_recorded, t.args)
_followed(r, j) = _recorded(r.ts[j]) && !(_noise(r.ts[j]) && isempty(r.errors))
_rounding_of(::Nothing, kept) = nothing
_rounding_of(r, kept) = r[kept]

_channel(d, t::Term) = t.kind === :y ? (d.y, d.origin.y, d.origin.ylevel) : (d.u, d.origin.u, d.origin.ulevel)
_level(v, i) = isempty(v) ? 0.0 : v[i]
_floor_of(d, t) = t.kind in (:y, :u) ? _level(t.kind === :y ? d.origin.yfloor : d.origin.ufloor, t.channel) : 0.0
_holds_floor(t, d) = t.kind in (:y, :u) ? _floor_of(d, t) > 0 : any(a -> _holds_floor(a, d), t.args)
# Half a spacing of a number of this size. Half the smallest Float64 step would be zero, so take a whole one.
_half_step(spacing, size) = max(spacing / 2 * size, size > 0 && spacing > 0 ? nextfloat(0.0) : 0.0)
# The move of a number, which had this level in its record.
_move(x, spacing, level, floor) = _half_step(spacing, max(abs(x) + level, floor))
# What a number in a column of its own moves beyond half its spacing, at most.
function _extra_move(t, d, floor = _floor_of(d, t))
    t.kind in (:y, :u) || return 0.0
    _, spacing, levels = _channel(d, t)
    return _half_step(spacing[t.channel], _level(levels, t.channel) + floor)
end

# The position of a valve, a count or the value of a converter comes from a grid that is far coarser than
# its number type. The type has not rounded such a signal, so nothing moves in `x == 1`. A signal counts as
# one if all its numbers together leave the last eight digits of the type unused. A rounded number does that
# once in 256 times. For each channel `digits` has the exponents of the last and of the first digit in use.
function _count_digits!(digits, i, v)
    x = Float64(v)
    iszero(x) && return
    e = exponent(x)
    digits[1, i] = min(digits[1, i], e - 52 + trailing_zeros(reinterpret(UInt64, significand(x))))
    return digits[2, i] = max(digits[2, i], e)
end
_no_digits(n) = repeat([typemax(Int);typemin(Int)], 1, n)
function _digits_of(x)
    digits = _no_digits(size(x, 1))
    for k in axes(x, 2), i in axes(x, 1)
        _count_digits!(digits, i, x[i, k])
    end
    return digits
end
# A record, or a sample with its history, and the digits that its channels use.
struct _Moving{A <: AbstractMatrix}
    y::A
    u::A
    e::Matrix{Float64}
    origin::_Origin
    ydigits::Matrix{Int}
    udigits::Matrix{Int}
    small::NTuple{2, Vector{Bool}}
    hiding::Tuple{Symbol, Int} # the kind and number of a channel whose zeros count as small numbers, see _hides
end
const _NOTHING_HIDES = (:none, 0)
const _ALL_HIDE = (:all, 0)
_digits(d::_Moving, t) = view(t.kind === :y ? d.ydigits : d.udigits, :, t.channel)
# Has the channel shown a number below the smallest normal one, that of the coarsest type among its records?
_holds_small(d::_Moving, t) = _flag(d.small[t.kind === :y ? 1 : 2], t.channel)
# A recorded zero can be a number below half the smallest step. In a column of its own it counts as one. In a function
# it is exact like 1 or 100, unless the signal also holds numbers below the smallest normal one.
_hides(d::_Moving, t) = d.hiding == (t.kind, t.channel) || d.hiding == _ALL_HIDE || _holds_small(d, t)
function _is_code(d::_Moving, t)
    _, spacing, levels = _channel(d, t)
    low, top = _digits(d, t)
    # Numbers below the smallest normal one have few digits because of their size.
    iszero(_level(levels, t.channel)) && !_holds_small(d, t) || return false
    return low > top || iszero(spacing[t.channel]) || top - low <= -exponent(spacing[t.channel]) - 8
end
# So does a single number that leaves the second half of its digits unused, such as the 100 of a valve opening in
# steps of 0.1 or the 1 beside one fill value. A rounded number does that once in some 4,000 times in Float32.
_is_round(x, spacing) = iszero(spacing) || !iszero(x) &&
    53 - trailing_zeros(reinterpret(UInt64, significand(x))) <= (1 - exponent(spacing)) ÷ 2
# Is a number exact as an argument of a function?
_is_exact(x, spacing, level, floor, code, hides) = iszero(level) && (iszero(x) ? !hides : code || abs(x) >= floor && _is_round(x, spacing))
# Nothing moves in functions of codes only, so nobody has to call them.
_still(t, d, inside = false) = t.kind in (:one, :e) || t.kind in (:y, :u) && inside && d.hiding === _NOTHING_HIDES && _is_code(d, t) ||
    _compound(t) && all(a -> _still(a, d, inside || t.kind === :basis), t.args)

# Norm over the records of a quantity that `f` gives for each of them, weighted like the design.
_over_records(f, r) = norm([f(i, d) / (r.weighted ? sqrt(length(d) - r.w) : 1.0) for (i, d) in enumerate(r.ds)])
function _rounding_norm(r::_RecordRounding, j)
    t = r.ts[j]
    !r.fixed[j] && _followed(r, j) || return 0.0
    if isnan(r.found[j])
        r.found[j] = _over_records(r) do i, d
            _compound(t) && return _pass_rounding(t, _moving(r, i, t), r.w)
            floor = _floor_of(d, t)
            _extra_move(t, d, floor == r.floor ? 0.0 : floor) * sqrt(length(d) - r.w)
        end
    end
    return r.found[j]
end
function _moving(r, i, t)
    d, e = r.ds[i], isempty(r.errors) ? zeros(0, 0) : r.errors[i]
    _has_function(t) || return _Moving(d.y, d.u, e, d.origin, _no_digits(0), _no_digits(0), r.small, _NOTHING_HIDES)
    isempty(r.digits) && append!(r.digits, [(_digits_of(d.y), _digits_of(d.u)) for d in r.ds])
    return _Moving(d.y, d.u, e, d.origin, r.digits[i]..., r.small, _NOTHING_HIDES)
end
# The part of each column of the given length, times 2.0^shift, that this is.
_moves(r::_RecordRounding, lengths, shift = 0) =
    r.share[r.columns] .+ _shares([_rounding_norm(r, j) for j in r.columns], lengths, shift)

# Can this change a rank? `least` is the smallest singular value of the design with columns of unit length and
# `cutoff` the limit for it. If it is far above the cutoff and all moves together, no.
# The columns count in unit length on every route, or the unit of one channel would decide what another one gets.
function _asked(r::_RecordRounding, least, cutoff, lengths, shift, grades)
    isempty(r.peaks) && append!(r.peaks, [(_peaks(d.y), _peaks(d.u), isempty(r.errors) ? Float64[] : _peaks(r.errors[i])) for (i, d) in enumerate(r.ds)])
    bound = map(r.columns) do j
        t = r.ts[j]
        known = !_compound(t) || _has_function(t) || r.fixed[j] || !_followed(r, j)
        known ? _rounding_norm(r, j) :
            norm([last(_product_bound(t, d, p)) * (r.weighted ? 1.0 : sqrt(length(d) - r.w)) for (d, p) in zip(r.ds, r.peaks)])
    end
    return _within_reach(least, cutoff, r.share[r.columns] .+ _shares(bound, lengths, shift), grades)
end
_within_reach(least, cutoff, moves, grades) = least <= 8 * (cutoff + sum(isempty(grades) ? moves : ldexp.(moves, grades)))
# The moves of the columns for the rank decision, empty if they cannot change it. `values` are the singular
# values of columns of unit length. The columns have the given lengths, times 2.0^shift.
_asked_moves(::Nothing, values, cutoff, lengths, shift = 0, grades = Int[]) = Float64[]
function _asked_moves(r, values, cutoff, lengths, shift = 0, grades = Int[])
    length(lengths) > 1 || return Float64[]
    least = length(values) < length(lengths) ? 0.0 : Float64(last(values))
    return _asked(r, least, cutoff, lengths, shift, grades) ? _moves(r, lengths, shift) : Float64[]
end
_peaks(x) = Float64[maximum(abs, row; init = 0.0) for row in eachrow(x)]
# The largest value of a product and of its rounding.
function _product_bound(t, d, peaks)
    t.kind === :one && return 1.0, 0.0
    t.kind === :e && return peaks[3][t.channel], 0.0
    if t.kind in (:y, :u)
        x = peaks[t.kind === :y ? 1 : 2][t.channel]
        return x, _move(x, _channel(d, t)[2][t.channel], _level(_channel(d, t)[3], t.channel), _floor_of(d, t))
    end
    v, e = 1.0, 0.0
    for a in t.args
        v, e = _times(v, e, _product_bound(a, d, peaks)...)
    end
    return v, e
end
# The product of two numbers and the most that moves of both can change, (|v|+e)(|x|+h)-|v x| without cancellation.
_times(v, e, x, h) = v * x, e * (abs(x) + h) + abs(v) * h

# An online fit keeps the norms beside its factor, so to ask costs nothing.
struct _OnlineRounding
    share::Vector{Float64}
    norms::Vector{Float64}
end
Base.getindex(r::_OnlineRounding, kept) = _OnlineRounding(r.share[kept], r.norms[kept])
_moves(r::_OnlineRounding, lengths, shift = 0) = r.share .+ _shares(r.norms, lengths, shift)
_asked(r::_OnlineRounding, least, cutoff, lengths, shift, grades) =
    _within_reach(least, cutoff, _moves(r, lengths, shift), grades)

# Pass over a record for a product or a function.
function _pass_rounding(t, d, w)
    _still(t, d) && return 0.0
    if t.kind === :basis && 1 <= length(t.args) <= 3 && all(a -> a.kind in (:y, :u), t.args)
        ranges = Tuple(view(_channel(d, a)[1], a.channel, (w + 1 - a.lag):(size(d.y, 2) - a.lag)) for a in t.args)
        codes, hides = Tuple(_is_code(d, a) for a in t.args), Tuple(_hides(d, a) for a in t.args)
        floors = Tuple(_floor_of(d, a) for a in t.args)
        levels = Tuple(_level(_channel(d, a)[3], a.channel) for a in t.args)
        # Compiling the pass for one function pays off in long records only.
        f = size(d.y, 2) < 5000 ? _AnyFunction(t.f) : t.f
        spacings = Tuple(_channel(d, a)[2][a.channel] for a in t.args)
        moved = _unless_error(() -> _function_rounding(f, ranges, codes, hides, levels, spacings, floors), NaN)
        isfinite(moved) && return moved
    end
    return try
        _small_norm(last(_spread(t, d, k)) for k in (w + 1):size(d.y, 2))
    catch err
        err isa Union{DomainError, OverflowError, DivideError} || rethrow()
        throw(EstimationError(:undefined_term, sprint(showerror, err)))
    end
end
struct _AnyFunction
    f::Any
end
(g::_AnyFunction)(x) = Float64(g.f(x))::Float64
(g::_AnyFunction)(x, z) = Float64(g.f(x, z))::Float64
(g::_AnyFunction)(x...) = Float64(g.f(x...))::Float64
# A norm that does not lose the smallest Float64 steps, whose sum in `hypot` is one step again.
_small_norm(values) = (v = foldl(_add_square, values; init = (0.0, 0.0)); _root(v))
_add_square((large, small), e) = e > 0x1p-400 ? (hypot(large, e), small) : (large, hypot(small, ldexp(e, 500)))
_root((large, small)) = hypot(large, ldexp(small, -500))
function _function_rounding(f::F, xs::NTuple{N, Any}, codes, hides, levels, spacings, floors) where {F, N}
    total = (0.0, 0.0)
    for k in eachindex(xs[1])
        a = ntuple(i -> Float64(xs[i][k]), Val(N))
        y, e = Float64(f(a...)), 0.0
        N > 1 && (moves = ntuple(i -> _is_exact(a[i], spacings[i], levels[i], floors[i], codes[i], hides[i]) ? 0.0 : _move(a[i], spacings[i], levels[i], floors[i]), Val(N)))
        for i in 1:N
            _is_exact(a[i], spacings[i], levels[i], floors[i], codes[i], hides[i]) && continue
            h = _move(a[i], spacings[i], levels[i], floors[i])
            e += max(abs(Float64(f(Base.setindex(a, a[i] + h, i)...)) - y), abs(Float64(f(Base.setindex(a, a[i] - h, i)...)) - y))
        end
        N > 1 && (e = max(e, _together(x -> abs(Float64(f(x...)) - y), a, moves)))
        total = _add_square(total, e)
    end
    return _root(total)
end

# Arguments can also move at once. `p > 0.3 && q > 0.3` changes with both of two numbers at 0.3, and with neither alone.
function _together(change::F, x::NTuple{N, Float64}, moves) where {F, N}
    count(!iszero, moves) > 1 || return 0.0
    largest = 0.0
    for c in 0:(2^N - 1)
        largest = max(largest, change(ntuple(i -> x[i] + (isodd(c >> (i - 1)) ? moves[i] : -moves[i]), Val(N))))
    end
    return largest
end

# A term at sample k, and what rounding of its signals can change there, to first order. A code is exact
# `inside` a function. In a column of its own it counts like any number, since every entry is rounded anyway.
function _spread(t::Term, d, k, inside = false)::Tuple{Float64, Float64}
    t.kind === :one && return 1.0, 0.0
    t.kind === :e && return d.e[t.channel, k - t.lag], 0.0
    if t.kind === :y || t.kind === :u
        c = t.channel
        data, spacing, levels = _channel(d, t)
        x, level = Float64(data[c, k - t.lag]), _level(levels, c)
        floor = _floor_of(d, t)
        inside && _is_exact(x, spacing[c], level, floor, _is_code(d, t), _hides(d, t)) && return x, 0.0
        return x, _move(x, spacing[c], level, floor)
    end
    t.kind === :mul || return _function_spread(t, d, k, nothing)
    v, e = 1.0, 0.0
    for a in t.args
        v, e = _times(v, e, _spread(a, d, k, inside)...)
    end
    return v, e
end
# The larger change of the two directions, for one argument after the other, or that of all at once. Outside the domain of
# the function the other direction counts. A known value `v` saves the call that a user can notice.
function _function_spread(t, d, k, v)::Tuple{Float64, Float64}
    # Without a wrapper Julia would compile all of this for every function.
    f, T = _AnyFunction(t.f), eltype(d.y)
    length(t.args) == 1 || return _function_spread(f, T, [_spread(a, d, k, true) for a in t.args], v)
    # The usual function, without a vector for its arguments.
    x, h = _spread(t.args[1], d, k, true)
    y::Float64 = isnothing(v) ? _function_value(f, T, (x,)) : v
    return y, max(_function_change(f, T, y, (x,), 1, h), _function_change(f, T, y, (x,), 1, -h))
end
function _function_spread(f, ::Type{T}, parts::Vector, v) where {T}
    x = Tuple(first.(parts))
    y = isnothing(v) ? _function_value(f, T, x) : v
    e = sum(i -> max(_function_change(f, T, y, x, i, last(parts[i])), _function_change(f, T, y, x, i, -last(parts[i]))), eachindex(x))
    # Up to six arguments. More would take too many calls.
    length(x) > 6 && return y, e
    return y, max(e, _together(z -> (v = _unless_error(() -> abs(_function_value(f, T, z) - y), NaN); isfinite(v) ? v : 0.0), x, Tuple(last.(parts))))
end
# A function may take only the number type of the record. Then an argument moves by a whole spacing of it, and half
# of the change counts.
function _function_value(f, ::Type{T}, x) where {T}
    return try
        Float64(f(x...))
    catch err
        err isa MethodError && T !== Float64 || rethrow()
        Float64(f(T.(x)...))
    end
end
function _function_change(f, ::Type{T}, y, x, i, h) where {T}
    x[i] + h == x[i] && return 0.0 # also half a spacing beside a power of two
    z = try
        abs(Float64(f(Base.setindex(x, x[i] + h, i)...)) - y)
    catch err
        err isa Union{InterruptException, OutOfMemoryError, StackOverflowError} && rethrow()
        err isa MethodError && T !== Float64 ?
            _unless_error(() -> abs(Float64(f(T.(Base.setindex(x, x[i] + 2h, i))...)) - y) / 2, NaN) : NaN
    end
    return isfinite(z) ? z : 0.0
end

# The numbers of singular values above `cutoff` that are possible if column j changes by at most `moves[j]`
# and everything else moves a value by at most `doubt`. P has the right singular vectors of the design as
# columns, S the values, and the columns have the units of `moves`. Two exact bounds instead of the
# sum of all moves, since a coarse column says nothing about a direction that it has no part in.
# Above: with m values left out, the vectors m+1 to the last span a space on which the design is no longer
# than S[m+1], plus the moves. Below: on the span of the first m the design is at least S[m] long, and the
# moves are at most the share `lost` of that, by Cauchy-Schwarz.
function _moved_ranks(S, P, moves, cutoff, doubt)
    r = length(S)
    top = r
    # Directions that fewer rows than columns do not reach have the value zero.
    part = r == length(moves) ? zeros(r) : max.(0.0, 1 .- vec(sum(abs2, P; dims = 2)))
    for i in r:-1:1
        part .+= abs2.(view(P, :, i))
        S[i] + doubt + min(norm(moves), sum(moves .* sqrt.(part))) <= cutoff || break
        top = i - 1
    end
    low, lost = 0, 0.0
    for i in 1:r
        S[i] > 0 || break
        lost = hypot(lost, sum(j -> moves[j] * abs(P[j, i]), eachindex(moves)) / S[i])
        S[i] * (1 - lost) - doubt > cutoff || break
        low = i
    end
    return max(1, low):max(1, top)
end
