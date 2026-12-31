# On a lost record-weight product, lift the entire operand by one common
# power of two. Ordinary data take the original multiplication path.
# The smallest Float32/64 subnormal needs precision(T)-1 bits to become
# normal, plus at most half the number of Int bits for 1/sqrt(n).
abstract type _RecordWeighting end
mutable struct _RecordLift <: _RecordWeighting
    x::Int
    y::Int
end

_record_lift(::Type{T}) where {T} = precision(T) - 1 + 4 * sizeof(Int)
_column_weight(mode, s, j) = s
_weight_exponents(w::_RecordLift) = (w.x, w.y)
_weight_exponents(w) = (0, 0)

@inline function _record_scales(T, n, weighting)
    weighting === :rows && return (one(T), one(T))
    s = inv(sqrt(T(n)))
    a, b = _weight_exponents(weighting)
    return ldexp(s, a), ldexp(s, b)
end

# Compare at the data precision in a normal exponent range. Checking
# only for zero misses the rounding of one subnormal into another.
@inline function _lost_weight(x::T, s::T, z::T) where {T}
    (abs(z) >= floatmin(T) || iszero(x) || isone(s)) && return false
    k = _record_lift(T)
    return ldexp(z, k) != x * ldexp(s, k)
end

# The product with a record weight rounds each regressor a second time. See `_rank_decision`.
_weight_doubt(p, T, weighted) = weighted ? sqrt(p) * Float64(eps(T)) / 2 : 0.0

@noinline _weight_loss() = throw(
    EstimationError(
        :underflow,
        "record weighting loses precision in the working range, rescale channels"
    )
)

# A prefix of the current row may already have been evaluated. Never
# read uninitialized slots. Carried QR rows have their own exponent,
# so update the exponent in place instead of expanding those entries.
function _lift_weights!(A, carry, row, j, mode, s, powers, ranges, transform)
    mode isa _RecordLift && isnothing(transform) || _weight_loss()
    p = size(A, 2)
    k = _record_lift(eltype(A))
    if j == p
        iszero(mode.y) || _weight_loss()
        mode.y = k
        cols = p:p
        carry > 0 && (powers[end] += k)
    else
        iszero(mode.x) || _weight_loss()
        mode.x = k
        cols = 1:(p - 1)
        carry > 0 && (powers[1] += k)
    end
    for q in cols
        for i in (carry + 1):(q < j ? row : row - 1)
            lifted = ldexp(A[i, q], k)
            isfinite(lifted) || _weight_loss()
            A[i, q] = lifted
        end
        if q < p && !isnothing(ranges)
            lo, hi = ranges[q]
            if lo <= hi
                lo, hi = ldexp(lo, k), ldexp(hi, k)
                isfinite(lo) && isfinite(hi) || _weight_loss()
                ranges[q] = (lo, hi)
            end
        end
    end
    return ldexp(s, k)
end

# Stored X and y have physical exponents powers minus lifts. The same
# lifted record weights are used for each row in a weak replay.
function _record_source(X, ts, ds, w, output, weighting, errors, powers, ranges)
    kx, ky = _weight_exponents(weighting)
    if iszero(kx) && iszero(ky)
        (isnothing(powers) || !_compressed(X, ds, w)) && return nothing
    else
        powers = isnothing(powers) ? [-kx, -ky] : powers .- (kx, ky)
    end
    return (; ts, ds, w, output, weighting, errors, powers, ranges)
end

function _record_penalty(weight, replay)
    isnothing(replay) && return weight
    kx, _ = _weight_exponents(replay.weighting)
    return iszero(kx) ? weight : ldexp(Float64(weight), kx)
end

# Preserve the design lift when stacking the penalty. Returning to raw
# units here could erase the very weighted contribution that triggered
# the lift. The relative penalty is unchanged since both blocks share it.
function _record_augmented(X, ex, penalty, replay)
    k, _ = _weight_exponents(replay.weighting)
    iszero(k) && return _stacked_penalty(X, ex, penalty)
    lifted = ldexp.(penalty, k)
    all(isfinite, lifted) || _weight_loss()
    B, e = _stacked_penalty(X, ex + k, lifted)
    return B, e - k
end
