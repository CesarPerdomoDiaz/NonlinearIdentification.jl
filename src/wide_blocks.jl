# Compressed Float32 least squares and FROLS. Repeatedly rounding a growing
# factor to Float32 can swamp small residuals even with condition one.
# Keep R' (contiguous row updates) and one incoming row in Float64.
# The first p rows of A carry a Float32 snapshot for existing scale
# checks and unpenalized solves. Never feed their error back into R.
mutable struct _WideCarry
    L::Matrix{Float64}
    row::Vector{Float64}
    xroom::Int
    yroom::Int
    xmin::Float32
    ymin::Float32
end
_wide_carry(p) = _WideCarry(
    zeros(Float64, p, p), Vector{Float64}(undef, p),
    typemax(Int), typemax(Int), Inf32, Inf32
)

# Number of exact divisions by two before the lowest set bit is lost.
# In units of the least subnormal a normal Float32 is its 24-bit integer
# significand times 2^(biased_exponent-1). Subnormals have no such shift.
@inline function _shift_room(x::Float32)
    iszero(x) && return typemax(Int)
    bits = reinterpret(UInt32, x)
    e = Int((bits >> 23) & 0xff)
    return max(e - 1, 0) + min(trailing_zeros(bits), 23)
end

function _shift_room_after(room, delta)
    room == typemax(Int) && return room
    delta <= room || throw(EstimationError(:underflow, "lossy shift of earlier block rows"))
    return room - delta
end

function _wide_factor!(state)
    L = state.L
    for j in axes(L, 2), i in (j + 1):size(L, 1)
        L[j, i], L[i, j] = L[i, j], 0.0
    end
    return L
end

function _compress_ls32!(A, n, carry, powers, state)
    L, v = state.L, state.row
    p = length(v)
    xr, yr = state.xroom, state.yroom
    xmin, ymin = state.xmin, state.ymin
    if !isnothing(powers)
        # Account for any change of binary units, including a late
        # record-weight lift. Replay already uses fixed operand units.
        x, y = powers
        # A rounded copy of a tiny computed residual can lose bits when
        # shifted even though the original data and live factor do not.
        # Check the prior rows in their current units and shift only L.
        powers[1] = _balance_group!(A, n, carry, 1:(p - 1), x; shift_carry = false)
        powers[2] = _balance_group!(A, n, carry, p:p, y; shift_carry = false)
        # Only unshifted first passes can use the residual score.
        if !iszero(powers[1]) || !iszero(powers[2])
            xmin = ymin = 0.0f0
        end
        if carry > 0 && (x != powers[1] || y != powers[2])
            dx, dy = powers[1] - x, powers[2] - y
            xr, yr = _shift_room_after(xr, dx), _shift_room_after(yr, dy)
            for j in 1:p, k in j:p
                L[k, j] = _replay_shift(L[k, j], k == p ? dy : dx)
            end
        end
    end
    # Givens on [R; v']. A previous row of R is never inserted twice.
    @inbounds for i in (carry + 1):n
        for k in 1:(p - 1)
            v[k] = A[i, k]
            if !isnothing(powers)
                x = A[i, k]
                xr = min(xr, _shift_room(x))
                xmin = ifelse(0 < abs(x) < xmin, abs(x), xmin)
            end
        end
        v[p] = A[i, p]
        if !isnothing(powers)
            y = A[i, p]
            yr = min(yr, _shift_room(y))
            ymin = ifelse(0 < abs(y) < ymin, abs(y), ymin)
        end
        for j in 1:p
            b = v[j]
            iszero(b) && continue
            a = L[j, j]
            h = hypot(a, b)
            # The rounding of equal columns, as with many lags of an input that rests, shrinks by
            # 1e-16 at each lag until it is no normal number, and then c and s are no rotation. No
            # Float32 column is shorter than 1e-45, so leaving that value out changes nothing.
            !iszero(a) && h < floatmin(Float64) && continue
            L[j, j] = h
            c, s = a / h, b / h
            @simd for k in (j + 1):p
                u, t = L[k, j], v[k]
                L[k, j] = c * u + s * t
                v[k] = c * t - s * u
            end
        end
    end
    state.xroom, state.yroom = xr, yr
    state.xmin, state.ymin = xmin, ymin
    for j in 1:p, k in 1:p
        A[j, k] = L[k, j]
        isfinite(A[j, k]) || throw(EstimationError(:overflow, "nonfinite block QR, rescale channels"))
    end
    return nothing
end

# A small coefficient can be lost to cancellation in the projected
# correction even on a well-conditioned design. Express the response
# norm in units of its least occupied input bit. Keep full replay if
# this would require a shift under the existing Float32 scale policy.
function _score_range(wide)
    wide.yroom == typemax(Int) && return true # zero response
    low = exponent(nextfloat(0.0f0)) + wide.yroom
    p = size(wide.L, 1) - 1
    magnitude = norm(view(wide.L, p + 1, :))
    iszero(magnitude) && return false
    ey = exponent(magnitude)
    iszero(_working_power(Float32, ey - low)) || return false
    # A tiny design entry can carry the entire contrast even at kappa=1.
    # Screen the product span too. Two compensated Float64 parts must
    # still leave room for a Float32 result. This is a conservative
    # dispatch heuristic, not a componentwise accuracy guarantee.
    0 < wide.xmin < Inf32 && 0 < wide.ymin < Inf32 || return false
    ex = exponent(norm(view(wide.L, 1:p, 1:p)))
    return ex - exponent(wide.xmin) + ey - exponent(wide.ymin) <=
        2precision(Float64) - precision(Float32)
end

# Only for unshifted strong Float32 QR. Keep the original row replay for
# the residual, but accumulate X'r instead of triangularizing X again.
struct _ResidualScore
    b::Vector{Float64}
    hi::Vector{Float64}
    lo::Vector{Float64}
end

@inline function (s::_ResidualScore)(A, i)
    # Preserve the low part even when the response has a large
    # component orthogonal to the design. Rounding r first can erase
    # the entire projection onto a different regressor.
    a0, e = _ls_residual_parts(A, i, Float64(A[i, end]), s.b)
    r = a0 + e
    u = r - a0
    tail = (a0 - (r - u)) + (e - u)
    @inbounds @simd for j in eachindex(s.b)
        x, h = Float64(A[i, j]), s.hi[j]
        a = x * r
        t = h + a
        v = t - h
        s.lo[j] += (h - (t - v)) + (a - v) + (fma(x, r, -a) + x * tail)
        s.hi[j] = t
    end
    return nothing
end

function _score_solve(source, wide)
    (; ts, ds, w, output, weighting, errors) = source
    p = length(ts)
    # Keep pivoted QR and avoid rounding the estimate before replay.
    # A large first correction can swamp a much smaller second slope.
    L = LowerTriangular(view(wide.L, 1:p, 1:p))
    b = qr(transpose(parent(L)), ColumnNorm()) \ view(wide.L, p + 1, 1:p)
    row = Matrix{Float32}(undef, 1, p + 1)
    for _ in 1:_LS_PASSES
        # The incoming Givens row is dead after compression. Its first p
        # entries hold the low parts throughout the second pass.
        score = _ResidualScore(b, zeros(p), fill!(wide.row, 0.0))
        _buildmatrix!(row, ts, ds, w, output, weighting, errors, nothing, score)
        # Solve R'R delta = X'r with the original wide triangular factor.
        # Never form the Gram matrix. Rank and method were decided on Float32.
        g = score.hi
        for j in eachindex(g)
            g[j] += score.lo[j]
        end
        ldiv!(L, g)
        ldiv!(transpose(L), g)
        b .+= g
        _ls_settled(g, b) && break
    end
    return Float32.(b)
end
