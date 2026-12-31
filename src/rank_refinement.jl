# Resolve nearly dependent columns without inflating the rank threshold.
# For X = U*S*V', a rounded V still defines an almost orthogonal change
# of basis. Re-form B = X*V from the *original* rows. Weak directions
# then have small column norms, instead of arising from the cancellation
# of two large columns inside a second Householder factorization.
#
# Accumulate the low parts of both the product (FMA) and the sum
# (TwoSum), as in the compensated dot product of Ogita, Rump & Oishi.
# This is a refinement and not a guarantee of correct rounding.
function _rotate_design!(B, X, Vt)
    T = eltype(X)
    n, p = size(X)
    size(Vt) == (p, p) && size(B) == (n, p) ||
        throw(DimensionMismatch("invalid singular-vector basis"))
    @inbounds for k in 1:p, i in 1:n
        s = e = zero(T)
        for j in 1:p
            a, b = X[i, j], Vt[k, j]
            ab = a * b
            t = s + ab
            v = t - s
            e += (s - (t - v)) + (ab - v) + fma(a, b, -ab)
            s = t
        end
        B[i, k] = s + e
    end
    return B
end

# One-sided Jacobi for a matrix whose columns have very different lengths. LAPACK reduces a matrix to
# two diagonals first. That mixes the columns and rounds the short ones relative to the longest, by
# up to two fifths of what the rank decision allows for in our tests. Rotations of pairs of columns
# keep a relative precision (Demmel and Veselic 1992). Overwrites B, and V too if there is one. False
# if it did not converge.
function _jacobi!(B, V = nothing)
    n, p = size(B)
    peak = maximum(abs, B; init = 0.0)
    # Squares of the lengths have to stay in the number range, also for signals in extreme units.
    shift = iszero(peak) || !isfinite(peak) ? 0 : exponent(peak)
    B .= ldexp.(B, -shift)
    done = _jacobi_sweeps!(B, V, max(n, p) * eps(Float64))
    B .= ldexp.(B, shift)
    return done
end
function _jacobi_sweeps!(B, V, tol)
    p = size(B, 2)
    for _ in 1:60
        changed = false
        for j in 2:p, i in 1:(j - 1)
            a, b = view(B, :, i), view(B, :, j)
            aa, bb, ab = dot(a, a), dot(b, b), dot(a, b)
            # A column 1e-146 times shorter than the longest cannot change a rank.
            min(aa, bb) > floatmin(Float64) / eps(Float64) && abs(ab) > tol * sqrt(aa) * sqrt(bb) || continue
            z = (bb - aa) / 2ab
            t = copysign(1.0, z) / (abs(z) + hypot(1.0, z))
            c = 1 / sqrt(1 + t^2)
            _rotate_pair!(B, i, j, c, c * t)
            isnothing(V) || _rotate_pair!(V, i, j, c, c * t)
            changed = true
        end
        changed || return true
    end
    return false
end
function _rotate_pair!(M, i, j, c, s)
    return @inbounds @simd for k in axes(M, 1)
        x, y = M[k, i], M[k, j]
        M[k, i], M[k, j] = c * x - s * y, s * x + c * y
    end
end

# A QR factorization keeps the relative precision of each column as well.
function _graded_values(A)
    R = Matrix{Float64}(qr!(A).R)
    B = size(R, 1) < size(R, 2) ? permutedims(R) : R
    return _jacobi!(B) ? sort!([norm(b) for b in eachcol(B)]; rev = true) : svdvals!(R)
end

# The default of `svd` is a divide and conquer method of LAPACK. Up to 25 columns it is a QR iteration.
# Above, its small singular directions are accurate only to roundings of the *largest* value, which is
# the size of the rank cutoff, and one in seven open ranks near the cutoff passed as clear. So keep the
# QR iteration there. Smaller designs give the same bits either way.
_accurate_svd(A; full = false) = _plain(minimum(size(A)) > 25 ? svd(A; full, alg = LinearAlgebra.QRIteration()) : svd(A; full))
# A transposed matrix gives transposed factors. The way around a failure of LAPACK does not.
_plain(F::LinearAlgebra.SVD{T}) where {T} = LinearAlgebra.SVD(convert(Matrix{T}, F.U), F.S, convert(Matrix{T}, F.Vt))
_accurate_svd!(A) = minimum(size(A)) > 25 ? svd!(A; full = false, alg = LinearAlgebra.QRIteration()) : svd!(A; full = false)

# LAPACK can stop without convergence on a harmless design with light and heavy rows, seen once in
# some 300,000 online fits. Its QR iteration stops there as well. A reflection mixes the rows, and
# undoing it returns the same decomposition. The short columns of a rotated design stay accurate.
function _mirrored_svd(A; full = false)
    n, p = size(A)
    v = [1 + one(eltype(A)) / i for i in 1:n]
    v ./= norm(v)
    H = qr!(A - (2v) * (v'A))
    F = _accurate_svd(full && n > p ? [H.R; zeros(eltype(A), n - p, p)] : H.R; full)
    U = H.Q * F.U
    return LinearAlgebra.SVD(U - (2v) * (v'U), F.S, F.Vt)
end

function _svd(A; full = false)
    return try
        _accurate_svd(A; full)
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        _mirrored_svd(A; full)
    end
end

# Overwrites Z. `fresh()` returns its values again if LAPACK stops half way.
function _svd!(fresh::F, Z) where {F}
    return try
        _accurate_svd!(Z)
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        _mirrored_svd(fresh())
    end
end

# The decomposition of rotated rows, whose columns have very different lengths, for two purposes. U, S
# and Vt are those of LAPACK, and a solution takes them. The other vectors differ in the last digits, and
# in symmetric designs with coefficients of 1e13 they lost a cancellation that these keep. `values` and
# `basis` are the singular values and right vectors with a relative precision in each, and a rank decision
# takes them. `left` are their left vectors, empty unless asked for.
struct _Refined{T}
    U::Matrix{T}
    S::Vector{T}
    Vt::Matrix{T}
    values::Vector{T}
    basis::Matrix{T}
    left::Matrix{T}
end
Base.getproperty(F::_Refined, s::Symbol) = s === :V ? getfield(F, :Vt)' : getfield(F, s)
_refinement(G::_Refined) = G
_refinement(G::LinearAlgebra.SVD{T}) where {T} = _Refined{T}(G.U, G.S, G.Vt, G.S, G.V, G.U)
# `H` is a QR factorization of the matrix behind `G`.
function _refinement(G::LinearAlgebra.SVD{T}, H; left = false) where {T}
    p = size(H.R, 2)
    B, V = Matrix{Float64}(H.R), Matrix{Float64}(I, p, p)
    _jacobi!(B, V) || return _refinement(G)
    S = [norm(b) for b in eachcol(B)]
    order = sortperm(S; rev = true)
    S, B, V = S[order], B[:, order], V[:, order]
    # A column that vanishes can leave a residue of rounding, too short for the rotations above to turn it.
    r = count(>(ldexp(first(S), -480)), S)
    B[:, 1:r] ./= transpose(view(S, 1:r))
    # Any directions beside the others do for values of zero.
    left && r < p && (B[:, (r + 1):p] = (qr(B[:, 1:r]).Q * Matrix{Float64}(I, p, p))[:, (r + 1):p])
    return _Refined{T}(G.U, G.S, G.Vt, S, V, left ? H.Q * T.(B) : zeros(T, 0, 0))
end
_refinement(A::AbstractMatrix) = _refinement!(() -> copy(A), copy(A))
# Overwrites B, and `fresh()` returns it again. LAPACK loses the short columns of a matrix with fewer
# than 11/6 rows per column, and gains of nearly equal terms with them. With more rows it starts with a
# QR factorization, which keeps them. So give it one.
function _refinement!(fresh::F, B; left = false) where {F}
    H = qr(B)
    size(B, 1) < 2size(B, 2) || return _refinement(_svd!(fresh, B), H; left)
    G = _svd(H.R)
    return _refinement(LinearAlgebra.SVD(H.Q * G.U, G.S, G.Vt), H; left)
end

_weak_direction(X, S) =
    minimum(size(X)) > 1 && first(S) > 0 && last(S) <= sqrt(eps(eltype(X))) * first(S)

# With `columns` the result is that of `X ./ columns'`, without the rounding of this division. In the
# rotation a relative error of a factor changes each singular value by a relative error only.
function _refined_svd(X, F = _svd(X), columns = nothing, rows = nothing; left = false)
    _weak_direction(X, F.S) || return _refinement(F)
    if size(X, 1) < size(X, 2)
        # The right vectors do not span all columns, so rotating them would lose a part of X.
        # The left ones are a complete basis of the rows.
        G = _refined_svd(permutedims(X), LinearAlgebra.SVD(permutedims(F.Vt), F.S, permutedims(F.U)), nothing, columns; left = true)
        return _Refined(permutedims(G.Vt), G.S, permutedims(G.U), G.values, G.left, G.basis)
    end
    # The first thin left factor is no longer needed. Reuse its buffer.
    work = Base.mightalias(X, F.U) ? similar(F.U) : F.U
    Vt = isnothing(columns) ? F.Vt : F.Vt ./ transpose(columns)
    rotate!(B) = (_rotate_design!(B, X, Vt); isnothing(rows) ? B : B ./= rows)
    R = _refinement!(() -> rotate!(similar(work)), rotate!(work); left)
    return _Refined(R.U, R.S, R.Vt * F.Vt, R.values, F.V * R.basis, R.left)
end

# Compensated residual in unrotated coordinates. Include the response
# in the sum so cancellation against it also contributes a low part.
@inline function _ls_residual_parts(A, i, z, b)
    s, e = z, zero(z)
    @inbounds for j in eachindex(b)
        x, a = -A[i, j], b[j]
        prod = x * a
        t = s + prod
        v = t - s
        e += (s - (t - v)) + (prod - v) + fma(x, a, -prod)
        s = t
    end
    return s, e
end

@inline function _ls_residual(A, i, z, b)
    s, e = _ls_residual_parts(A, i, z, b)
    return s + e
end

function _ls_residual!(r, A, y, b)
    for i in eachindex(y)
        r[i] = _ls_residual(A, i, y[i], b)
    end
    return r
end
