# A second QR on a compressed matrix cannot undo roundoff from the first
# compression. Replay only genuinely compressed designs. Keep the
# original capacity, term evaluation precision, weighting and row order.
_compressed(X, ds, w) = size(X, 1) < sum(d -> length(d) - w, ds)
include("wide_blocks.jl")

# Before QR, extreme-valued rows can lose a weak direction or overflow
# even if the final coefficients are representable. Store the exponent
# of a common binary shift per operand. LS uses two (X and y). Reports
# and IV normalize each column and can carry one exponent per column.
function _balance_group!(A, n, carry, cols, previous; shift_carry = true)
    T = eltype(A)
    prior = carry == 0 ? zero(T) : maximum(abs, view(A, 1:carry, cols))
    incoming = maximum(abs, view(A, (carry + 1):n, cols))
    bound = max(
        iszero(prior) ? typemin(Int) : exponent(prior) + previous,
        iszero(incoming) ? typemin(Int) : exponent(incoming)
    )
    bound == typemin(Int) && return 0
    shift = _working_power(T, bound)
    # A wide LS carry owns the actual factor and shifts it separately.
    if shift_carry && shift != previous
        for j in cols, i in 1:carry
            A[i, j] = _replay_shift(A[i, j], shift - previous)
        end
    end
    if !iszero(shift)
        for j in cols, i in (carry + 1):n
            A[i, j] = _replay_shift(A[i, j], shift)
        end
    end
    return shift
end

_working_power(T, e) = exponent(sqrt(floatmin(T))) <= e < exponent(sqrt(floatmax(T))) ? 0 : e

function _balance_block!(A, n, carry, powers)
    p = size(A, 2)
    if length(powers) == 2
        powers[1] = _balance_group!(A, n, carry, 1:(p - 1), powers[1])
    else
        for j in 1:(p - 1)
            powers[j] = _balance_group!(A, n, carry, j:j, powers[j])
        end
    end
    powers[end] = _balance_group!(A, n, carry, p:p, powers[end])
    return nothing
end

_block_peaks(T, ranges) = reshape(T[maximum(abs, r) for r in ranges], 1, :)

function _replay_block!(transform, X, source; ls = false)
    (; ts, ds, w, output, weighting, errors) = source
    # X and y are disjoint views of this single augmented design buffer.
    A = parent(X)
    size(A, 2) == length(ts) + 1 || throw(DimensionMismatch("invalid block buffer"))
    wide = ls && eltype(X) === Float32 && size(X, 1) == size(A, 2) ? _wide_carry(size(A, 2)) : nothing
    n = _buildmatrix!(A, ts, ds, w, output, weighting, errors, nothing, transform, nothing, wide)
    n == size(X, 1) || throw(DimensionMismatch("row count changed during replay"))
    return nothing
end

# Common binary shifts commute with row compression in exact arithmetic.
# Check original rows as well as the compressed operands. A lost low bit
# need not round the shifted value all the way to zero.
@inline function _replay_shift(x, e)
    iszero(e) && return x
    z = ldexp(x, -e)
    isfinite(z) || throw(EstimationError(:overflow, "nonfinite shifted block entry"))
    ldexp(z, e) == x || throw(EstimationError(:underflow, "lossy shift during block replay"))
    return z
end

# ex is one shift for the design or one per column.
function _replay_ls!(X, source, Vt, ex, ey, coef = nothing)
    p = size(X, 2)
    raw = Matrix{eltype(X)}(undef, 1, p)
    rotated = similar(raw)
    return _replay_block!(X, source; ls = true) do A, i
        for j in 1:p
            raw[1, j] = _replay_shift(A[i, j], ex isa Integer ? ex : ex[j])
        end
        row = isnothing(Vt) ? raw : _rotate_design!(rotated, raw, Vt)
        for j in 1:p
            A[i, j] = row[1, j]
        end
        y = _replay_shift(A[i, p + 1], ey)
        A[i, p + 1] = isnothing(coef) ? y : _ls_residual(raw, 1, y, coef)
    end
end

# X represents the compressed X_original / 2^ex. Balance the whole augmented
# operand without forming the penalty / 2^ex first.
function _stacked_penalty(X, ex, penalty)
    T = eltype(X)
    d = maximum(penalty)
    iszero(d) && return [X;Diagonal(penalty)], ex
    bound = max(exponent(maximum(abs, X)) + ex, exponent(d))
    shift = _working_power(T, bound)
    top = _replay_shift.(X, shift - ex)
    return [top;Diagonal(_replay_shift.(penalty, shift))], shift
end

_lengths(scales) = [iszero(v) ? 1.0 : v for (_, v) in scales]

# Preserve training-normalized coordinates for the spectrum and probes.
# Column metadata and ranges were already computed on the first pass.
function _replay_report!(Z, X, source, scales, Vt)
    p = length(scales)
    raw = Matrix{Float64}(undef, 1, p)
    rotated = similar(raw)
    # The peaks are powers of two. See `_refined_svd` for the lengths.
    turn = Vt ./ transpose(_lengths(scales))
    _replay_block!(X, source) do A, i
        for j in 1:p
            peak = first(scales[j])
            raw[1, j] = iszero(peak) ? 0.0 : Float64(A[i, j]) / peak
        end
        _rotate_design!(rotated, raw, turn)
        for j in 1:p
            A[i, j] = rotated[1, j]
        end
    end
    G = _refinement!(() -> X, copyto!(Z, X))
    return _Refined(G.U, G.S, G.Vt * Vt, G.values, Vt' * G.basis, G.left)
end

# Either IV subspace can be weak. Rotate flagged partitions only, but
# recompress [X Z y] jointly so canonical cosines use one left basis.
function _iv_row!(A, i, offset, part, raw, rotated)
    for j in eachindex(part.scales)
        raw[1, j] = Float64(A[i, offset + j]) / part.scales[j]
    end
    row = isnothing(part.rotation) ? raw : _rotate_design!(rotated, raw, part.rotation)
    for j in eachindex(part.scales)
        A[i, offset + j] = row[1, j]
    end
    return
end

function _iv_replayed(A, part, tol)
    B = Matrix{Float64}(A)
    F = _svd(B)
    r = count(>(tol * first(F.S)), F.S)
    return (; basis = F.U[:, 1:r], rank = r, scaled = B, scales = part.scales, rotation = part.rotation)
end

function _blocked_iv!(A, source, p, ranges, tol)
    q = size(A, 2) - p
    # Peaks of triangular factors depend on the block partition. Use
    # maxima of the original weighted terms, as in the dense IV path.
    peaks = map(r -> maximum(abs, r), ranges)
    peaks[iszero.(peaks)] .= 1
    scaled = reshape(ldexp.(peaks, -source.powers[1:(end - 1)]), 1, :)
    X, Z = view(A, :, 1:p), view(A, :, (p + 1):(p + q))
    x = _iv_space(X, tol, scaled[:, 1:p]; screen = true)
    z = _iv_space(Z, tol, scaled[:, (p + 1):end]; screen = true)
    x = (; x..., scales = peaks[1:p])
    z = (; z..., scales = peaks[(p + 1):end])
    isnothing(x.rotation) && isnothing(z.rotation) && return x, z
    a, b = Matrix{Float64}(undef, 1, p), Matrix{Float64}(undef, 1, q)
    ar, br = similar(a), similar(b)
    _replay_block!(A, source) do R, i
        _iv_row!(R, i, 0, x, a, ar)
        _iv_row!(R, i, p, z, b, br)
        R[i, end] = _replay_shift(R[i, end], source.powers[end])
    end
    return _iv_replayed(X, x, tol), _iv_replayed(Z, z, tol)
end
