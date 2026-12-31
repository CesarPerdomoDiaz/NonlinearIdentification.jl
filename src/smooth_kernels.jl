# The numbers behind a Volterra series. A kernel that dies out and changes little from lag to lag is a sum of a few
# smooth functions, the main directions of the prior covariance of Birpoutsoukis, Marconato, Lataire and Schoukens
# (Automatica 82, 2017). Filter the inputs with these functions, multiply the results, and the series is linear in its
# weights, however long its memory is. The size of the weights, the noise, and how fast and how smoothly the kernels
# die out follow from the data, by the largest marginal likelihood (MacKay, Neural Computation 4, 1992).

# `filters` has one row for each lag and one column for each function. For the kernels of degree `m` the first `counts[m]` of
# them enter the products, and the first `early[m]` filter products that were formed before. `followed[m]` is the share of a
# kernel of this shape that the products can follow, for one factor.
struct _KernelBasis
    filters::Matrix{Float64}
    counts::Vector{Int}
    early::Vector{Int}
    followed::Vector{Float64}
    inputs::Int
end

# A kernel is of the size exp(-lag/decay) and stays alike over about `smoothness` lags.
function _kernel_basis(n, inputs, decay, smoothness, functions; limit = 1500)
    P = Symmetric([exp(-(a + b) / decay - abs(a - b) / smoothness) for a in 0:(n - 1), b in 0:(n - 1)])
    F = eigen(P, (n - min(n, functions[1]) + 1):n)
    parts = cumsum(max.(F.values[end:-1:1], 0.0)) ./ tr(P)
    # What comes after 99.99 % costs time and changes nothing.
    counts = min.(functions, something(findfirst(>(0.9999), parts), length(parts)))
    kept = 1:counts[1]
    filters = F.vectors[:, end:-1:1][:, kept] .* sqrt.(max.(F.values[end:-1:1][kept], 0.0))' ./ sqrt(tr(P))
    # Ten inputs have 55 products of two. Share the functions among them if there would be more weights than `limit`.
    products(m) = length(_tuples(inputs, m))
    others = counts[1] * inputs + sum(m -> length(_tuples(inputs * counts[m], m)), 2:length(counts); init = 0)
    share = fld(limit - others, max(1, sum(products, 2:length(counts); init = 0)))
    early = [m == 1 ? counts[1] : clamp(share, counts[m], counts[1]) for m in eachindex(counts)]
    return _KernelBasis(filters, counts, early, parts[counts], inputs)
end

# All products of `m` out of `q` signals, each once, and in how many orders each can be written.
_tuples(q, m) = m == 1 ? [[i] for i in 1:q] : [[t; j] for j in 1:q for t in _tuples(j, m - 1)]
_orders(t) = factorial(length(t)) ÷ prod(i -> factorial(count(==(i), t)), unique(t))

# The root makes weights of equal size stand for one symmetric kernel.
function _products(Z, tuples)
    X = ones(size(Z, 1), length(tuples))
    for (column, t) in zip(eachcol(X), tuples)
        foreach(i -> column .*= view(Z, :, i), t)
        column .*= sqrt(_orders(t))
    end
    return X
end
_filtered(x, rows, lags, B) = [x[k - l] for k in rows, l in lags] * B

# The regressors for some samples of standardized inputs `v`, one block for each group of weights. Degree 1 has one group. Every
# higher degree has two: products of filtered inputs, and products of the inputs themselves that are filtered afterwards. A
# curve before the memory of a system puts its kernel on the diagonal, which smooth functions of two lags cannot follow.
function _kernel_columns(b, v, rows, lags)
    window = (first(rows) - last(lags)):(last(rows) - first(lags))
    v, rows = permutedims(v[:, window]), rows .- (first(window) - 1)
    Z = [_filtered(x, rows, lags, b.filters) for x in eachcol(v)]
    blocks = [reduce(hcat, Z)]
    for m in 2:length(b.counts)
        leading = reduce(hcat, [view(z, :, 1:b.counts[m]) for z in Z])
        push!(blocks, _products(leading, _tuples(size(leading, 2), m)))
        filters = view(b.filters, :, 1:b.early[m])
        push!(blocks, reduce(hcat, [_filtered(x, rows, lags, filters) for x in eachcol(_products(v, _tuples(b.inputs, m)))]))
    end
    return blocks
end
function _group_sizes(b)
    higher = [[length(_tuples(b.inputs * b.counts[m], m)), b.early[m] * length(_tuples(b.inputs, m))] for m in 2:length(b.counts)]
    return reduce(vcat, higher; init = [b.counts[1] * b.inputs])
end
# Which weights belong to each group, and to each degree.
function _groups(b)
    stops = cumsum(_group_sizes(b))
    groups = [(i == 1 ? 1 : stops[i - 1] + 1):stops[i] for i in eachindex(stops)]
    degrees = [m == 1 ? groups[1] : first(groups[2m - 2]):last(groups[2m - 1]) for m in eachindex(b.counts)]
    return groups, degrees
end

# Some consecutive samples of a recording with standardized inputs `v`. The sample before the first is there too.
struct _KernelBlock
    v::Matrix{Float64}
    y::Vector{Float64}
    samples::UnitRange{Int}
    weight::Float64
end

# Sums of squares and products over the samples, with the means taken off. `energy` has the sums of squares before that, which
# say how much rounding is left in `G`. The memory does not grow with the recording.
struct _KernelMoments
    G::Matrix{Float64}
    energy::Vector{Float64}
    b::Vector{Float64}
    yy::Float64
    n::Int
    means::Vector{Float64}
    ymean::Float64
end

# If neighbouring errors are alike by `correlation`, the errors of `x[k] - correlation * x[k-1]` are not.
_whitened(x::AbstractMatrix, correlation) = x[2:end, :] .- correlation .* view(x, 1:(size(x, 1) - 1), :)
_whitened(x::AbstractVector, correlation) = x[2:end] .- correlation .* view(x, 1:(length(x) - 1))
function _kernel_moments(b, lags, blocks, correlation)
    p = sum(_group_sizes(b))
    p <= 5000 || throw(ArgumentError("this series has $p weights, too many. Take a lower degree or fewer functions, as in SmoothDecay(functions=(100, 15, 5))"))
    return _moments_of(d -> reduce(hcat, _kernel_columns(b, d.v, _with_neighbour(d), lags)), p, blocks, correlation)
end
# `columns` returns the regressors of a block, and `target` what they shall explain, for the samples of the block and the one before.
_with_neighbour(d) = (first(d.samples) - 1):last(d.samples)
function _moments_of(columns, p, blocks, correlation; target = d -> view(d.y, _with_neighbour(d)))
    G, sums, c = zeros(p, p), zeros(p), zeros(p)
    yy = ysum = mass = 0.0
    for d in blocks
        X, t = _whitened(columns(d), correlation), _whitened(target(d), correlation)
        mul!(G, X', X, d.weight, 1.0)
        mul!(c, X', t, d.weight, 1.0)
        sums .+= d.weight .* vec(sum(X; dims = 1))
        yy += d.weight * sum(abs2, t)
        ysum += d.weight * sum(t)
        mass += d.weight * length(t)
    end
    means, ymean, energy = sums ./ mass, ysum / mass, diag(G)
    mul!(G, means, means', -mass, 1.0)
    c .-= sums .* ymean
    # The square of an input with two levels is a constant. What is left of such a column is rounding.
    for i in findall(diag(G) .<= 1.0e-10 .* energy)
        G[i, :] .= G[:, i] .= c[i] = 0.0
    end
    return _KernelMoments(G, energy, c, max(yy - ysum * ymean, 0.0), sum(d -> length(d.samples), blocks), means, ymean)
end

# Weights of each group are drawn from a normal distribution of one size. Find these sizes and that of the noise by the
# fixed point of MacKay. Return the weights, a root of their covariance, these sizes and the logarithm of the evidence.
function _shrink(M, groups; sizes = nothing, noise = 0.1M.yy / (M.n - 1), steps = 200, tolerance = 0.001)
    M.yy > 0 || return (; w = zero(M.b), root = zero(M.G), sizes = zeros(length(groups)), noise = 0.0, score = Inf)
    n = M.n - 1
    isnothing(sizes) && (sizes = [(t = sum(i -> M.G[i, i], g); t > 0 ? M.yy / (2length(groups) * t) : 0.0) for g in groups])
    score = -Inf
    spread = zeros(length(M.b))
    while true
        foreach((g, s) -> spread[g] .= sqrt(s), groups, sizes)
        # Below this level rounding decides, also in a recording without noise.
        noise = max(noise, (64 + length(spread)) * eps() * dot(M.energy, spread .^ 2), floatmin())
        F = cholesky!(Symmetric(spread .* M.G .* spread' + noise * I))
        w = spread .* (F \ (spread .* M.b))
        explained = dot(w, M.b)
        next = -((n - length(w)) * log(noise) + logdet(F) + (M.yy - explained) / noise) / 2
        root = inv(F.U)
        steps -= 1
        (steps == 0 || abs(next - score) < tolerance) && return (; w, root = sqrt(noise) .* spread .* root, sizes, noise, score = next)
        score = next
        known = [sum(i -> 1 - noise * sum(abs2, view(root, i, i:length(w))), g; init = 0.0) for g in groups]
        sizes = [k > 1.0e-9 ? sum(abs2, view(w, g)) / k : 0.0 for (g, k) in zip(groups, known)]
        rest = M.yy - 2explained + dot(w, M.G, w)
        noise = max(rest, 0.0) / max(n - sum(known), 1.0)
    end
    return
end

# The two numbers of the shape in steps of four over the whole range, and in finer steps around a first guess.
_longest(n) = 2.0 * ceil(log2(2n))
_coarse_shape(score, n) = (steps = _longest(n):-4.0:-2.0; argmax(score, [exp2.((a, b) ./ 2) for a in steps for b in steps]))
function _fine_shape(score, n, start)
    best = round.(2 .* log2.(start))
    tried = Dict{Tuple{Float64, Float64}, Float64}()
    value(x) = get!(() -> score(exp2.(x ./ 2)), tried, x)
    for step in (2.0, 1.0), _ in 1:20
        around = [best .+ step .* s for s in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))]
        next = argmax(value, filter(x -> all(-2 .<= x .<= _longest(n)), around))
        next == best && break
        best = next
    end
    return exp2.(best ./ 2)
end
# The correlation of neighbouring errors, in steps that become finer towards 1 and -1.
_coarse_correlation(score) = tanh(argmax(z -> score(tanh(z)), [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]))
_fine_correlation(score, start) = tanh(argmax(z -> score(tanh(z)), atanh(start) .+ (-0.5:0.25:0.5)))

# Inner products of the kernels that belong to the weights of one degree, over all lags and inputs.
function _kernel_gram(b, m)
    B, q = b.filters, b.counts[m]
    energy = vec(sum(abs2, B; dims = 1))
    late = _tuples(b.inputs * q, m)
    diagonal = [prod(a -> energy[mod1(a, q)], t) for t in late]
    m == 1 && return Matrix(Diagonal(diagonal))
    early, r = _tuples(b.inputs, m), b.early[m]
    G = Matrix(Diagonal([diagonal; repeat(energy[1:r], length(early))]))
    for (i, t) in enumerate(late), (j, s) in enumerate(early)
        fld1.(t, q) == s || continue
        columns = length(late) .+ ((j - 1) * r .+ (1:r))
        G[i, columns] = B[:, 1:r]' * [prod(a -> B[l, mod1(a, q)], t) for l in axes(B, 1)] .* sqrt(_orders(t) / _orders(s))
        G[columns, i] = G[i, columns]
    end
    return G
end

# --- From weights to kernels ---

# The symmetric array with one index for each factor of the products.
function _symmetric(w, tuples, q, m)
    A = zeros(ntuple(_ -> q, m))
    for (x, t) in zip(w, tuples), p in Iterators.product(ntuple(_ -> 1:m, m)...)
        allunique(p) && (A[(t[i] for i in p)...] = x / sqrt(_orders(t)))
    end
    return A
end
# For each degree the array of the products of filtered inputs, and that of the products that are filtered afterwards. The
# latter has the function as its first index.
function _kernel_arrays(b, w)
    groups, _ = _groups(b)
    late = Any[_symmetric(w[groups[max(1, 2m - 2)]], _tuples(b.inputs * b.counts[m], m), b.inputs * b.counts[m], m) for m in eachindex(b.counts)]
    early = Any[zeros(b.early[1], b.inputs)]
    for m in 2:length(b.counts)
        rows = [_symmetric(x, _tuples(b.inputs, m), b.inputs, m) for x in eachrow(reshape(w[groups[2m - 1]], b.early[m], :))]
        push!(early, stack(rows; dims = 1))
    end
    return late, early
end

# Multiply along the last index and drop it.
_contract(A, x) = reshape(reshape(A, :, length(x)) * x, size(A)[1:(end - 1)])
function _contract(A, x, times)
    for _ in 1:times
        A = _contract(A, x)
    end
    return A
end

# The same series, written for deviations from another level of the inputs. `shift` is the new level minus the old one, in
# standardized units. A constant c leaves the filters as c times their sums.
function _shift_level(b, offset, late, early, shift)
    iszero(shift) && return offset, late, early
    sums = vec(sum(b.filters; dims = 1))
    late, early, old = copy.(late), copy.(early), (late, early)
    for m in eachindex(b.counts)
        q, r = b.counts[m], b.early[m]
        constant = vec(sums[1:q] .* shift')
        offset += only(_contract(old[1][m], constant, m)) + dot(sums[1:r], _contract(old[2][m], shift, m))
        for j in 1:(m - 1)
            places = [(i - 1) * b.counts[j] + f for i in 1:b.inputs for f in 1:q]
            late[j][ntuple(_ -> places, j)...] .+= binomial(m, j) .* _contract(old[1][m], constant, m - j)
            early[j][1:r, ntuple(_ -> :, j)...] .+= binomial(m, j) .* _contract(old[2][m], shift, m - j)
        end
    end
    return offset, late, early
end

# Turn every index of `A` from functions into lags.
function _expand(A, B)
    for _ in 1:ndims(A)
        rest = size(A)[2:end]
        A = permutedims(reshape(B * reshape(A, size(A, 1), :), size(B, 1), rest...), (2:ndims(A)..., 1))
    end
    return A
end
function _kernel_values(b, late, early, inputs, rows)
    m = length(inputs)
    q, B = b.counts[m], b.filters[rows, :]
    A = _expand(late[m][ntuple(j -> (inputs[j] - 1) * q .+ (1:q), m)...], B[:, 1:q])
    for (l, x) in enumerate(B[:, 1:b.early[m]] * early[m][:, inputs...])
        A[ntuple(_ -> l, m)...] += x
    end
    return A
end
