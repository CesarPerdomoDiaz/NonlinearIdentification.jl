# The numbers behind a block model: one curve without memory and one linear memory, in either order. The curve is a straight line
# plus two families of functions, the main directions of a smooth and of a rough random curve (a cubic smoothing spline and a
# random walk). A saturation that sets in gently needs the first, a hard stop or a dead zone the second, and the fit finds from the
# data how much of each. The memory is a sum of the smooth functions of smooth_kernels.jl. If one of the two is known, the other
# follows from a linear fit, so they take turns.

const _CURVE_POINTS = 101
function _curve_functions(smooth, rough)
    x = range(0, 1; length = _CURVE_POINTS)
    lines = qr([ones(_CURVE_POINTS) x]).Q[:, 1:2]
    bends = I - lines * lines'
    function main(covariance, count)
        F = eigen(Symmetric(bends * [covariance(min(s, t), max(s, t)) for s in x, t in x] * bends), (_CURVE_POINTS - count + 1):_CURVE_POINTS)
        f = F.vectors .* sqrt.(max.(F.values, 0.0))'
        return f[:, end:-1:1] ./ sqrt(sum(abs2, f) / _CURVE_POINTS)
    end
    return [(x .- 0.5) main((near, far) -> near^2 * (3far - near) / 6, smooth) main((near, far) -> near, rough)]
end
# One row for each of the equal steps from the lowest to the highest value that the curve has seen.
const _CURVE_FUNCTIONS = _curve_functions(10, 30)
const _CURVE_GROUPS = [1:1, 2:11, 12:41]

# For standardized signals. `before` says that the curve comes first. The memory is `filters * memory`, one number for each lag.
struct _CurveMemory
    before::Bool
    filters::Matrix{Float64}
    lags::UnitRange{Int}
    memory::Vector{Float64}
    curve::Vector{Float64}
    low::Float64
    high::Float64
    offset::Float64
end
_changed(m; memory = m.memory, curve = m.curve, low = m.low, high = m.high, offset = m.offset) =
    _CurveMemory(m.before, m.filters, m.lags, memory, curve, low, high, offset)
_kernel_of(m) = m.filters * m.memory

# Between which two of the equal steps from `low` to `high` does `x` lie, and how far along? Outside its range a curve goes straight on.
function _place(low, high, x)
    t = (x - low) / (high - low) * (_CURVE_POINTS - 1)
    i = clamp(floor(Int, t) + 1, 1, _CURVE_POINTS - 1)
    return i, t - (i - 1)
end
_between(values, low, high, x) = ((i, part) = _place(low, high, x); (1 - part) * values[i] + part * values[i + 1])

# The functions of the curve at the values `x`, and the slope of the curve there.
function _functions_at(m, x)
    values = Matrix{Float64}(undef, length(x), size(_CURVE_FUNCTIONS, 2))
    for (k, z) in enumerate(x)
        i, part = _place(m.low, m.high, z)
        @views values[k, :] .= (1 - part) .* _CURVE_FUNCTIONS[i, :] .+ part .* _CURVE_FUNCTIONS[i + 1, :]
    end
    return values
end
function _slope_at(m, x)
    rises = diff(_CURVE_FUNCTIONS * m.curve) .* ((_CURVE_POINTS - 1) / (m.high - m.low))
    return [rises[first(_place(m.low, m.high, z))] for z in x]
end

# The part of the input that these samples read, and where they lie in it.
function _input_window(d, samples, lags)
    window = (first(samples) - last(lags)):(last(samples) - first(lags))
    return d.v[1, window], samples .- (first(window) - 1)
end
# The output is linear in the weights of the curve, with these regressors.
function _curve_columns(m, d, samples)
    v, rows = _input_window(d, samples, m.lags)
    m.before || return _functions_at(m, _filtered(v, rows, m.lags, _kernel_of(m)))
    return _filter_all(_functions_at(m, v), rows, m.lags, _kernel_of(m))
end
# The same memory for every column.
function _filter_all(X, rows, lags, h)
    out = zeros(length(rows), size(X, 2))
    for (l, x) in zip(lags, h)
        axpy!(x, view(X, rows .- l, :), out)
    end
    return out
end
# For small changes it is linear in the weights of the memory too, with these.
function _memory_columns(m, d, samples; filters = m.filters)
    v, rows = _input_window(d, samples, m.lags)
    m.before && return _filtered(_functions_at(m, v) * m.curve, rows, m.lags, filters)
    return _slope_at(m, _filtered(v, rows, m.lags, _kernel_of(m))) .* _filtered(v, rows, m.lags, filters)
end
_curve_output(m, d, samples) = m.offset .+ _curve_columns(m, d, samples) * m.curve
_curve_errors(m, blocks) = [d.y[_with_neighbour(d)] .- _curve_output(m, d, _with_neighbour(d)) for d in blocks]

# What the curve gets to see: the input itself, or what the memory makes of it.
_seen(m, d) = ((v, rows) = _input_window(d, _with_neighbour(d), m.lags); m.before ? v : _filtered(v, rows, m.lags, _kernel_of(m)))
function _with_range(m, blocks)
    ranges = [extrema(_seen(m, d)) for d in blocks]
    low, high = minimum(first, ranges), maximum(last, ranges)
    return _changed(m; low, high = high > low ? high : low + 1)
end

# The best curve for this memory, and the best memory for this curve, as long as the change is small.
function _fit_curve(m, blocks, correlation)
    m = _with_range(m, blocks)
    M = _moments_of(d -> _curve_columns(m, d, _with_neighbour(d)), size(_CURVE_FUNCTIONS, 2), blocks, correlation)
    found = _shrink(M, _CURVE_GROUPS)
    return _changed(m; curve = found.w, offset = (M.ymean - dot(M.means, found.w)) / (1 - correlation)), found
end
function _fit_memory(m, blocks, correlation; filters = m.filters, tolerance = 0.001)
    columns(d) = _memory_columns(m, d, _with_neighbour(d); filters)
    target(d) = d.y[_with_neighbour(d)] .- _curve_output(m, d, _with_neighbour(d)) .+ _memory_columns(m, d, _with_neighbour(d)) * m.memory
    r = size(filters, 2)
    return _shrink(_moments_of(columns, r, blocks, correlation; target), [1:r]; tolerance)
end
# How fast and how smoothly does the memory die out? The series that comes first cannot follow every curve and may be wrong about
# it. With the curve at hand look again.
function _better_filters(f, method, shape, blocks)
    n = length(f.m.lags)
    filters(shape) = _kernel_basis(n, 1, _given(method, shape)..., [method.functions[1]]).filters
    score(shape) = _fit_memory(f.m, _some_blocks(blocks), f.correlation; filters = filters(shape), tolerance = 0.05).score
    best = filters(_fine_shape(score, n, shape))
    return best, _fit_memory(f.m, blocks, f.correlation; filters = best).w
end

# Take turns until the errors settle.
function _take_turns(before, filters, lags, start, blocks, correlation)
    m = _CurveMemory(before, filters, lags, normalize(start), zeros(size(_CURVE_FUNCTIONS, 2)), 0.0, 1.0, 0.0)
    white(m) = _root_mean_square([_whitened(e, correlation) for e in _curve_errors(m, blocks)])
    missed = Inf
    for turn in 1:_TURNS
        m, curve = _fit_curve(m, blocks, correlation)
        now, flat = white(m), all(iszero, m.curve)
        # Where the curve is flat everywhere, nothing can be learned about the memory.
        memory = flat ? (; w = m.memory, sizes = [0.0]) : _fit_memory(m, blocks, correlation)
        settled = flat || abs(missed - now) <= 1.0e-5now
        (settled || turn == _TURNS) && return (; m, sizes = [memory.sizes; curve.sizes], curve.noise, correlation, settled)
        missed = now
        # A step that is right for small changes can be too long.
        step = memory.w .- m.memory
        part = something(findfirst(t -> white(_changed(m; memory = m.memory .+ exp2(1 - t) .* step)) <= now, 1:8), 9)
        m = _changed(m; memory = normalize(m.memory .+ exp2(1 - part) .* step))
    end
    return
end
const _TURNS = 100

# Both fits are linear for small changes. Taken together they give the likelihood of the model, the covariance of all weights, and
# how many of them the data have settled.
function _joint_fit(f, blocks)
    m, r = f.m, length(f.m.memory)
    p = r + length(m.curve)
    columns(d) = [_memory_columns(m, d, _with_neighbour(d)) _curve_columns(m, d, _with_neighbour(d))]
    target(d) = d.y[_with_neighbour(d)] .- _curve_output(m, d, _with_neighbour(d)) .+ columns(d) * [m.memory; m.curve]
    M = _moments_of(columns, p, blocks, f.correlation; target)
    groups = [[1:r]; [r .+ g for g in _CURVE_GROUPS]]
    found = _shrink(M, groups; f.sizes, f.noise, steps = 1)
    left(g, size) = size > 0 ? sum(abs2, view(found.root, g, :)) / size : float(length(g))
    return (; found.score, found.root, M.means, M.n, settled_weights = p - sum(left.(groups, f.sizes)))
end

# A Volterra series knows where to begin: with its kernel 1, or for a symmetric curve, which has none, with the main part of kernel 2.
function _starts(before, series)
    late, early = _kernel_arrays(series.basis, series.found.w)
    r = size(series.basis.filters, 2)
    second = if before
        early[2][:, 1, 1]
    else
        F = eigen(Symmetric(late[2]))
        i = argmax(abs.(F.values))
        F.values[i] .* F.vectors[:, i]
    end
    return filter(x -> any(!iszero, x), [vec(late[1]), [second; zeros(r - length(second))]])
end

# As in `_choose_fit`: neighbouring errors are alike because the noise changes slowly, because a controller answers the output, or
# because the model misses something.
function _choose_curve(before, method, series, lags, blocks)
    starts = _starts(before, series)
    isempty(starts) && throw(EstimationError(:unidentified, "the output does not follow the input in this recording"))
    # One start may be nothing but noise, which a short recording fits well. The likelihood counts the weights that this takes.
    first_try = argmax(f -> _joint_fit(f, blocks).score, [_take_turns(before, series.basis.filters, lags, start, blocks, 0.0) for start in starts])
    any(!iszero, first_try.m.curve) || return first_try, false
    correlation = _similarity(_curve_errors(first_try.m, blocks))
    correlation > 0.2 && (first_try = _take_turns(before, series.basis.filters, lags, first_try.m.memory, blocks, min(correlation, 0.998)))
    filters, start = _better_filters(first_try, method, (series.decay, series.smoothness), blocks)
    estimate(start, correlation, data) = _take_turns(before, filters, lags, start, data, correlation)
    plain = estimate(start, 0.0, blocks)
    correlation = _similarity(_curve_errors(plain.m, blocks))
    correlation > 0.2 || return plain, false
    slow = plain
    for _ in 1:2
        slow = estimate(slow.m.memory, min(correlation, 0.998), blocks)
        correlation = _similarity(_curve_errors(slow.m, blocks))
    end
    held_back(f) = (a, b) -> _curve_errors(estimate(f.m.memory, f.correlation, a).m, b)
    white = [_whitened(e, correlation) for e in _curve_errors(slow.m, blocks)]
    keep_plain, feedback = _plain_is_better(white, held_back(slow), held_back(plain), blocks, lags)
    return keep_plain ? plain : slow, feedback
end

# What a prediction needs, as plain numbers: the memory for each lag, and the values of the curve at equal steps from `low` to
# `high`. A file can hold them, whereas the functions of the curve may come with another sign on another computer.
struct _FixedCurve
    before::Bool
    memory::Vector{Float64}
    values::Vector{Float64}
    low::Float64
    high::Float64
    offset::Float64
end
_fixed(m) = _FixedCurve(m.before, _kernel_of(m), _CURVE_FUNCTIONS * m.curve, m.low, m.high, m.offset)
function _fixed_output(m, v, samples, lags)
    window = (first(samples) - last(lags)):(last(samples) - first(lags))
    x, rows = v[window], samples .- (first(window) - 1)
    bent(z) = _between.(Ref(m.values), m.low, m.high, z)
    return m.offset .+ (m.before ? _filtered(bent(x), rows, lags, m.memory) : bent(_filtered(x, rows, lags, m.memory)))
end

# The memory and the curve share one size, and a sign, that only their product shows. If the memory adds up to one, the curve is the
# output that belongs to a constant input. If its sum cannot be told from zero, no such output is known. Then the sizes of its
# numbers add up to one, and the largest of them is positive. Return the factor, and what it changes by for each number.
function _memory_gain(h, spread_of_sum)
    # A memory that dies out by assumption never cancels completely, so a few percent of its size mean nothing either.
    steady = abs(sum(h)) > max(3spread_of_sum, 0.04sum(abs, h))
    steady && return true, ones(length(h)), sum(h)
    weights = sign(h[argmax(abs.(h))]) .* sign.(h)
    return false, weights, dot(weights, h)
end

# The memory and the curve in this scale, with their likely errors. The covariance of all weights together carries over to every
# number that is computed from them.
function _curve_and_errors(f, joint)
    m, r = f.m, length(f.m.memory)
    h, root = _kernel_of(m), joint.root
    steady, weights, gain = _memory_gain(h, norm(root[1:r, :]' * vec(sum(m.filters; dims = 1))))
    sums = m.filters' * weights
    dh = (m.filters .- h * sums' ./ gain) ./ gain
    x = range(m.low, m.high; length = _CURVE_POINTS)
    F, shape = _CURVE_FUNCTIONS, _CURVE_FUNCTIONS * m.curve
    # With the curve in front the gain stretches the curve, and behind the memory it stretches what the curve sees.
    input = m.before ? collect(x) : x ./ gain
    output = m.offset .+ (m.before ? gain : 1.0) .* shape
    changes = m.before ? [shape * sums' gain .* F] : [(_slope_at(m, x) .* input) * sums' F]
    changes = (changes .- joint.means' ./ (1 - f.correlation)) * root
    error = sqrt.(vec(sum(abs2, changes; dims = 2)) .+ f.noise / (joint.n * (1 - f.correlation)^2))
    order = gain < 0 && !m.before ? (_CURVE_POINTS:-1:1) : (1:_CURVE_POINTS)
    return (; kernel = h ./ gain, likely = norm(dh * root[1:r, :]) / norm(h ./ gain), steady, input = input[order], output = output[order], error = error[order])
end

# Is there a wide stretch that the curve hardly saw, with many samples on both sides? A tenth of the samples at each end do not count,
# since single values lie far apart there. While a slow memory moves from one level to the next, a few samples lie in between.
function _has_gap(m, blocks)
    x = sort!(reduce(vcat, [_seen(m, d) for d in blocks]))
    at(share) = x[clamp(ceil(Int, share * length(x)), 1, length(x))]
    few = max(1, fld(length(x), 50))
    return any(i -> x[i + few] - x[i] > 0.15 * (at(0.98) - at(0.02)), ceil(Int, 0.1length(x)):(floor(Int, 0.9length(x)) - few))
end
# How many samples lie where the curve is steep, compared with its steepest parts? The others say little about the memory.
function _samples_on_slopes(m, blocks)
    slopes = sort!(reduce(vcat, [abs.(_slope_at(m, _seen(m, d))) for d in blocks]))
    steepest = slopes[ceil(Int, 0.995length(slopes))]
    return count(>(0.1steepest), slopes)
end
