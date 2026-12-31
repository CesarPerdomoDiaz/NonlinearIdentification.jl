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

# The functions of the curve at the values `x`, and their slopes. Outside its range a curve goes straight on.
function _step_of(m, x)
    t = (x - m.low) / (m.high - m.low) * (_CURVE_POINTS - 1)
    i = clamp(floor(Int, t) + 1, 1, _CURVE_POINTS - 1)
    return i, t - (i - 1)
end
function _functions_at(m, x)
    values = Matrix{Float64}(undef, length(x), size(_CURVE_FUNCTIONS, 2))
    for (k, z) in enumerate(x)
        i, part = _step_of(m, z)
        @views values[k, :] .= (1 - part) .* _CURVE_FUNCTIONS[i, :] .+ part .* _CURVE_FUNCTIONS[i + 1, :]
    end
    return values
end
function _slope_at(m, x)
    rises = diff(_CURVE_FUNCTIONS * m.curve) .* ((_CURVE_POINTS - 1) / (m.high - m.low))
    return [rises[first(_step_of(m, z))] for z in x]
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
function _memory_columns(m, d, samples)
    v, rows = _input_window(d, samples, m.lags)
    m.before && return _filtered(_functions_at(m, v) * m.curve, rows, m.lags, m.filters)
    Z = _filtered(v, rows, m.lags, m.filters)
    return _slope_at(m, Z * m.memory) .* Z
end
_curve_output(m, d, samples) = m.offset .+ _curve_columns(m, d, samples) * m.curve
_curve_errors(m, blocks) = [d.y[_with_neighbour(d)] .- _curve_output(m, d, _with_neighbour(d)) for d in blocks]

# What the curve gets to see: the input itself, or what the memory makes of it.
function _seen(m, blocks)
    values = map(blocks) do d
        v, rows = _input_window(d, _with_neighbour(d), m.lags)
        extrema(m.before ? v : _filtered(v, rows, m.lags, _kernel_of(m)))
    end
    low, high = minimum(first, values), maximum(last, values)
    return low, high > low ? high : low + 1
end

# Take turns until the errors settle. Return the model, its errors and the sizes that the last two fits found.
function _take_turns(before, filters, lags, start, blocks, correlation)
    p, r = size(_CURVE_FUNCTIONS, 2), size(filters, 2)
    m = _CurveMemory(before, filters, lags, normalize(start), zeros(p), 0.0, 1.0, 0.0)
    white(m) = _root_mean_square([_whitened(e, correlation) for e in _curve_errors(m, blocks)])
    missed, sizes = Inf, zeros(1 + length(_CURVE_GROUPS))
    for _ in 1:60
        low, high = _seen(m, blocks)
        m = _changed(m; low, high)
        M = _moments_of(d -> _curve_columns(m, d, _with_neighbour(d)), p, blocks, correlation)
        curve = _shrink(M, _CURVE_GROUPS)
        m = _changed(m; curve = curve.w, offset = (M.ymean - dot(M.means, curve.w)) / (1 - correlation))
        now = white(m)
        # Where the curve is flat everywhere, nothing can be learned about the memory.
        any(!iszero, m.curve) || return (; m, missed = now, sizes, noise = curve.noise)
        target(d) = d.y[_with_neighbour(d)] .- _curve_output(m, d, _with_neighbour(d)) .+ _memory_columns(m, d, _with_neighbour(d)) * m.memory
        memory = _shrink(_moments_of(d -> _memory_columns(m, d, _with_neighbour(d)), r, blocks, correlation; target), [1:r])
        sizes = [memory.sizes; curve.sizes]
        abs(missed - now) <= 1.0e-5now && return (; m, missed = now, sizes, noise = curve.noise)
        missed = now
        # A step that is right for small changes can be too long.
        step = memory.w .- m.memory
        part = something(findfirst(t -> white(_changed(m; memory = m.memory .+ exp2(1 - t) .* step)) <= now, 1:8), 9)
        m = _changed(m; memory = normalize(m.memory .+ exp2(1 - part) .* step))
    end
    return (; m, missed, sizes, noise = missed^2)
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
function _choose_curve(before, series, lags, blocks)
    starts = _starts(before, series)
    isempty(starts) && throw(EstimationError(:unidentified, "the output does not follow the input in this recording"))
    estimate(start, correlation, data) = _take_turns(before, series.basis.filters, lags, start, data, correlation)
    raw(f) = _curve_errors(f.m, blocks)
    plain = argmin(f -> f.missed, [estimate(start, 0.0, blocks) for start in starts])
    correlation = _similarity(raw(plain))
    correlation > 0.2 || return (; plain..., correlation = 0.0, feedback = false)
    slow = plain
    for _ in 1:2
        slow = estimate(slow.m.memory, correlation, blocks)
        correlation = min(_similarity(raw(slow)), 0.998)
    end
    feedback = _answers(blocks, [_whitened(e, correlation) for e in raw(slow)], lags)
    held_back(f, correlation) = (a, b) -> _curve_errors(estimate(f.m.memory, correlation, a).m, b)
    !feedback && _misses_more(held_back(slow, correlation), held_back(plain, 0.0), blocks) && return (; plain..., correlation = 0.0, feedback)
    return (; slow..., correlation, feedback)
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
_value_at(m, x) = ((i, part) = _step_of(m, x); (1 - part) * m.values[i] + part * m.values[i + 1])
function _fixed_output(m, v, samples, lags)
    window = (first(samples) - last(lags)):(last(samples) - first(lags))
    x, rows = v[window], samples .- (first(window) - 1)
    return m.offset .+ (m.before ? _filtered(_value_at.(Ref(m), x), rows, lags, m.memory) : _value_at.(Ref(m), _filtered(x, rows, lags, m.memory)))
end

# How the memory and the curve are scaled. If the memory adds up to one, the curve is the output that belongs to a constant input. If
# its parts cancel, there is no such output, and their sizes add up to one instead.
function _memory_gain(h)
    steady = abs(sum(h)) > 0.1sum(abs, h)
    weights = steady ? ones(length(h)) : sign.(h)
    return steady, weights, dot(weights, h)
end

# The memory and the curve in this scale, with their likely errors. Both fits are linear for small changes, so the covariance of all
# weights together carries over to every number that is computed from them.
function _curve_and_errors(f, blocks)
    m, r, p = f.m, length(f.m.memory), length(f.m.curve)
    columns(d) = [_memory_columns(m, d, _with_neighbour(d)) _curve_columns(m, d, _with_neighbour(d))]
    M = _moments_of(columns, r + p, blocks, f.correlation)
    root = _shrink(M, [[1:r]; [r .+ g for g in _CURVE_GROUPS]]; f.sizes, f.noise, steps = 1).root
    h = _kernel_of(m)
    steady, weights, gain = _memory_gain(h)
    sums = m.filters' * weights
    dh = m.filters ./ gain .- h * sums' ./ gain^2
    x = range(m.low, m.high; length = _CURVE_POINTS)
    F = _CURVE_FUNCTIONS
    constant = m.before ? collect(x) : x ./ gain
    values = m.offset .+ (m.before ? gain : 1.0) .* (F * m.curve)
    dvalues = m.before ? [(F * m.curve) * sums' gain .* F] : [(_slope_at(m, x) .* constant) * sums' F]
    dvalues = dvalues .- M.means' ./ (1 - f.correlation)
    offset = f.noise / (M.n * (1 - f.correlation)^2)
    spread = sqrt.(vec(sum(abs2, dvalues * root; dims = 2)) .+ offset)
    order = gain < 0 && !m.before ? (_CURVE_POINTS:-1:1) : (1:_CURVE_POINTS)
    likely = norm(dh * root[1:r, :]) / norm(h ./ gain)
    return (; kernel = h ./ gain, likely, steady, input = constant[order], output = values[order], error = spread[order])
end
