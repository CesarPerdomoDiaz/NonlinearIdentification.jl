# Numeric summaries use Float64 irrespective of the coefficient type. The linear
# quantile convention is the same as the usual type-7 empirical quantile.
function _empirical_quantile(sorted, q)
    i = 1 + (length(sorted) - 1) * q
    j = floor(Int, i)
    j == length(sorted) && return sorted[end]
    a, b = sorted[j], sorted[j + 1]
    # In this range the difference is exact. Round the interpolation
    # only once, including at a midpoint between adjacent subnormals.
    max(abs(a), abs(b)) <= floatmin(Float64) && return fma(i - j, b - a, a)
    return signbit(a) == signbit(b) ? a + (i - j) * (b - a) : (j + 1 - i) * a + (i - j) * b
end

# Preserve a positive error even below the least representable scale.
# Zero is an actionable boundary, for example at max_loss=0.
_positive_loss(value, positive) = iszero(value) && positive ? nextfloat(0.0) : value

# TwoSum with the larger term first. Keep both halves of each pair
# until the reduction so small differences survive cancellation.
@inline function _score_add(a, b)
    hi, lo = abs(a) >= abs(b) ? (a, b) : (b, a)
    s = hi + lo
    return s, lo - (s - hi)
end

function _score_mean(pairs)
    n = length(pairs)
    s = e = lost = 0.0
    for (x, y) in pairs
        a, b = Float64(x), Float64(y)
        if a != x || b != y
            return _exact_score_mean(pairs)
        end
        for z in (a, -b)
            s, r = _score_add(s, z)
            e, u = _score_add(e, r)
            lost += abs(u)
        end
    end
    v, r = _score_add(s, e)
    # Retry only on overflow or material loss in the correction itself.
    (!isfinite(v) || lost > eps(v)) && return _exact_score_mean(pairs)
    q = v / n
    return q + (fma(-q, Float64(n), v) + r) / n
end

# The usual BigFloat-to-rational and rational-to-Float64 conversions
# can both consult the caller's current BigFloat precision.
function _exact_score(x)
    if x isa BigFloat && !iszero(x)
        m, e, d = Base.decompose(x)
        return (m << max(0, e)) // (BigInt(d) << max(0, -e))
    end
    return Rational{BigInt}(x isa Union{Integer, Rational, AbstractFloat} ? x : Float64(x))
end

@noinline function _exact_score_mean(pairs)
    q = sum(_exact_score(x) - _exact_score(y) for (x, y) in pairs) / length(pairs)
    return _inference_round(numerator(q), denominator(q), 0; required = false)
end

function _score_window(p::Prediction, d::Experiment, start::Integer, stop::Integer = length(d))
    size(p.values) == size(d.y) || throw(DimensionMismatch("prediction and observation axes differ"))
    isnothing(p.record_id) || p.record_id == d.id ||
        throw(ArgumentError("record ID differs between prediction and observation"))
    p.ynames == d.ynames && p.yunits == d.yunits ||
        throw(ArgumentError("output names or units differ"))
    # A simulated grid is idealized from the origin. Allow the same timestamp
    # uncertainty as the recorded grid, but never move a score by half a sample.
    for k in eachindex(d.timestamps)
        t = d.timestamps[k]
        _grid_aligned(t, p.timestamps[k], d.Ts, d.atol) ||
            throw(ArgumentError("timestamp mismatch at sample $k"))
    end
    p.initialization < start <= stop <= length(d) ||
        throw(ArgumentError("scoring must begin after initialization and end within the record"))
    rows = start:stop
    k = findfirst(i -> !p.valid[i] || !all(isfinite, @view(p.values[:, i])), rows)
    valid_count = isnothing(k) ? length(rows) : k - 1
    if !isnothing(p.first_invalid)
        valid_count = min(valid_count, max(0, p.first_invalid - start))
    end
    return rows, valid_count
end

"""
    metrics(prediction, record; start=prediction.initialization+1, stop=length(record))

The errors of a prediction, one row for each output, over the samples `start` to `stop`. The fields `rmse`, `mae`, `bias`, `p95`, `fit`, `n` and `nfinite` are

- `rmse`: the typical size of the error (root mean square), in the unit of the output. `mae`: the mean size.
- `bias`: the mean of prediction minus measurement. `p95`: 95 % of the errors are smaller than this.
- `fit`: 100 for a perfect prediction, 0 for one that is as good as the mean of the measurement, negative for a worse one.
- `n`: the number of samples. `nfinite`: how many of them had a prediction. If one failed, `rmse`, `mae` and `p95` are infinite.
"""
function metrics(
        p::Prediction, d::Experiment; start::Integer = p.initialization + 1,
        stop::Integer = length(d)
    )
    rows, nfinite = _score_window(p, d, start, stop)
    n = length(rows)
    return Table(
        :metrics, map(axes(d.y, 1)) do j
            y = Float64.(@view d.y[j, rows])
            e = Float64.(@view p.values[j, rows]) .- y
            if nfinite != n || !all(isfinite, e)
                return (; rmse = Inf, mae = Inf, bias = NaN, p95 = Inf, fit = missing, n, nfinite)
            end
            # Form a ratio of RMS quantities. Unscaled vector norms can overflow
            # even when every error and the true RMSE fit into Float64.
            epeak = maximum(abs, e)
            relative = _unitpeak(e)
            erms = sqrt(sum(abs2, relative) / n)
            rmse = _positive_loss(epeak * erms, epeak > 0)
            mae = _positive_loss(epeak * (sum(abs, relative) / n), epeak > 0)
            bias = _score_mean(zip(view(p.values, j, rows), y))
            # Remove a common offset on the private copy before peak scaling.
            # Scaling the carrier first can erase a representable spread. The
            # midrange keeps the shift finite even for opposite-sign extremes.
            lo, hi = extrema(y)
            y .-= _midrange(lo, hi)
            scaled = _unitpeak(y)
            level = sum(scaled) / n
            quality = if lo == hi
                missing
            else
                ypeak = maximum(abs, y)
                yrms = sqrt(sum(x -> abs2(x - level), scaled) / n)
                denom = ypeak * yrms
                # A ratio of subnormal norms can still have full precision.
                ratio = min(rmse, denom) < floatmin(Float64) ?
                    (epeak / ypeak) * (erms / yrms) : rmse / denom
                100 * (1 - ratio)
            end
            return (;
                rmse, mae, bias, p95 = _empirical_quantile(sort!(abs.(e)), 0.95),
                fit = quality, n, nfinite,
            )
        end
    )
end

# Rescaling the operands *before* squaring preserves Pearson correlations
# and avoids overflow in the nonlinear diagnostics.
function _unitpeak(x)
    a = maximum(abs, x)
    return iszero(a) ? zeros(length(x)) : Float64.(x) ./ a
end

_midrange(lo, hi) = signbit(lo) == signbit(hi) ? lo + (hi - lo) / 2 : (lo + hi) / 2

# Scaled deviations of x from a reference inside its own range. The difference
# of nearby floating-point numbers is exact, so small variation around a large
# offset survives. Correlation does not depend on the reference or the scale.
function _deviations(x)
    lo, hi = extrema(x)
    return _unitpeak(x .- _midrange(lo, hi))
end

# The same for x.^2, using |x|^2 - c^2 = (|x| - c) * (|x| + c). Squaring first
# would round away the variation, or overflow.
function _square_deviations(x)
    a = abs.(x)
    lo, hi = extrema(a)
    lo == hi && return zeros(length(a))
    c = _midrange(lo, hi)
    return _unitpeak(_unitpeak(a .- c) .* (a ./ hi .+ c / hi))
end

# The same for x.*z. With x = c + dx and z = h + dz the constant c*h does not
# affect a correlation, and forming it would round away the variation.
function _product_deviations(x, z)
    px, pz = maximum(abs, x), maximum(abs, z)
    (iszero(px) || iszero(pz)) && return zeros(length(x))
    c, h = _midrange(extrema(x)...), _midrange(extrema(z)...)
    dx, dz = (x .- c) ./ px, (z .- h) ./ pz
    return _unitpeak((c / px) .* dz .+ (h / pz) .* dx .+ dx .* dz)
end

function _lagcorr(x, z, lag; squarex = false, squarez = false, factor = nothing)
    n = length(x) - lag
    n >= 2 || return missing
    # Use the overlap alone. Values outside it must not affect the reference.
    a = (squarex ? _square_deviations : _deviations)(@view(x[(lag + 1):end]))
    b = isnothing(factor) ? (squarez ? _square_deviations : _deviations)(@view(z[1:n])) :
        _product_deviations(@view(z[1:n]), @view(factor[1:n]))
    (allequal(a) || allequal(b)) && return missing
    a .-= sum(a) / n
    b .-= sum(b) / n
    den = norm(a) * norm(b)
    return iszero(den) ? missing : clamp(dot(a, b) / den, -1.0, 1.0)
end

"""
    diagnostics(prediction, record; maxlag=10, start=prediction.initialization+1)

Correlations of what a model has left over, one row for each output. If a model is complete, its one-step errors are independent of the past and of the inputs, and nearly all correlations stay inside `band`.

Returns the fields `acf`, `squared_acf`, `input`, `squared_input`, `squared_residual`, `squared_pair`, `input_residual` and `band`. Entry `l + 1` belongs to lag `l`. The fields with an input are
matrices with one row for each input.

- `acf`: errors with earlier errors. `input`: errors with earlier inputs.
- `squared_acf`, `squared_input`, `squared_residual`, `squared_pair`: the same with squares of both, of the input, of the error and of both, which find missing nonlinear terms.
- `input_residual`: errors with the product of earlier errors and inputs.
- `band`: 95 % of the correlations of a complete model stay below this. It is `missing` for forecasts over several steps.

One value slightly outside means little. On a new recording it happens more often, because the coefficients are estimated. With noise terms give a later `start`, since their errors begin at zero. If a controller
uses the present output, ignore lag zero of the fields with an input. After Billings and Chen, [1989](https://doi.org/10.1080/00207178908953473).
"""
function diagnostics(
        p::Prediction, d::Experiment;
        maxlag::Integer = 10, start::Integer = p.initialization + 1
    )
    maxlag >= 0 || throw(ArgumentError("maxlag must be nonnegative"))
    rows, nfinite = _score_window(p, d, start)
    inputs = [Float64.(@view d.u[i, rows]) for i in axes(d.u, 1)]
    # Only one-step errors of a correct model are independent of the past.
    band = Union{Missing, Float64}[
        p.horizon == 1 && length(rows) - lag >= 2 ?
            1.959963984540054 / sqrt(length(rows) - lag) : missing for lag in 0:maxlag
    ]
    return Table(
        :diagnostics, map(axes(d.y, 1)) do j
            acf = Vector{Union{Missing, Float64}}(missing, maxlag + 1)
            squared_acf = copy(acf)
            input = Matrix{Union{Missing, Float64}}(missing, length(inputs), maxlag + 1)
            squared_input, squared_residual = copy(input), copy(input)
            squared_pair, input_residual = copy(input), copy(input)
            e = Float64.(@view d.y[j, rows]) .- Float64.(@view p.values[j, rows])
            if nfinite == length(rows) && all(isfinite, e)
                for lag in 0:maxlag
                    acf[lag + 1] = _lagcorr(e, e, lag)
                    squared_acf[lag + 1] = _lagcorr(e, e, lag; squarex = true, squarez = true)
                    for (i, u) in enumerate(inputs)
                        input[i, lag + 1] = _lagcorr(e, u, lag)
                        squared_input[i, lag + 1] = _lagcorr(e, u, lag; squarez = true)
                        squared_residual[i, lag + 1] = _lagcorr(e, u, lag; squarex = true)
                        squared_pair[i, lag + 1] = _lagcorr(e, u, lag; squarex = true, squarez = true)
                        iszero(lag) || (input_residual[i, lag + 1] = _lagcorr(e, e, lag; factor = u))
                    end
                end
            end
            (; acf, squared_acf, input, squared_input, squared_residual, squared_pair, input_residual, band)
        end
    )
end

function _check_draws(draws, seed, minimum)
    !(draws isa Bool) && minimum <= draws <= typemax(Int) ÷ sizeof(Int) ||
        throw(ArgumentError("need at least $minimum draws and a representable result length"))
    return !(seed isa Bool) && seed >= 0 || throw(ArgumentError("seed must be a nonnegative integer"))
end

function _bootstrap_tail(level)
    0 < Float64(level) < 1 ||
        throw(ArgumentError("level must lie strictly between zero and one in Float64"))
    return (1 - Float64(level)) / 2
end

# Half-width multiplier of a central Student-t interval with integer degrees
# of freedom, from the finite trigonometric form of its distribution
# (Abramowitz and Stegun, 26.7.3 and 26.7.4). The bisection variable is the
# angle atan(t/sqrt(dof)). Returning its upper end rounds outward.
function _student_quantile(tail, dof)
    function central(angle)
        s, c = sincos(angle)
        dof == 1 && return 2angle / pi
        term = total = isodd(dof) ? c : 1.0
        for k in (isodd(dof) ? 3 : 2):2:(dof - 2)
            term *= (k - 1) / k * c^2
            total += term
            term <= eps(total) && break
        end
        return isodd(dof) ? 2 / pi * (angle + s * total) : s * total
    end
    lo, hi = 0.0, pi / 2
    while true
        mid = (lo + hi) / 2
        lo < mid < hi || break
        central(mid) < 1 - 2tail ? (lo = mid) : (hi = mid)
    end
    return sqrt(Float64(dof)) * tan(hi)
end

# For independent differences of equal variance the squared spread of the
# moving-block sums is a quadratic form. Its mean and variance follow from the
# overlap counts G[i,j] = max(0,block-|i-j|) of those sums. Return its mean and
# the degrees of freedom of the chi-square variable with the same first two
# moments. Block one gives n-1 for both. Rounding down only widens the interval.
function _block_calibration(n, block)
    # Two complete blocks guarantee m > b, so every lag below b occurs.
    b, m = Float64(block), Float64(n - block + 1)
    reach(k) = k * b - k * (k + 1) / 2
    overlap = [b + reach(min(b, i) - 1) + reach(min(b - 1, m - i)) for i in 1:m]
    shared = sum(overlap) / m
    mass = m * b - shared
    square = m * b^2 + 2sum(j -> (m - j) * (b - j)^2, 1:(block - 1); init = 0.0) - 2sum(abs2, overlap) / m + shared^2
    return (; mass, dof = max(1, floor(Int, mass * (mass / square) * (1 + 8eps()))))
end

# Standard error of the mean from the spread of all complete moving blocks,
# unbiased in its square for independent differences. Block one is s/sqrt(n).
function _block_stderr(d, block, mass)
    lo, hi = extrema(d)
    lo == hi && return 0.0
    z = d .- _midrange(lo, hi)
    peak = maximum(abs, z)
    z ./= peak
    n = length(z)
    sums = similar(z, n - block + 1)
    sums[1] = sum(view(z, 1:block))
    for i in 2:length(sums)
        sums[i] = sums[i - 1] + (z[i + block - 1] - z[i - 1])
    end
    sums .-= sum(sums) / length(sums)
    relative = norm(sums) / sqrt(n * mass)
    # Periodic differences can cancel within every block. Equal block sums
    # say nothing about the uncertainty of the mean.
    relative > n * eps() || throw(ArgumentError("block sums do not vary, choose another block length"))
    return _positive_loss(relative * peak, true)
end

"""
    paired_interval(a, b; block=1, level=0.95)

Interval for the mean difference `a - b` of two lists of scores, one pair for each record. Use it to ask whether one model is better than another on such records.

With `block=1` the pairs are independent, and this is the paired interval of Student's t. If neighbouring records influence each other, take a `block` longer than that influence. At least two complete blocks are
needed.

Returns the fields `estimate`, `lower`, `upper`, `stderr`, `dof`, `block` and `level`.

- The level holds for **one** comparison that you planned beforehand. For `m` comparisons use `level=1-0.05/m`.
- With few pairs and squared errors, which are often skewed, the interval covers the truth less often than it says: 82 % instead of 95 % for 5 pairs from a lognormal distribution, 86.5 % for 20. Show every difference too.
- Report failed records separately. Their scores are infinite.

(Synthetic evidence, from [`benchmarks/paired_interval.jl`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/benchmarks/paired_interval.jl).)
"""
function paired_interval(a::AbstractVector, b::AbstractVector; block::Integer = 1, level::Real = 0.95)
    n = length(a)
    n == length(b) || throw(DimensionMismatch("paired vectors must have equal length"))
    !(block isa Bool) && 1 <= block < n || throw(ArgumentError("require 1 ≤ block < number of pairs"))
    # A single complete block shows no variation between blocks.
    block <= n ÷ 2 || throw(
        ArgumentError(
            "$n pairs hold fewer than two complete blocks of $block, collect more pairs or justify a shorter block"
        )
    )
    tail = _bootstrap_tail(level)
    all(x -> x isa Real && isfinite(x), a) && all(x -> x isa Real && isfinite(x), b) ||
        throw(ArgumentError("paired scores must all be finite"))
    pairs = collect(zip(a, b))
    for (x, y) in pairs
        u, v = Float64(x), Float64(y)
        isfinite(u) && isfinite(v) || throw(ArgumentError("paired score exceeds Float64 range"))
        (iszero(u) && !iszero(x) || iszero(v) && !iszero(y)) &&
            throw(ArgumentError("paired score below Float64 range"))
        if u != x || v != y
            delta = abs(_exact_score(x) - _exact_score(y))
            iszero(delta) || (2delta > nextfloat(0.0) && delta <= floatmax()) ||
                throw(ArgumentError("paired difference outside Float64 range"))
        else
            isfinite(u - v) || throw(ArgumentError("paired differences exceed Float64 range"))
        end
    end
    width = Int(block)
    estimate = _score_mean(pairs)
    mass, dof = _block_calibration(n, width)
    stderr = _block_stderr([_score_mean((pair,)) for pair in pairs], width, mass)
    half = _positive_loss(_student_quantile(tail, dof) * stderr, stderr > 0)
    lower, upper = estimate - half, estimate + half
    isfinite(lower) && isfinite(upper) ||
        throw(ArgumentError("interval exceeds Float64 range, rescale the scores"))
    return Report(:paired_interval, (; estimate, lower, upper, stderr, dof, block, level))
end

function _validation_segment(d, rows)
    # Validation folds are internal, with fresh histories. Keep the parent
    # grid, since re-anchoring to one noisy timestamp can double the jitter.
    grid = _grid_times(d, rows)
    return _experiment(
        d.y[:, rows], d.u[:, rows], d.Ts;
        id = string(d.id, "[", first(rows), "-", last(rows), "]"),
        ynames = d.ynames, unames = d.unames, yunits = d.yunits, uunits = d.uunits,
        availability = d.availability, timestamps = grid, atol = d.atol, origin = _starting(d.origin, d.origin.start + first(rows) - 1)
    )
end

function _fold_sequence(values, name, expected_names = nothing)
    # A named tuple is iterable in field order. Never silently assign the
    # scale or group of one channel or record to another by position.
    if values isa NamedTuple
        !isnothing(expected_names) && String.(collect(keys(values))) == collect(expected_names) ||
            throw(ArgumentError("names and order must match the records or channels for $name"))
        return Base.values(values)
    end
    shape = Base.IteratorSize(values)
    applicable(iterate, values) && !(values isa Union{AbstractString, AbstractSet, AbstractDict}) &&
        !(shape isa Base.IsInfinite) && (!(shape isa Base.HasShape) || shape isa Base.HasShape{1}) ||
        throw(ArgumentError("provide a finite ordered one-dimensional sequence of $name"))
    return values
end

# Validate each entry before conversion. Float64.(collect("10")) would
# silently change the loss to one using divisors 49 and 48.
function _validation_scales(d, scales)
    units = d.yunits
    if isnothing(scales)
        allequal(units) || throw(ArgumentError("provide a scale for each output when their units differ"))
        return ones(length(units))
    end
    items = scales isa Real ? (scales,) : _fold_sequence(scales, "output scales", d.ynames)
    values = Float64[]
    for s in items
        s isa Real && !(s isa Bool) && length(values) < length(units) ||
            throw(ArgumentError("give one positive finite numeric scale per output in channel order"))
        push!(values, Float64(s))
    end
    length(values) == length(units) && all(s -> 0 < s < Inf, values) ||
        throw(ArgumentError("give one positive finite scale per output"))
    return values
end

# Low-level folds use literal identities. Reject ambiguous mappings instead
# of silently splitting one acquisition across folds (e.g. :A and " A "),
# or pooling two split_gaps identifiers (true and 1 compare equal).
function _check_fold_labels(labels)
    numeric = any(g -> g isa AbstractFloat, labels)
    if numeric
        # A spreadsheet may represent one unit as 5.0, "5" or "5.0".
        all(g -> g isa Real && !(g isa Bool), labels) ||
            throw(ArgumentError("use numeric group labels consistently or normalize all identifiers to text before grouping"))
    end
    by_name = Dict{String, Any}()
    by_label = Dict{Any, String}()
    firstzero = nothing
    for g in labels
        g isa Pair && throw(ArgumentError("extract group labels from ID-to-group pairs in record order"))
        if ismissing(g) || isnothing(g) || (g isa Real && !isfinite(g))
            throw(ArgumentError("provide a group identifier for every record"))
        end
        # isequal splits signed zeros, but merges true with 1.0.
        # Neither ambiguity is safe for leave-group-out validation.
        if g isa Real && iszero(g)
            isnothing(firstzero) || isequal(firstzero, g) ||
                throw(ArgumentError("mixed signed zeros in group identifiers"))
            firstzero = g
        end
        # Numeric labels already share the equivalence relation used by
        # unique and findall. In particular 5 and 5.0 name the same rig.
        numeric && continue
        g isa Union{AbstractString, Symbol, Real} || continue
        name = String(strip(string(g)))
        !isempty(name) && isequal(get!(by_name, name, g), g) && get!(by_label, g, name) == name ||
            throw(ArgumentError("use distinct nonempty group identifiers with consistent spelling and type"))
    end
    return
end

# split_gaps and a cut name a piece "source[first-last]" after its source rows. It has
# fewer if someone cut it and gave the ID again. Read the range as such only if it holds
# the record, so that an ordinary ID like "rig[3-4]" stays whole. Splitting a fragment again nests its rows
# within those of the outer range. A source name can itself end in a range, so
# list the source at every depth, innermost first.
function _fragment_sources(d::Experiment)
    source, rows, reach, found = strip(d.id), length(d), 0, String[]
    while true
        m = match(_ROW_RANGE, source)
        isnothing(m) && break
        a, b = tryparse(Int, m[2]), tryparse(Int, m[3])
        !isnothing(a) && !isnothing(b) && 1 <= a <= b || break
        span = b - a + 1
        span >= max(rows, reach) || break
        source, reach = m[1], b
        push!(found, source)
    end
    return found
end

# A run is a source of its own pieces, also where it is passed as a whole.
_lineage(d) = String[strip(d.id);_fragment_sources(d)]
_all_sources(records) = unique(reduce(vcat, _lineage.(records); init = String[]))

# Name each shared source once, at the outermost depth its fragments share.
function _shared_sources(records)
    sources = _lineage.(records)
    shared(s) = count(x -> s in x, sources) > 1
    return unique(String[x[findlast(shared, x)] for x in sources if any(shared, x)])
end

# With `once`, a name for the case, a loop gets one warning instead of one for each call.
function _warn_once(text, once)
    isnothing(once) ? (@warn text) : (@warn text _id = once maxlog = 1)
    return nothing
end
function _warn_fragments(sources, consequence; once = nothing)
    isempty(sources) && return
    names = join(repr.(first(sources, 3)), ", ")
    length(sources) > 3 && (names *= " and $(length(sources) - 3) more")
    # Only the ID is known here. Runs imported from one table share a source too.
    return _warn_once("Records are pieces of the same run ($names). $consequence If they are separate runs, label each run or give each record an ID of its own.", once)
end

function _fold_indices(records, split, groups, cutoffs)
    if split === :grouped
        isnothing(cutoffs) || throw(ArgumentError("cutoffs require chronological validation"))
        isnothing(groups) && _warn_fragments(
            _shared_sources(records),
            "Without groups the same run can enter training and validation, which makes the loss optimistic. Pass one group label per record. If all pieces come from one long run, label them by time, for example by day."
        )
        labels = isnothing(groups) ? [d.id for d in records] :
            collect(_fold_sequence(groups, "group labels", (d.id for d in records)))
        length(labels) == length(records) || throw(DimensionMismatch("one group per record required"))
        _check_fold_labels(labels)
        keys = unique(labels)
        length(keys) >= 2 || throw(
            ArgumentError(
                "need at least two groups. Label the pieces of one long run by time, " *
                    "for example groups=[1, 1, 2, 2, 3]. For one record without gaps use split=:chronological with cutoffs"
            )
        )
        return [
            (train = findall(!isequal(g), labels), validation = findall(isequal(g), labels))
                for g in keys
        ]
    elseif split === :chronological
        isnothing(groups) || throw(ArgumentError("groups require grouped validation"))
        length(records) == 1 || throw(
            ArgumentError(
                "chronological validation needs one continuous record. " *
                    "For the pieces of a long run use groups instead, one label for each piece, for example its day"
            )
        )
        isnothing(cutoffs) && throw(ArgumentError("give the last training sample of each fold"))
        n = length(only(records))
        # Consume iterators once and validate before conversion. A matrix
        # would silently flatten distinct schedules in column-major order.
        source = cutoffs isa Integer ? (cutoffs,) : _fold_sequence(cutoffs, "training cutoffs")
        cuts = Int[]
        previous = 0
        for c in source
            c isa Integer && !(c isa Bool) && previous < c < n ||
                throw(ArgumentError("need strictly increasing integer training cutoffs in 1:$(n - 1)"))
            previous = Int(c)
            push!(cuts, previous)
        end
        isempty(cuts) && throw(ArgumentError("provide at least one training cutoff"))
        stops = [cuts[2:end]; n]
        return [(train = 1:c, validation = (c + 1):stop) for (c, stop) in zip(cuts, stops)]
    end
    throw(ArgumentError("split must be :grouped or :chronological"))
end

function _selection_frequency(history, terms)
    good = [f for f in history if f.converged]
    return [
        isempty(good) ? fill(missing, length(terms[j])) :
            [count(f -> k in f.selected[j], good) / length(good) for k in eachindex(terms[j])]
            for j in eachindex(terms)
    ]
end

_merged(lists) = unique(Symbol[w for list in lists for w in list])

# A numerical stop keeps the last accepted support. Surface it separately
# from a failed fit or trajectory, including a selector used only to start ELS.
_equation_stops(equations) = Symbol[eq.stop for eq in equations]
function _stop_warnings(stops, initial_stops = (), warnings = Symbol[])
    :numerical_failure in stops || :numerical_failure in initial_stops || return warnings
    return :numerical_failure in warnings ? warnings : Symbol[warnings..., :numerical_failure]
end
_rank_warnings(equations) = _merged(eq.warnings for eq in equations)

# A finite mean can have an overflowing numerator. Retry just the scalar
# reduction, never the fit or the forecast. Genuine failures remain Inf.
function _validation_mean(total, n; positive = false)
    s = total(Float64)
    isfinite(s) && return _positive_loss(s / n, positive)
    _check_extended_precision()
    return Float64(total(BigFloat) / n)
end

# A subnormal physical RMSE can lose most of its digits before
# normalization, even when the scaled loss is ordinary. On this rare
# path divide the original errors by the fixed scale before reduction.
function _validation_rmse(T, p, d, j, rmse, scale)
    0 < rmse < floatmin(Float64) || return T(rmse) / scale
    rows = (p.initialization + 1):length(d)
    e = [(Float64(p.values[j, k]) - Float64(d.y[j, k])) / scale for k in rows]
    return norm(e) / sqrt(length(rows))
end

function _validation_fold(
        spec, estimator, train, val, weighting, objective, horizon, scales,
        limit, plans, direct_opts
    )
    result = try
        isnothing(direct_opts) ? fit(spec, train, estimator; weighting) :
            _fit_direct(spec, train, estimator, direct_opts, weighting)
    catch err
        # Only a declared lack of support in the data counts as a failed fold.
        err isa EstimationError || rethrow()
        return (;
            train_ids = [d.id for d in train], validation_ids = [d.id for d in val],
            converged = false, reason = err.reason, message = err.message, warnings = Symbol[],
            trajectory_warnings = Symbol[], selected = Vector{Int}[],
            coefficients = Vector{Float64}[], scaling = nothing, scores = NamedTuple[], loss = Inf,
            stops = Symbol[], ranks = Int[], conditions = Float64[], initial_stops = Symbol[],
        )
    end
    iterative = result isa Union{NamedTuple, Report}
    converged = !iterative || result.converged
    m = iterative || !isnothing(direct_opts) ? result.model : result
    scaling = isnothing(direct_opts) ? nothing : result.scaling
    scores = NamedTuple[]
    if converged
        for d in val
            p = if !isnothing(direct_opts)
                predict(result, d; limit)
            elseif objective === :simulation
                simulate(m, d.u; history = prefix(d, m.warmup), limit = limit)
            else
                predict(m, d; horizon = horizon, limit = limit, plan = _plan_for(plans, d.id))
            end
            by_output = metrics(p, d)
            loss = _validation_mean(length(scales); positive = any(o -> o.rmse > 0, by_output)) do T
                sum(
                    _validation_rmse(T, p, d, j, by_output[j].rmse, scales[j])
                        for j in eachindex(scales)
                )
            end
            push!(
                scores, (;
                    id = d.id, loss, by_output, status = p.status,
                    first_invalid = p.first_invalid, failed_step = p.failed_step,
                    n = first(by_output).n, nfinite = first(by_output).nfinite,
                    mode = p.mode, evidence = p.evidence, availability = p.availability,
                    input_leads = p.input_leads, clock_tolerance = p.clock_tolerance,
                    lateness = p.lateness, warnings = p.warnings,
                )
            )
        end
    end
    loss = if converged
        _validation_mean(
            T -> sum(T(s.loss) for s in scores), length(scores);
            positive = any(s -> s.loss > 0, scores)
        )
    else
        Inf
    end
    reason = iterative ? result.reason : :direct
    # A nonconverged external estimator may have no diagnostic model, and a model of kernels has no equations.
    equations = m isa Model ? m.equations : ()
    selected = if !converged
        Vector{Int}[]
    elseif iterative
        [copy(result.support)]
    else
        Vector{Int}[copy(eq.selected) for eq in equations]
    end
    coefficients = converged ? Vector{Float64}[copy(eq.coefficients) for eq in equations] : Vector{Float64}[]
    stops = _equation_stops(equations)
    ranks = Int[eq.rank for eq in equations]
    conditions = Float64[eq.condition for eq in equations]
    initial_stops = estimator isa ELS ? _equation_stops(result.initial_model.equations) : Symbol[]
    warnings = _stop_warnings(stops, initial_stops, iterative ? result.warnings : Symbol[])
    warnings = union(warnings, _rank_warnings(m isa InputModel ? _equations(m) : equations))
    return (;
        train_ids = [d.id for d in train], validation_ids = [d.id for d in val],
        converged, reason, message = "", warnings,
        trajectory_warnings = _merged(s.warnings for s in scores),
        selected, coefficients, scaling, scores, loss, stops, ranks, conditions, initial_stops,
    )
end

# What `fit` takes if no estimator is given.
_usual_estimator(::NARX) = LeastSquares()

# Snapshot mutable built-in state. Keep user-supplied callables intact,
# including their identity when a basis key is shared between terms.
function _tuning_candidate(spec, est, terms = spec.terms, guard = spec.warmup)
    model = NARX(_snapshot.(terms); warmup = guard, contemporaneous = spec.contemporaneous)
    solver = est isa Union{FROLS, ELS{FROLS}} ? deepcopy(est) : est
    return model, solver
end

"""
    tune(candidates, records; split=:grouped, groups=nothing, cutoffs=nothing,
         objective=:simulation, horizon=1, warmup=nothing, scales=nothing,
         weighting=:rows, limit=Inf, plans=nothing, refit=false)

Compare candidates on recordings that their fit has not seen. A candidate is a pair such as `(spec, LeastSquares())` or `(spec, FROLS(max_terms=4))`.
A specification alone takes its usual estimator, so [`Volterra`](@ref)`(ulags=1:100)` is a candidate too.
Give them names for a readable table, as in `["delay \$d" => (spec(d), ELS()) for d in 1:8]`.
Each recording is left out once, the candidates are fitted to the others, and the smallest mean error wins.

# Keywords
- `objective`: the error to compare. `:simulation` is a free run, `:prediction` one step ahead, `:horizon` with `horizon=h` means `h` steps ahead. To find
  a delay take `:prediction` and a noise term, see [Find lags and delays](@ref).
- `groups`: one label for each recording. Recordings with the same label are left out together. Use it for runs of one machine or pieces of one run.
- `split=:chronological` with `cutoffs=[1000, 1500]` works on one long recording: fit up to a cutoff, score on what follows.
- `refit=true` fits the winner to all recordings and returns it as `model`.
- `scales`: one divisor for each output, if their units differ.
- `weighting` as in [`fit`](@ref), `limit` as in [`predict`](@ref), `plans` with one [`InputPlan`](@ref) for each recording, `warmup` for a longer common history.

# Result
- `best`: position of the winner, or `nothing` if every candidate failed. `names` has the names of all candidates, so `names[best]` is that of the winner. `chosen`: the winning pair. `model`: its fit, if you asked for `refit`.
- `ties`: all candidates whose loss is equal to the best one up to rounding (`tie_tolerance`). A tie means that these data do not decide.
- `history`: for each candidate its `candidate` pair, `loss` (the mean RMSE of the folds, in the unit of the output unless you gave `scales`), `frequency` (how often each term was chosen), `estimator_warnings`, `trajectory_warnings` and `folds`. A fold has the
  `train_ids` and `validation_ids`, `converged`, `reason`, `message`, `warnings`, `trajectory_warnings`, `selected`, `coefficients`, `scaling`, `scores`, `loss`, `stops`, `ranks`, `conditions` and `initial_stops`.
- `refit_warnings` and `refit_failure`: read them before you use `model`.
- The settings: `warmup`, `objective`, `horizon`, `split`, `folds`, `weighting`, `scales` and `limit`.

A candidate that cannot be fitted in some fold gets an infinite loss, and the search goes on. All candidates are scored on the same samples.

The loss of the winner is too good, because it won. Report the error on a recording that took no part. On pure noise, with 4 runs of 24 samples and 60 candidates, the winner looked about 6 % better
than it was, with 240 samples 0.4 %. (Synthetic evidence, from
[`benchmarks/selection_optimism.jl`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/benchmarks/selection_optimism.jl).)
"""
function tune(candidates, records; refit::Bool = false, kwargs...)
    _check_keywords(
        :tune, (:split, :groups, :cutoffs, :objective, :horizon, :warmup, :scales, :weighting, :limit, :plans, :refit),
        kwargs, "Options of an estimator go to it, as in (spec, LeastSquares(ridge=0.1)). To standardize inside each fold use compare_direct."
    )
    # A one-shot iterator of records must survive until the refit.
    ds = refit ? _records(records) : records
    cv = _tune(candidates, ds, nothing; kwargs...)
    model, refit_failure, refit_warnings = refit && !isnothing(cv.chosen) ?
        _refit_chosen(cv, ds) : (nothing, nothing, Symbol[])
    return Report(:tune, (; cv..., model, refit_failure, refit_warnings))
end

# Report a failed refit as compare_direct does. The folds stay readable. The
# design of all records can exceed the memory limit even if every fold fits.
# Any other error is one of the estimator and must reach the user.
_refit_failure(err) = err isa Union{EstimationError, OutOfMemoryError} ||
    err isa ArgumentError && occursin("max_bytes", err.msg)
function _refit_chosen(cv, records)
    spec, estimator = cv.chosen
    result = try
        fit(spec, records, estimator; cv.weighting)
    catch err
        _refit_failure(err) || rethrow()
        return nothing, err, Symbol[]
    end
    iterative = result isa Union{NamedTuple, Report}
    iterative && !result.converged && return nothing,
        EstimationError(result.reason, "the refit on all records did not converge"), result.warnings
    m = iterative ? result.model : result
    initial = estimator isa ELS ? _equation_stops(result.initial_model.equations) : Symbol[]
    m isa InputModel && return m, nothing, _rank_warnings(_equations(m))
    warnings = _stop_warnings(_equation_stops(m.equations), initial, iterative ? result.warnings : Symbol[])
    return m, nothing, union(warnings, _rank_warnings(m.equations))
end

# Candidates may have names, in a named tuple or as `name => (spec, estimator)`.
function _named_candidates(candidates)
    candidates isa NamedTuple && return [string(k) for k in keys(candidates)], collect(Any, values(candidates))
    options = collect(_fold_sequence(candidates, "candidate pairs"))
    named = !isempty(options) && all(x -> x isa Pair, options)
    names = named ? [string(first(x)) for x in options] : string.(eachindex(options))
    allunique(names) || throw(ArgumentError("candidate names must be distinct"))
    return names, named ? Any[last(x) for x in options] : options
end

function _tune(
        candidates, given, direct_opts; split::Symbol = :grouped, groups = nothing, cutoffs = nothing,
        objective::Symbol = :simulation, horizon::Integer = 1, warmup = nothing,
        scales = nothing, weighting::Symbol = :rows, limit::Real = Inf, plans = nothing
    )
    records = _records(given)
    isempty(records) && throw(ArgumentError("provide development data"))
    names, options = _named_candidates(candidates)
    isempty(options) && throw(ArgumentError("at least one candidate required"))
    options = Any[c isa Union{NARX, Volterra} ? (c, _usual_estimator(c)) : c for c in options]
    all(
        c -> c isa Tuple && length(c) == 2 && first(c) isa Union{NARX, Volterra} &&
            applicable(fit, first(c), records, last(c)), options
    ) ||
        throw(ArgumentError("give (specification, estimator) tuples, for example (spec, LeastSquares())"))
    objective in (:simulation, :prediction, :horizon) || throw(ArgumentError("invalid objective"))
    shortest = minimum(length, records)
    !(horizon isa Bool) && 1 <= horizon <= shortest && (objective === :horizon || horizon == 1) ||
        throw(ArgumentError("use a positive rolling horizon with :horizon only"))
    horizon = Int(horizon)
    _check_prediction_limit(limit)
    table = _plan_table(plans)
    isnothing(table) || objective !== :simulation ||
        throw(ArgumentError("input plans apply to the :prediction and :horizon objectives"))
    d0 = first(records)
    ny = size(d0.y, 1)
    all(
        d -> d.Ts == d0.Ts && d.ynames == d0.ynames && d.unames == d0.unames &&
            d.yunits == d0.yunits && d.uunits == d0.uunits &&
            d.availability == d0.availability, records
    ) ||
        throw(ArgumentError("records must have the same sampling period and channel metadata"))
    allunique([d.id for d in records]) || throw(ArgumentError("duplicate record ID"))
    scale = _validation_scales(d0, scales)
    folds = _fold_indices(records, split, groups, cutoffs)
    multiplicity = isnothing(direct_opts) ? nothing : direct_opts.fold_counts
    mass = isnothing(multiplicity) ? length(folds) : sum(multiplicity)
    resolved = [_resolve(c[1], d0) for c in options]
    required = maximum(last, resolved)
    guard = isnothing(warmup) ? required : warmup
    guard isa Integer && !(guard isa Bool) && required <= guard ||
        throw(ArgumentError("warmup must be at least $required, the largest lag of the candidates"))
    guard <= shortest - horizon ||
        throw(ArgumentError("a warm-up of $guard must leave a target in every record" * _short_hint(records, guard + horizon)))
    guard = Int(guard)
    configs = [
        _tuning_candidate(spec, est, terms, guard)
            for ((spec, est), (terms, _)) in zip(options, resolved)
    ]
    runs = [NamedTuple[] for _ in configs]
    first_target = guard + (objective === :horizon ? horizon : 1)
    # Standardization and the return to physical units both use Float64.
    standardized = !isnothing(direct_opts) && direct_opts.preprocess === :standardize
    unit = standardized ? eps(Float64) : eps(mapreduce(d -> eltype(d.y), promote_type, records))
    roundoff = 0.0
    for (fold_index, f) in enumerate(folds)
        train, val = if split === :grouped
            records[f.train], records[f.validation]
        else
            [_validation_segment(d0, f.train)], [_validation_segment(d0, f.validation)]
        end
        fold_plans = if isnothing(table) || split === :grouped
            table
        else
            id = only(val).id
            Dict(id => _plan_segment(_plan_for(table, d0.id), d0, f.validation, id))
        end
        all(d -> length(d) > guard, train) && all(d -> length(d) >= guard + horizon, val) ||
            throw(
            ArgumentError(
                "training or validation segment too short for the common mask" *
                    _orientation_hint(records)
            )
        )
        # Average the largest scored target exactly as the loss averages errors.
        copies = isnothing(multiplicity) ? 1 : multiplicity[fold_index]
        roundoff += _validation_mean(ny * length(val) * mass) do T
            T(64unit) * copies * sum(
                T(maximum(abs, @view(d.y[j, first_target:end]))) / scale[j]
                    for d in val for j in 1:ny
            )
        end
        for (i, (spec, est)) in enumerate(configs)
            push!(
                runs[i], _validation_fold(
                    spec, est, train, val, weighting,
                    objective, horizon, scale, limit, fold_plans, direct_opts
                )
            )
        end
    end
    history = map(eachindex(configs)) do i
        loss = _validation_mean(mass; positive = any(f -> f.loss > 0, runs[i])) do T
            isnothing(multiplicity) ? sum(T(f.loss) for f in runs[i]) :
                sum(m * T(f.loss) for (m, f) in zip(multiplicity, runs[i]))
        end
        frequency = _selection_frequency(runs[i], first(resolved[i]))
        (;
            candidate = configs[i], loss, folds = runs[i], frequency,
            estimator_warnings = _merged(f.warnings for f in runs[i]),
            trajectory_warnings = _merged(f.trajectory_warnings for f in runs[i]),
        )
    end
    best_loss, idx = findmin([h.loss for h in history])
    best = isfinite(best_loss) ? idx : nothing
    chosen = isnothing(best) ? nothing : _tuning_candidate(configs[best]...)
    # Loss gaps this small can come from rounding at the precision of the data.
    # The second term covers fits that are exact up to rounding of the targets.
    tie_tolerance = isnothing(best) ? NaN : sqrt(unit) * best_loss + roundoff
    ties = [i for (i, h) in enumerate(history) if isfinite(h.loss) && h.loss - best_loss <= tie_tolerance]
    return (;
        best, names, chosen, ties, tie_tolerance, history, warmup = guard, objective, horizon,
        split, folds, weighting, scales = scale, limit,
    )
end
