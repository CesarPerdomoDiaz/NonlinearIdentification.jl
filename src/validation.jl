# Numeric summaries use Float64 irrespective of the coefficient type. The linear
# quantile convention is the same as the usual type-7 empirical quantile.
function _empirical_quantile(sorted, q)
    i = 1 + (length(sorted) - 1) * q
    j = floor(Int, i)
    j == length(sorted) && return sorted[end]
    a, b = sorted[j], sorted[j+1]
    # In this range the difference is exact. Round the interpolation
    # only once, including at a midpoint between adjacent subnormals.
    max(abs(a),abs(b)) <= floatmin(Float64) && return fma(i-j,b-a,a)
    return signbit(a) == signbit(b) ? a + (i - j) * (b - a) : (j + 1 - i) * a + (i - j) * b
end

# Preserve a positive error even below the least representable scale.
# Zero is an actionable boundary, for example at max_loss=0.
_positive_loss(value,positive) = iszero(value) && positive ? nextfloat(0.) : value

# TwoSum with the larger term first. Keep both halves of each pair
# until the reduction so small differences survive cancellation.
@inline function _score_add(a,b)
    hi,lo = abs(a) >= abs(b) ? (a,b) : (b,a)
    s = hi+lo
    s,lo-(s-hi)
end

function _score_mean(pairs)
    n = length(pairs)
    s = e = lost = 0.0
    for (x,y) in pairs
        a,b = Float64(x),Float64(y)
        if a != x || b != y
            return _exact_score_mean(pairs)
        end
        for z in (a,-b)
            s,r = _score_add(s,z)
            e,u = _score_add(e,r)
            lost += abs(u)
        end
    end
    v,r = _score_add(s,e)
    # Retry only on overflow or material loss in the correction itself.
    (!isfinite(v) || lost > eps(v)) && return _exact_score_mean(pairs)
    q = v/n
    q + (fma(-q,Float64(n),v)+r)/n
end

# The usual BigFloat-to-rational and rational-to-Float64 conversions
# can both consult the caller's current BigFloat precision.
function _exact_score(x)
    if x isa BigFloat && !iszero(x)
        m,e,d = Base.decompose(x)
        return (m << max(0,e)) // (BigInt(d) << max(0,-e))
    end
    Rational{BigInt}(x isa Union{Integer,Rational,AbstractFloat} ? x : Float64(x))
end

@noinline function _exact_score_mean(pairs)
    q = sum(_exact_score(x)-_exact_score(y) for (x,y) in pairs)/length(pairs)
    _inference_round(numerator(q),denominator(q),0;required=false)
end

function _score_window(p::Prediction, d::Experiment, start::Integer, stop::Integer=length(d))
    size(p.values) == size(d.y) || throw(DimensionMismatch("prediction and observation axes differ"))
    isnothing(p.trial_id) || p.trial_id == d.id ||
        throw(ArgumentError("trial ID differs between prediction and observation"))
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
    metrics(prediction, trial; start=prediction.initialization+1, stop=length(trial))

Score all samples from `start` through `stop`. Returns one row per output with
the fields `rmse`, `mae`, `bias`, `p95`, `fit`, `n` and `nfinite`. `p95` is the
95th percentile of the absolute error and `n` the number of scored samples. Bias
is prediction minus measurement. Fit is 100 times one minus the ratio of
error norm to mean-centred measurement norm. It is missing for constant
measurements. Positive RMSE and MAE below Float64 resolution retain the
smallest positive Float64 to distinguish them from exact fits. A failed path
has infinite RMSE, MAE and absolute p95, even when the finite prefix was
accurate. See `nfinite` for its length. Supply distinct trial IDs to detect
swapped records on the same time grid.
"""
function metrics(p::Prediction, d::Experiment; start::Integer=p.initialization + 1,
                 stop::Integer=length(d))
    rows, nfinite = _score_window(p, d, start, stop)
    n = length(rows)
    return Table(:metrics, map(axes(d.y, 1)) do j
        y = Float64.(@view d.y[j, rows])
        e = Float64.(@view p.values[j, rows]) .- y
        if nfinite != n || !all(isfinite, e)
            return (; rmse=Inf, mae=Inf, bias=NaN, p95=Inf, fit=missing, n, nfinite)
        end
        # Form a ratio of RMS quantities. Unscaled vector norms can overflow
        # even when every error and the true RMSE fit into Float64.
        epeak = maximum(abs, e)
        relative = _unitpeak(e)
        erms = sqrt(sum(abs2, relative) / n)
        rmse = _positive_loss(epeak * erms,epeak > 0)
        mae = _positive_loss(epeak * (sum(abs, relative) / n),epeak > 0)
        bias = _score_mean(zip(view(p.values,j,rows),y))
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
            ypeak = maximum(abs,y)
            yrms = sqrt(sum(x -> abs2(x-level),scaled)/n)
            denom = ypeak*yrms
            # A ratio of subnormal norms can still have full precision.
            ratio = min(rmse,denom) < floatmin(Float64) ?
                    (epeak/ypeak)*(erms/yrms) : rmse/denom
            100 * (1-ratio)
        end
        return (; rmse, mae, bias, p95=_empirical_quantile(sort!(abs.(e)), 0.95),
                fit=quality, n, nfinite)
    end)
end

# Rescaling the operands *before* squaring preserves Pearson correlations
# and avoids overflow in the nonlinear diagnostics.
function _unitpeak(x)
    a = maximum(abs, x)
    return iszero(a) ? zeros(length(x)) : Float64.(x) ./ a
end

_midrange(lo, hi) = signbit(lo) == signbit(hi) ? lo + (hi-lo)/2 : (lo+hi)/2

# Scaled deviations of x from a reference inside its own range. The difference
# of nearby floating-point numbers is exact, so small variation around a large
# offset survives. Correlation does not depend on the reference or the scale.
function _deviations(x)
    lo, hi = extrema(x)
    _unitpeak(x .- _midrange(lo, hi))
end

# The same for x.^2, using |x|^2 - c^2 = (|x| - c) * (|x| + c). Squaring first
# would round away the variation, or overflow.
function _square_deviations(x)
    a = abs.(x)
    lo, hi = extrema(a)
    lo == hi && return zeros(length(a))
    c = _midrange(lo, hi)
    _unitpeak(_unitpeak(a .- c) .* (a ./ hi .+ c / hi))
end

# The same for x.*z. With x = c + dx and z = h + dz the constant c*h does not
# affect a correlation, and forming it would round away the variation.
function _product_deviations(x, z)
    px, pz = maximum(abs, x), maximum(abs, z)
    (iszero(px) || iszero(pz)) && return zeros(length(x))
    c, h = _midrange(extrema(x)...), _midrange(extrema(z)...)
    dx, dz = (x .- c) ./ px, (z .- h) ./ pz
    _unitpeak((c/px) .* dz .+ (h/pz) .* dx .+ dx .* dz)
end

function _lagcorr(x, z, lag; squarex=false, squarez=false, factor=nothing)
    n = length(x) - lag
    n >= 2 || return missing
    # Use the overlap alone. Values outside it must not affect the reference.
    a = (squarex ? _square_deviations : _deviations)(@view(x[lag+1:end]))
    b = isnothing(factor) ? (squarez ? _square_deviations : _deviations)(@view(z[1:n])) :
        _product_deviations(@view(z[1:n]), @view(factor[1:n]))
    (allequal(a) || allequal(b)) && return missing
    a .-= sum(a) / n
    b .-= sum(b) / n
    den = norm(a) * norm(b)
    return iszero(den) ? missing : clamp(dot(a, b) / den, -1.0, 1.0)
end

"""
    diagnostics(prediction, trial; maxlag=10, start=prediction.initialization+1)

Pearson correlations on overlapping, scored samples for lags `0:maxlag`.
Returns one row per output with the fields `acf`, `squared_acf`, `input`,
`squared_input`, `squared_residual`, `squared_pair`, `input_residual` and `band`.
Residuals are measurement minus prediction. `acf` is their autocorrelation
and `input[i, ℓ+1]` uses the past
input `u[i, k-ℓ]`. Also report autocorrelation of squared residuals (`squared_acf`),
residuals versus squared inputs (`squared_input`), squared residuals versus inputs
(`squared_residual`) and versus squared inputs (`squared_pair`), and residuals
versus the earlier product of residual and input (`input_residual`, from lag
one). Together these cover the tests of
[Billings and Chen (1989)](https://doi.org/10.1080/00207178908953473) at
nonnegative lags.
Constant segments, fewer than two pairs and failed paths give `missing`.

`band[ℓ+1]` is `1.96/√pairs`, the large-sample 95% limit for one correlation
of a correct model with independent innovations of constant variance. It is
`missing` unless `prediction` is a one-step prediction. If a controller uses the present output,
ignore lag zero of the fields with an input: the input then contains the present innovation. With known coefficients
about one lag in twenty leaves the band by chance, more often on fresh records
when the coefficients are estimated. With noise terms it is more often too: their innovations start from zeros, so
give a later `start`. After `ELS` with two slow noise lags 6 to 13 % of the correlations then left the band on a fresh record.

Evidence: **synthetic evidence**. The rates come from simulated draws of two
processes in `examples/residual_band.jl`.
"""
function diagnostics(p::Prediction, d::Experiment;
                     maxlag::Integer=10, start::Integer=p.initialization + 1)
    maxlag >= 0 || throw(ArgumentError("maxlag must be nonnegative"))
    rows, nfinite = _score_window(p, d, start)
    inputs = [Float64.(@view d.u[i, rows]) for i in axes(d.u, 1)]
    # Only one-step errors of a correct model are independent of the past.
    band = Union{Missing,Float64}[p.horizon == 1 && length(rows) - lag >= 2 ?
        1.959963984540054/sqrt(length(rows) - lag) : missing for lag in 0:maxlag]
    return map(axes(d.y, 1)) do j
        acf = Vector{Union{Missing,Float64}}(missing, maxlag + 1)
        squared_acf = copy(acf)
        input = Matrix{Union{Missing,Float64}}(missing, length(inputs), maxlag + 1)
        squared_input, squared_residual = copy(input), copy(input)
        squared_pair, input_residual = copy(input), copy(input)
        e = Float64.(@view d.y[j, rows]) .- Float64.(@view p.values[j, rows])
        if nfinite == length(rows) && all(isfinite, e)
            for lag in 0:maxlag
                acf[lag + 1] = _lagcorr(e, e, lag)
                squared_acf[lag + 1] = _lagcorr(e, e, lag; squarex=true, squarez=true)
                for (i, u) in enumerate(inputs)
                    input[i, lag + 1] = _lagcorr(e, u, lag)
                    squared_input[i, lag + 1] = _lagcorr(e, u, lag; squarez=true)
                    squared_residual[i, lag + 1] = _lagcorr(e, u, lag; squarex=true)
                    squared_pair[i, lag + 1] = _lagcorr(e, u, lag; squarex=true, squarez=true)
                    iszero(lag) || (input_residual[i, lag + 1] = _lagcorr(e, e, lag; factor=u))
                end
            end
        end
        (; acf, squared_acf, input, squared_input, squared_residual, squared_pair, input_residual, band)
    end
end

function _check_draws(draws,seed,minimum)
    !(draws isa Bool) && minimum <= draws <= typemax(Int) ÷ sizeof(Int) ||
        throw(ArgumentError("need at least $minimum draws and a representable result length"))
    !(seed isa Bool) && seed >= 0 || throw(ArgumentError("seed must be a nonnegative integer"))
end

function _bootstrap_tail(level)
    0 < Float64(level) < 1 ||
        throw(ArgumentError("level must lie strictly between zero and one in Float64"))
    (1-Float64(level))/2
end

# Half-width multiplier of a central Student-t interval with integer degrees
# of freedom, from the finite trigonometric form of its distribution
# (Abramowitz and Stegun, 26.7.3 and 26.7.4). The bisection variable is the
# angle atan(t/sqrt(dof)). Returning its upper end rounds outward.
function _student_quantile(tail, dof)
    function central(angle)
        s,c = sincos(angle)
        dof == 1 && return 2angle/pi
        term = total = isodd(dof) ? c : 1.0
        for k in (isodd(dof) ? 3 : 2):2:dof-2
            term *= (k-1)/k*c^2
            total += term
            term <= eps(total) && break
        end
        isodd(dof) ? 2/pi*(angle+s*total) : s*total
    end
    lo,hi = 0.0,pi/2
    while true
        mid = (lo+hi)/2
        lo < mid < hi || break
        central(mid) < 1-2tail ? (lo = mid) : (hi = mid)
    end
    sqrt(Float64(dof))*tan(hi)
end

# For independent differences of equal variance the squared spread of the
# moving-block sums is a quadratic form. Its mean and variance follow from the
# overlap counts G[i,j] = max(0,block-|i-j|) of those sums. Return its mean and
# the degrees of freedom of the chi-square variable with the same first two
# moments. Block one gives n-1 for both. Rounding down only widens the interval.
function _block_calibration(n, block)
    # Two complete blocks guarantee m > b, so every lag below b occurs.
    b,m = Float64(block),Float64(n-block+1)
    reach(k) = k*b-k*(k+1)/2
    overlap = [b+reach(min(b,i)-1)+reach(min(b-1,m-i)) for i in 1:m]
    shared = sum(overlap)/m
    mass = m*b-shared
    square = m*b^2+2sum(j -> (m-j)*(b-j)^2,1:block-1;init=0.0)-2sum(abs2,overlap)/m+shared^2
    (;mass,dof=max(1,floor(Int,mass*(mass/square)*(1+8eps()))))
end

# Standard error of the mean from the spread of all complete moving blocks,
# unbiased in its square for independent differences. Block one is s/sqrt(n).
function _block_stderr(d, block, mass)
    lo,hi = extrema(d)
    lo == hi && return 0.0
    z = d .- _midrange(lo,hi)
    peak = maximum(abs,z)
    z ./= peak
    n = length(z)
    sums = similar(z,n-block+1)
    sums[1] = sum(view(z,1:block))
    for i in 2:length(sums)
        sums[i] = sums[i-1]+(z[i+block-1]-z[i-1])
    end
    sums .-= sum(sums)/length(sums)
    relative = norm(sums)/sqrt(n*mass)
    # Periodic differences can cancel within every block. Equal block sums
    # say nothing about the uncertainty of the mean.
    relative > n*eps() || throw(ArgumentError("block sums do not vary, choose another block length"))
    _positive_loss(relative*peak,true)
end

"""
    paired_bootstrap(a, b; block=1, draws=2000, seed=123, level=0.95)

Confidence interval for the paired mean difference `a - b`, with its
moving-block bootstrap replicates. Returns the fields `estimate`, `lower`,
`upper`, `block`, `draws`, `seed`, `level`, `replicates`, `stderr` and `dof`.
Pass one aligned, time-ordered score per
record. Use `block=1` for independent record pairs and longer blocks for
neighbours that depend on each other.

The interval is `estimate` plus and minus a Student-t quantile times `stderr`.
This standard error comes from the spread of all complete moving blocks. Its
scale and its `dof` make the interval reach `level` for independent, normally
distributed differences, however few. With `block=1` it is the paired t
interval with `n - 1` degrees of freedom. At least two complete blocks are
required, so `2block <= n`. A shorter series raises an `ArgumentError`.

Skewed differences, common with squared errors, are covered less often than
`level` when there are few pairs. In simulations with 5 pairs, a nominal 95%
interval covered 95% for normal but 82% for lognormal differences. With 20
pairs the lognormal figure was 86.5%. Positive dependence that outlasts a block
also lowers coverage. So do end records noisier than the rest when `block` is
long, because fewer blocks contain them. The manual tabulates the measured
values. Show every paired difference next to the interval.

`level` holds for one comparison chosen in advance. Among 5 equally good
candidates and 10 pairs, the best-looking one appeared better than the baseline
in 8.2% of simulations instead of 2.5%. For m comparisons use
`level=1-0.05/m`, or choose the candidate on other records.

Evidence: **synthetic evidence**. Simulated differences, from `benchmarks/paired_interval.jl`.

`draws` and `seed` only affect `replicates`, never the interval. Each replicate
joins randomly chosen blocks without wrapping from the last record to the
first, and truncates the final block to the observed length. Percentiles of
the replicates are too narrow for a confidence interval with few blocks.
Identical differences give an interval of zero width, which is no evidence
of certainty. Scores, their paired differences and the interval must fit
within Float64 range. Failed runs must be reported separately.
"""
function paired_bootstrap(a::AbstractVector, b::AbstractVector;
                          block::Integer=1, draws::Integer=2000,
                          seed::Integer=123, level::Real=0.95)
    n = length(a)
    n == length(b) || throw(DimensionMismatch("paired vectors must have equal length"))
    !(block isa Bool) && 1 <= block < n || throw(ArgumentError("require 1 ≤ block < number of pairs"))
    # A single complete block shows no variation between blocks.
    block <= n ÷ 2 || throw(ArgumentError(
        "$n pairs hold fewer than two complete blocks of $block, collect more pairs or justify a shorter block"))
    _check_draws(draws,seed,2)
    tail = _bootstrap_tail(level)
    all(x -> x isa Real && isfinite(x), a) && all(x -> x isa Real && isfinite(x), b) ||
        throw(ArgumentError("paired scores must all be finite"))
    pairs = collect(zip(a,b))
    for (x,y) in pairs
        u,v = Float64(x),Float64(y)
        isfinite(u) && isfinite(v) || throw(ArgumentError("paired score exceeds Float64 range"))
        (iszero(u) && !iszero(x) || iszero(v) && !iszero(y)) &&
            throw(ArgumentError("paired score below Float64 range"))
        if u != x || v != y
            delta = abs(_exact_score(x)-_exact_score(y))
            iszero(delta) || (2delta > nextfloat(0.) && delta <= floatmax()) ||
                throw(ArgumentError("paired difference outside Float64 range"))
        else
            isfinite(u-v) || throw(ArgumentError("paired differences exceed Float64 range"))
        end
    end
    width = Int(block)
    # The interval uses every block once. No seed or draw count can move it.
    estimate = _score_mean(pairs)
    mass,dof = _block_calibration(n,width)
    stderr = _block_stderr([_score_mean((pair,)) for pair in pairs],width,mass)
    half = _positive_loss(_student_quantile(tail,dof)*stderr,stderr > 0)
    lower,upper = estimate-half,estimate+half
    isfinite(lower) && isfinite(upper) ||
        throw(ArgumentError("interval exceeds Float64 range, rescale the scores"))
    sample = similar(pairs)
    rng = Random.Xoshiro(seed)
    replicates = Vector{Float64}(undef, Int(draws))
    for r in eachindex(replicates)
        for i in 1:width:n
            k = rand(rng, 1:(n - width + 1))
            for offset in 0:min(width - 1, n - i)
                sample[i+offset] = pairs[k+offset]
            end
        end
        replicates[r] = _score_mean(sample)
    end
    return Report(:paired_bootstrap, (; estimate, lower, upper, block, draws, seed, level, replicates, stderr, dof))
end

function _validation_segment(d, rows)
    # Validation folds are internal, with fresh histories. Keep the parent
    # grid, since re-anchoring to one noisy timestamp can double the jitter.
    grid = _grid_times(d, rows)
    _experiment(d.y[:, rows], d.u[:, rows], d.Ts;
                id=string(d.id, "[", first(rows), "-", last(rows), "]"),
                ynames=d.ynames, unames=d.unames, yunits=d.yunits, uunits=d.uunits,
                availability=d.availability, timestamps=grid, atol=d.atol, origin=_starting(d.origin, d.origin.start+first(rows)-1))
end

function _fold_sequence(values, name, expected_names=nothing)
    # A named tuple is iterable in field order. Never silently assign the
    # scale or group of one channel or trial to another by position.
    if values isa NamedTuple
        !isnothing(expected_names) && String.(collect(keys(values))) == collect(expected_names) ||
            throw(ArgumentError("names and order must match the records or channels for $name"))
        return Base.values(values)
    end
    shape = Base.IteratorSize(values)
    applicable(iterate,values) && !(values isa Union{AbstractString,AbstractSet,AbstractDict}) &&
        !(shape isa Base.IsInfinite) && (!(shape isa Base.HasShape) || shape isa Base.HasShape{1}) ||
        throw(ArgumentError("provide a finite ordered one-dimensional sequence of $name"))
    values
end

# Validate each entry before conversion. Float64.(collect("10")) would
# silently change the loss to one using divisors 49 and 48.
function _validation_scales(d, scales)
    units = d.yunits
    if isnothing(scales)
        allequal(units) || throw(ArgumentError("provide a scale for each output when their units differ"))
        return ones(length(units))
    end
    items = scales isa Real ? (scales,) : _fold_sequence(scales,"output scales",d.ynames)
    values = Float64[]
    for s in items
        s isa Real && !(s isa Bool) && length(values) < length(units) ||
            throw(ArgumentError("give one positive finite numeric scale per output in channel order"))
        push!(values,Float64(s))
    end
    length(values) == length(units) && all(s -> 0 < s < Inf,values) ||
        throw(ArgumentError("give one positive finite scale per output"))
    values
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
    by_name = Dict{String,Any}()
    by_label = Dict{Any,String}()
    firstzero = nothing
    for g in labels
        g isa Pair && throw(ArgumentError("extract group labels from ID-to-group pairs in trial order"))
        if ismissing(g) || isnothing(g) || (g isa Real && !isfinite(g))
            throw(ArgumentError("provide a group identifier for every trial"))
        end
        # isequal splits signed zeros, but merges true with 1.0.
        # Neither ambiguity is safe for leave-group-out validation.
        if g isa Real && iszero(g)
            isnothing(firstzero) || isequal(firstzero,g) ||
                throw(ArgumentError("mixed signed zeros in group identifiers"))
            firstzero = g
        end
        # Numeric labels already share the equivalence relation used by
        # unique and findall. In particular 5 and 5.0 name the same rig.
        numeric && continue
        g isa Union{AbstractString,Symbol,Real} || continue
        name = String(strip(string(g)))
        !isempty(name) && isequal(get!(by_name,name,g),g) && get!(by_label,g,name) == name ||
            throw(ArgumentError("use distinct nonempty group identifiers with consistent spelling and type"))
    end
end

# split_gaps and a cut name a piece "source[first-last]" after its source rows. It has
# fewer if someone cut it and gave the ID again. Read the range as such only if it holds
# the record, so that an ordinary ID like "rig[3-4]" stays whole. Splitting a fragment again nests its rows
# within those of the outer range. A source name can itself end in a range, so
# list the source at every depth, innermost first.
function _fragment_sources(d::Experiment)
    source,rows,reach,found = strip(d.id),length(d),0,String[]
    while true
        m = match(_ROW_RANGE,source)
        isnothing(m) && break
        a,b = tryparse(Int,m[2]),tryparse(Int,m[3])
        !isnothing(a) && !isnothing(b) && 1 <= a <= b || break
        span = b-a+1
        span >= max(rows,reach) || break
        source,reach = m[1],b
        push!(found,source)
    end
    found
end

# A run is a source of its own pieces, also where it is passed as a whole.
_lineage(d) = String[strip(d.id);_fragment_sources(d)]
_all_sources(records) = unique(reduce(vcat,_lineage.(records);init=String[]))

# Name each shared source once, at the outermost depth its fragments share.
function _shared_sources(records)
    sources = _lineage.(records)
    shared(s) = count(x -> s in x,sources) > 1
    unique(String[x[findlast(shared,x)] for x in sources if any(shared,x)])
end

# With `once`, a name for the case, a loop gets one warning instead of one for each call.
function _warn_once(text, once)
    isnothing(once) ? (@warn text) : (@warn text _id=once maxlog=1)
    nothing
end
function _warn_fragments(sources, consequence; once=nothing)
    isempty(sources) && return
    names = join(repr.(first(sources,3)),", ")
    length(sources) > 3 && (names *= " and $(length(sources)-3) more")
    # Only the ID is known here. Runs imported from one table share a source too.
    _warn_once("Records are pieces of the same run ($names). $consequence If they are separate runs, label each run or give each record an ID of its own.", once)
end

function _fold_indices(records, split, groups, cutoffs)
    if split === :grouped
        isnothing(cutoffs) || throw(ArgumentError("cutoffs require chronological validation"))
        isnothing(groups) && _warn_fragments(_shared_sources(records),
            "Without groups the same run can enter training and validation, which makes the loss optimistic. Pass one group label per record.")
        labels = isnothing(groups) ? [d.id for d in records] :
            collect(_fold_sequence(groups, "group labels", (d.id for d in records)))
        length(labels) == length(records) || throw(DimensionMismatch("one group per trial required"))
        _check_fold_labels(labels)
        keys = unique(labels)
        length(keys) >= 2 || throw(ArgumentError("need at least two groups. " *
            "To validate on later samples of a single record use split=:chronological with cutoffs"))
        return [(train=findall(!isequal(g), labels), validation=findall(isequal(g), labels))
                for g in keys]
    elseif split === :chronological
        isnothing(groups) || throw(ArgumentError("groups require grouped validation"))
        length(records) == 1 || throw(ArgumentError("chronological validation needs one continuous trial"))
        isnothing(cutoffs) && throw(ArgumentError("give the last training sample of each fold"))
        n = length(only(records))
        # Consume iterators once and validate before conversion. A matrix
        # would silently flatten distinct schedules in column-major order.
        source = cutoffs isa Integer ? (cutoffs,) : _fold_sequence(cutoffs,"training cutoffs")
        cuts = Int[]
        previous = 0
        for c in source
            c isa Integer && !(c isa Bool) && previous < c < n ||
                throw(ArgumentError("need strictly increasing integer training cutoffs in 1:$(n - 1)"))
            previous = Int(c)
            push!(cuts,previous)
        end
        isempty(cuts) && throw(ArgumentError("provide at least one training cutoff"))
        stops = [cuts[2:end]; n]
        return [(train=1:c, validation=(c+1):stop) for (c, stop) in zip(cuts, stops)]
    end
    throw(ArgumentError("split must be :grouped or :chronological"))
end

function _selection_frequency(history, terms)
    good = [f for f in history if f.converged]
    return [isempty(good) ? fill(missing, length(terms[j])) :
            [count(f -> k in f.selected[j], good) / length(good) for k in eachindex(terms[j])]
            for j in eachindex(terms)]
end

_merged(lists) = unique(Symbol[w for list in lists for w in list])

# A numerical stop keeps the last accepted support. Surface it separately
# from a failed fit or trajectory, including a selector used only to start ELS.
_equation_stops(equations) = Symbol[eq.stop for eq in equations]
function _stop_warnings(stops, initial_stops=(), warnings=Symbol[])
    :numerical_failure in stops || :numerical_failure in initial_stops || return warnings
    :numerical_failure in warnings ? warnings : Symbol[warnings..., :numerical_failure]
end
_rank_warnings(equations) = _merged(eq.warnings for eq in equations)

# A finite mean can have an overflowing numerator. Retry just the scalar
# reduction, never the fit or the forecast. Genuine failures remain Inf.
function _validation_mean(total, n; positive=false)
    s = total(Float64)
    isfinite(s) && return _positive_loss(s/n,positive)
    _check_extended_precision()
    Float64(total(BigFloat)/n)
end

# A subnormal physical RMSE can lose most of its digits before
# normalization, even when the scaled loss is ordinary. On this rare
# path divide the original errors by the fixed scale before reduction.
function _validation_rmse(T,p,d,j,rmse,scale)
    0 < rmse < floatmin(Float64) || return T(rmse)/scale
    rows = (p.initialization+1):length(d)
    e = [(Float64(p.values[j,k])-Float64(d.y[j,k]))/scale for k in rows]
    norm(e)/sqrt(length(rows))
end

function _validation_fold(spec, estimator, train, val, weighting, objective, horizon, scales,
                          limit, plans, direct_opts)
    result = try
        isnothing(direct_opts) ? fit(spec, train, estimator; weighting) :
            _fit_direct(spec,train,estimator,direct_opts,weighting)
    catch err
        # Only a declared lack of support in the data counts as a failed fold.
        err isa EstimationError || rethrow()
        return (; train_ids=[d.id for d in train], validation_ids=[d.id for d in val],
                converged=false, reason=err.reason, message=err.message, warnings=Symbol[],
                trajectory_warnings=Symbol[], selected=Vector{Int}[],
                coefficients=Vector{Float64}[], scaling=nothing, scores=NamedTuple[], loss=Inf,
                stops=Symbol[], ranks=Int[], conditions=Float64[], initial_stops=Symbol[])
    end
    iterative = result isa Union{NamedTuple,Report}
    converged = !iterative || result.converged
    m = iterative || !isnothing(direct_opts) ? result.model : result
    scaling = isnothing(direct_opts) ? nothing : result.scaling
    scores = NamedTuple[]
    if converged
        for d in val
            p = if !isnothing(direct_opts)
                predict(result, d; limit)
            elseif objective === :simulation
                simulate(m, d.u; history=prefix(d, m.warmup), limit=limit)
            else
                predict(m, d; horizon=horizon, limit=limit, plan=_plan_for(plans, d.id))
            end
            by_output = metrics(p, d)
            loss = _validation_mean(length(scales);positive=any(o -> o.rmse > 0,by_output)) do T
                sum(_validation_rmse(T,p,d,j,by_output[j].rmse,scales[j])
                    for j in eachindex(scales))
            end
            push!(scores, (; id=d.id, loss, by_output, status=p.status,
                             first_invalid=p.first_invalid, failed_step=p.failed_step,
                             n=first(by_output).n, nfinite=first(by_output).nfinite,
                             mode=p.mode, evidence=p.evidence, availability=p.availability,
                             input_leads=p.input_leads, clock_tolerance=p.clock_tolerance,
                             lateness=p.lateness, warnings=p.warnings))
        end
    end
    loss = if converged
        _validation_mean(T -> sum(T(s.loss) for s in scores),length(scores);
                         positive=any(s -> s.loss > 0,scores))
    else
        Inf
    end
    selected = if !converged
        Vector{Int}[]
    elseif iterative
        [copy(result.support)]
    else
        [copy(eq.selected) for eq in m.equations]
    end
    coefficients = converged ? [copy(eq.coefficients) for eq in m.equations] : Vector{Float64}[]
    reason = iterative ? result.reason : :direct
    # A nonconverged external estimator may have no diagnostic model.
    equations = m isa Model ? m.equations : ()
    stops = _equation_stops(equations)
    ranks = Int[eq.rank for eq in equations]
    conditions = Float64[eq.condition for eq in equations]
    initial_stops = estimator isa ELS ? _equation_stops(result.initial_model.equations) : Symbol[]
    warnings = _stop_warnings(stops, initial_stops, iterative ? result.warnings : Symbol[])
    warnings = union(warnings, _rank_warnings(equations))
    return (; train_ids=[d.id for d in train], validation_ids=[d.id for d in val],
            converged, reason, message="", warnings,
            trajectory_warnings=_merged(s.warnings for s in scores),
            selected, coefficients, scaling, scores, loss, stops, ranks, conditions, initial_stops)
end

# Snapshot mutable built-in state. Keep user-supplied callables intact,
# including their identity when a basis key is shared between terms.
function _tuning_candidate(spec, est, terms=spec.terms, guard=spec.warmup)
    model = NARX(_snapshot.(terms); warmup=guard, contemporaneous=spec.contemporaneous)
    solver = est isa Union{FROLS,ELS{FROLS}} ? deepcopy(est) : est
    model, solver
end

"""
    tune(candidates, trials; split=:grouped, groups=nothing, cutoffs=nothing,
         objective=:simulation, horizon=1, warmup=nothing, scales=nothing,
         weighting=:rows, limit=Inf, plans=nothing, refit=false)

Compare an ordered sequence of `(specification, estimator)` pairs on
development data only. Pass one group label per record in record order.
For a mapping `by_id`, use `groups=[by_id[d.id] for d in trials]`.
Use consistent types and spelling for group identifiers. Floating-point
labels require numeric identifiers throughout, without boolean flags
or both signs of zero. Without `groups` every record is its own group, and
[`split_gaps`](@ref) fragments that share a source raise a warning.
Leave one group
of whole records out at a time, or set `split=:chronological` and
give the last training indices of expanding windows on one record as a
single integer or a strictly increasing one-dimensional sequence. Lag
histories restart at every split. All candidates use the same fitting and
validation masks. For one-step prediction use `objective=:prediction`. Use it also to
find a delay, with a noise term `E(1)` and [`ELS`](@ref): with a noisy sensor free simulation
often favours a wrong delay, without a warning. A small lag of a valve or sensor still
counts as delay, see the manual on delays. For
rolling prediction use `objective=:horizon` and `horizon=h`. Fold means decide
the winner. Each fold gives equal weight to records and then outputs,
dividing each output's RMSE by its fixed, prespecified scale. Provide
`scales` in output order when units differ. Named tuples of groups and
scales must match the trial IDs and output names in order. Use `weighting=:records`
to give each training record equal total weight in the regression. This
does not change validation weights or pool fragments from the same run.

`best` is the index of the first minimum or `nothing` if every candidate
failed. `chosen` is the common-warmup specification and estimator pair, not
yet fitted to all records. `refit=true` adds that one fit on all supplied
trials with the same `weighting` and stores it as `model`. The one-line
equivalent is `fit(cv.chosen[1], trials, cv.chosen[2]; cv.weighting)`, which for
[`ELS`](@ref) returns a result that holds the model. If the refit fails or
ELS does not converge, `model` is `nothing` and `refit_failure` holds the
error. All records together can need more memory than any fold. Then run the
line above with `blockrows` or `max_bytes`, as [`fit`](@ref) describes. Read
`refit_warnings` before using the model. The refit uses the records that chose
its terms, so standard errors computed from them are too small.
[`compare_direct`](@ref) shares these field names, but it names its candidates:
there `best` and `chosen` are names and the refit always runs.

Returns the fields `best`, `chosen`, `ties`, `tie_tolerance`, `history`,
`warmup`, `objective`, `horizon`, `split`, `folds`, `weighting`, `scales`,
`limit`, `model`, `refit_failure` and `refit_warnings`. `folds` holds the
training and validation indices. An entry of `history` has the fields
`candidate`, `loss`, `folds`, `frequency`, `estimator_warnings` and
`trajectory_warnings`. One of its folds has the fields `train_ids`,
`validation_ids`, `converged`, `reason`, `message`, `warnings`,
`trajectory_warnings`, `selected`, `coefficients`, `scaling`, `scores`, `loss`,
`stops`, `ranks`, `conditions` and `initial_stops`. Each of its `scores` is one record, with `by_output` as in [`metrics`](@ref).

`history` includes fold-level fits, scores and frequency
of selection by dictionary index. The chosen pair and history have separate
copies of the term trees and built-in selector constraints. Keep user
callbacks and any external estimator state fixed during tuning and refit.
No held-out test data belong in this call.

The printed result is long, since it keeps every fold. For one line per
candidate use
```julia
[(i, round(h.loss; sigdigits=3), h.estimator_warnings) for (i, h) in enumerate(cv.history)]
```

The selected loss is optimistic, because the winner is picked for its low
loss on these records. Report the error on records not used for selection.
On pure noise, 4 runs of 24 samples and 60 candidates, the best showed a loss
about 6% below its error on fresh records. A single candidate showed no such
gap. With 240 samples per run it was 0.4%.

Evidence: **synthetic evidence**. Pure noise only, from `benchmarks/selection_optimism.jl`.

Check `ties` before interpreting the winner. It lists every candidate whose loss
exceeds the best one by at most `tie_tolerance`. With machine precision `ε` of
the data (Float64 for standardized fits), this is `sqrt(ε)` times the best
loss plus `64ε` times the largest
scored target, averaged and scaled like the loss. Failed candidates never tie.
A tie is a conservative selection rule. A large offset can make the tolerance
larger than a useful signal. Inspect the actual losses in engineering units
and choose scaling before comparison. Neither a tie nor a unique winner
establishes statistical significance.

Recorded inputs are replayed by default. For the `:prediction` and `:horizon`
objectives, `plans` supplies one [`InputPlan`](@ref) per trial and scores each
candidate as a forecast. Every entry in `scores` states its `mode`,
`availability`, `evidence`, `input_leads` and `warnings`. In a fold, `warnings`
come from the estimator and `trajectory_warnings` from the evaluation.
Fold `stops`, `ranks` and `conditions` describe the returned equations in
output order, or are empty if no model was returned. For ELS, `initial_stops`
also records the deterministic initialization. A retained FROLS support
after a numerical stop adds `:numerical_failure` to the fold's `warnings`
and the candidate's `estimator_warnings`. The warning leaves scoring intact.

A fold whose data cannot support the estimator is kept with its `reason`,
`message` and infinite loss. Invalid specifications still raise an error.
"""
function tune(candidates, trials; refit::Bool=false, kwargs...)
    _check_keywords(:tune, (:split,:groups,:cutoffs,:objective,:horizon,:warmup,:scales,:weighting,:limit,:plans,:refit),
        kwargs, "Options of an estimator go to it, as in (spec, LeastSquares(ridge=0.1)). To standardize inside each fold use compare_direct.")
    # A one-shot iterator of records must survive until the refit.
    records = refit ? _records(trials) : trials
    cv = _tune(candidates, records, nothing; kwargs...)
    model, refit_failure, refit_warnings = refit && !isnothing(cv.chosen) ?
        _refit_chosen(cv, records) : (nothing, nothing, Symbol[])
    Report(:tune, (; cv..., model, refit_failure, refit_warnings))
end

# Report a failed refit as compare_direct does. The folds stay readable. The
# design of all records can exceed the memory limit even if every fold fits.
# Any other error is one of the estimator and must reach the user.
_refit_failure(err) = err isa Union{EstimationError,OutOfMemoryError} ||
    err isa ArgumentError && occursin("max_bytes", err.msg)
function _refit_chosen(cv, records)
    spec, estimator = cv.chosen
    result = try
        fit(spec, records, estimator; cv.weighting)
    catch err
        _refit_failure(err) || rethrow()
        return nothing, err, Symbol[]
    end
    iterative = result isa Union{NamedTuple,Report}
    iterative && !result.converged && return nothing,
        EstimationError(result.reason, "the refit on all records did not converge"), result.warnings
    m = iterative ? result.model : result
    initial = estimator isa ELS ? _equation_stops(result.initial_model.equations) : Symbol[]
    warnings = _stop_warnings(_equation_stops(m.equations), initial, iterative ? result.warnings : Symbol[])
    m, nothing, union(warnings, _rank_warnings(m.equations))
end

function _tune(candidates, trials, direct_opts; split::Symbol=:grouped, groups=nothing, cutoffs=nothing,
              objective::Symbol=:simulation, horizon::Integer=1, warmup=nothing,
              scales=nothing, weighting::Symbol=:rows, limit::Real=Inf, plans=nothing)
    records = _records(trials)
    isempty(records) && throw(ArgumentError("provide development data"))
    ordered = candidates isa NamedTuple ? values(candidates) : candidates
    options = collect(_fold_sequence(ordered,"candidate pairs"))
    isempty(options) && throw(ArgumentError("at least one candidate required"))
    all(c -> c isa Tuple && length(c) == 2 && first(c) isa NARX &&
             applicable(fit,first(c),records,last(c)), options) ||
        throw(ArgumentError("give (specification, estimator) tuples, for example (spec, LeastSquares())"))
    objective in (:simulation, :prediction, :horizon) || throw(ArgumentError("invalid objective"))
    shortest = minimum(length,records)
    !(horizon isa Bool) && 1 <= horizon <= shortest && (objective === :horizon || horizon == 1) ||
        throw(ArgumentError("use a positive rolling horizon with :horizon only"))
    horizon = Int(horizon)
    _check_prediction_limit(limit)
    table = _plan_table(plans)
    isnothing(table) || objective !== :simulation ||
        throw(ArgumentError("input plans apply to the :prediction and :horizon objectives"))
    d0 = first(records)
    ny = size(d0.y, 1)
    all(d -> d.Ts == d0.Ts && d.ynames == d0.ynames && d.unames == d0.unames &&
             d.yunits == d0.yunits && d.uunits == d0.uunits &&
             d.availability == d0.availability, records) ||
        throw(ArgumentError("records must have the same sampling period and channel metadata"))
    allunique([d.id for d in records]) || throw(ArgumentError("duplicate trial ID"))
    scale = _validation_scales(d0,scales)
    folds = _fold_indices(records, split, groups, cutoffs)
    multiplicity = isnothing(direct_opts) ? nothing : direct_opts.fold_counts
    mass = isnothing(multiplicity) ? length(folds) : sum(multiplicity)
    resolved = [_resolve(c[1], d0) for c in options]
    required = maximum(last, resolved)
    guard = isnothing(warmup) ? required : warmup
    guard isa Integer && !(guard isa Bool) && required <= guard ||
        throw(ArgumentError("warmup must be at least $required, the largest lag of the candidates"))
    guard <= shortest-horizon ||
        throw(ArgumentError("a warm-up of $guard must leave a target in every trial" * _short_hint(records,guard+horizon)))
    guard = Int(guard)
    configs = [_tuning_candidate(spec, est, terms, guard)
               for ((spec, est), (terms, _)) in zip(options, resolved)]
    runs = [NamedTuple[] for _ in configs]
    first_target = guard + (objective === :horizon ? horizon : 1)
    # Standardization and the return to physical units both use Float64.
    standardized = !isnothing(direct_opts) && direct_opts.preprocess === :standardize
    unit = standardized ? eps(Float64) : eps(mapreduce(d -> eltype(d.y), promote_type, records))
    roundoff = 0.0
    for (fold_index,f) in enumerate(folds)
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
            throw(ArgumentError("training or validation segment too short for the common mask" *
                                _orientation_hint(records)))
        # Average the largest scored target exactly as the loss averages errors.
        copies = isnothing(multiplicity) ? 1 : multiplicity[fold_index]
        roundoff += _validation_mean(ny * length(val) * mass) do T
            T(64unit) * copies * sum(T(maximum(abs, @view(d.y[j,first_target:end]))) / scale[j]
                                    for d in val for j in 1:ny)
        end
        for (i, (spec, est)) in enumerate(configs)
            push!(runs[i], _validation_fold(spec, est, train, val, weighting,
                                            objective, horizon, scale, limit, fold_plans, direct_opts))
        end
    end
    history = map(eachindex(configs)) do i
        loss = _validation_mean(mass;positive=any(f -> f.loss > 0,runs[i])) do T
            isnothing(multiplicity) ? sum(T(f.loss) for f in runs[i]) :
                sum(m*T(f.loss) for (m,f) in zip(multiplicity,runs[i]))
        end
        frequency = _selection_frequency(runs[i], first(resolved[i]))
        (; candidate=configs[i], loss, folds=runs[i], frequency,
           estimator_warnings=_merged(f.warnings for f in runs[i]),
           trajectory_warnings=_merged(f.trajectory_warnings for f in runs[i]))
    end
    best_loss, idx = findmin([h.loss for h in history])
    best = isfinite(best_loss) ? idx : nothing
    chosen = isnothing(best) ? nothing : _tuning_candidate(configs[best]...)
    # Loss gaps this small can come from rounding at the precision of the data.
    # The second term covers fits that are exact up to rounding of the targets.
    tie_tolerance = isnothing(best) ? NaN : sqrt(unit)*best_loss + roundoff
    ties = [i for (i, h) in enumerate(history) if isfinite(h.loss) && h.loss - best_loss <= tie_tolerance]
    return (; best, chosen, ties, tie_tolerance, history, warmup=guard, objective, horizon,
            split, folds, weighting, scales=scale, limit)
end
