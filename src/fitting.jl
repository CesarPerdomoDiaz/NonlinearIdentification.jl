"""
    EstimationError(reason, message)

The data cannot support an otherwise valid estimation request. `reason` is one of

- `:forced_term`: a term forced into [`FROLS`](@ref) is zero or linearly dependent
- `:undefined_term`: a term is nonfinite or outside its domain for some sample
- `:overflow`: the signals are too large for the working precision
- `:underflow`: a required nonzero quantity falls below the working range
- `:unsupported`: unresolved least-squares direction, residual or HAC score
- `:unidentified`: insufficient rank for instrumental-variable estimation
- `:weak_instruments`: the measured alignment fails the requested threshold

[`tune`](@ref) records such a fold as failed and continues with the other
candidates.
"""
struct EstimationError <: Exception
    reason::Symbol
    message::String
end
Base.showerror(io::IO, e::EstimationError) =
    print(io, "EstimationError (", e.reason, "): ", e.message)

# The wider arithmetic used on rare paths respects the caller's settings.
# Changing the process precision inside the library can race other tasks
# on supported Julia versions. Never silently narrow a Float64 problem.
function _check_extended_precision()
    precision(BigFloat) >= 128 && rounding(BigFloat) == RoundNearest ||
        throw(ArgumentError("this calculation requires at least 128 bits of BigFloat precision and round-to-nearest"))
    return nothing
end

"""
    LeastSquares(; ridge=0.0, penalize_intercept=false, method=:auto)

Estimate all terms by least squares.

# Keywords
- `ridge` adds this number times the sum of the squared coefficients to the loss. It calms fits with similar terms. It depends on the
  units, so bring the channels to similar size first. The constant is left out unless `penalize_intercept=true`.
- `method=:auto` uses a QR factorization and switches to a singular value decomposition if the terms are nearly dependent. `:qr` switches
  only if they are dependent, `:svd` always uses the decomposition.

Terms count as dependent on columns of equal length, so units do not matter. Then the coefficients are one choice among many, and the
model warns with `:rank_deficient`.

With a ridge such a fit can be far from the best one if nearly equal sensors have units very different from the other channels. Subtract the
level from each channel and divide by its spread, or keep one of the sensors.
"""
struct LeastSquares
    ridge::Float64
    penalize_intercept::Bool
    method::Symbol
    function LeastSquares(; ridge = 0.0, penalize_intercept = false, method = :auto)
        ridge isa Real && !(ridge isa Bool) && isfinite(Float64(ridge)) && ridge >= 0 &&
            (iszero(ridge) || Float64(ridge) > 0) || throw(ArgumentError("invalid ridge penalty"))
        method in (:qr, :svd, :auto) || throw(ArgumentError("unknown least squares method"))
        return new(ridge, penalize_intercept, method)
    end
end

"""
    FROLS(; max_terms=8, forced=Int[], forbidden=Int[], min_err=0.0)

Select terms one after another (forward regression orthogonal least squares). Each step adds the candidate that reduces the remaining error most and
fits all chosen terms again. [`selectionpath`](@ref) shows the steps.

# Keywords
- `max_terms` is the largest number of terms, with the forced ones.
- `min_err` ends the search when the best remaining term explains no more than this share of the output. The share refers to the output with its level, so
  subtract a high level first.
- `forced` and `forbidden` hold positions in the list of candidates. `forced=3` is the third candidate, not three terms. Forced terms enter first.

The reason for the end is in `model.equations[1].stop`: `:budget`, `:threshold` (nothing left above `min_err`), `:exact`, `:exhausted` (only copies of the chosen terms are left) or
`:numerical_failure` (the remaining terms are too close to the chosen ones). The chosen terms are valid in every case. For equal gains the earlier candidate wins.
"""
struct FROLS
    max_terms::Int
    forced::Vector{Int}
    forbidden::Vector{Int}
    min_err::Float64
    function FROLS(; max_terms = 8, forced = Int[], forbidden = Int[], min_err = 0.0)
        forced = _index_vector(_ordered_indices(forced))
        forbidden = _index_vector(_ordered_indices(forbidden))
        max_terms isa Integer && !(max_terms isa Bool) && max_terms >= length(forced) || throw(ArgumentError("invalid term budget"))
        min_err isa Real && !(min_err isa Bool) && 0 <= min_err <= 1 || throw(ArgumentError("ERR threshold must lie in [0,1]"))
        allunique(vcat(forced, forbidden)) || throw(ArgumentError("repeated or conflicting indices"))
        return new(max_terms, forced, forbidden, min_err)
    end
end
struct Equation{T}
    terms::Vector{Term}
    coefficients::Vector{T}
    selected::Vector{Int}
    rank::Int
    condition::Float64
    stop::Symbol
    path::Vector{NamedTuple}
    # Ranks that rounding of the stored regressors could produce, and any of
    # :rank_deficient, :rank_ambiguous, :ill_conditioned and :variation_ignored.
    rank_range::UnitRange{Int}
    warnings::Vector{Symbol}
end
_default_warnings(terms, rank) = 0 <= rank < length(terms) ? [:rank_deficient] : Symbol[]
Equation(
    terms, b::Vector{T}, selected, rank, condition, stop, path, range = rank:rank,
    warnings = _default_warnings(terms, rank)
) where {T} =
    Equation{T}(terms, b, selected, rank, condition, stop, path, range, warnings)

"""
    Model

A fitted equation for each output. Print it to read it, and use [`predict`](@ref), [`simulate`](@ref) and [`forecast`](@ref) to work with it. You get one from [`fit`](@ref), [`load_model`](@ref) or, for
known coefficients, `Model(spec, records, coefficients)`.

- `equations`: one for each output, with its `terms`, `coefficients`, `warnings` and the reason `stop` for which a selection ended. `selected` has the positions of the terms in the list of candidates, `path` the steps of
  the selection, and `rank`, `rank_range` and `condition` describe how well the data separate the terms. `rank` is -1 for given or refined coefficients.
- `warmup`: how many earlier samples the equation needs. `Ts`: the time between samples in seconds.
- `ynames`, `unames`, `yunits`, `uunits`, `availability` and `contemporaneous`: the channels.

Read the warnings before you interpret a coefficient, see [Warnings and what to do](@ref).
"""
struct Model{T}
    equations::Vector{Equation{T}}
    warmup::Int
    Ts::Float64
    ynames::Vector{String}
    unames::Vector{String}
    yunits::Vector{String}
    uunits::Vector{String}
    availability::Vector{Symbol}
    contemporaneous::Vector{Int}
end

_model(s, d, eqs, w) = Model(
    eqs, w, d.Ts, copy(d.ynames), copy(d.unames), copy(d.yunits),
    copy(d.uunits), copy(d.availability), copy(s.contemporaneous)
)

# Neighbouring lags of a smooth signal get large coefficients of opposite
# sign. Their products cancel, so a plain sum loses digits that the stored
# coefficients still carry, and the loss depends on the order of the terms.
# Dot2 of Ogita, Rump & Oishi (SIAM J. Sci. Comput. 26, 2005) acts as if the
# sum were formed in twice the precision of Float64 and rounded once. Float32
# models use it too: their products can differ by more digits than Float64 has.
@inline function _evaleq(eq::Equation{T}, y, u, e, k) where {T}
    s = c = 0.0
    @inbounds for i in eachindex(eq.coefficients, eq.terms)
        a, x = Float64(eq.coefficients[i]), Float64(_evalterm(eq.terms[i], y, u, e, k))
        prod = a * x
        t = s + prod
        v = t - s
        c += (s - (t - v)) + (prod - v) + fma(a, x, -prod)
        s = t
    end
    # An overflowed sum becomes NaN here, which ends the trajectory.
    return convert(promote_type(T, eltype(y)), s + c)
end

"""
    equation(model; sigdigits=nothing)

The equation as text with all digits, one line for each output. **Copy coefficients from here and not from the printed model**, which shows four digits. That is enough to read an equation, but
terms that nearly cancel need more to calculate with it. `sigdigits=3` rounds here too.

A [`DirectModel`](@ref) that was fitted with `preprocess=:standardize` has coefficients for standardized channels. Its text begins with the mean and spread of each channel. To read a law in physical units, fit with
`preprocess=:none`.
"""
function equation(m::Model; sigdigits = nothing)
    lines = String[]
    for (j, q) in enumerate(m.equations)
        stochastic = any(_noise, q.terms)
        yn, un = m.ynames, m.unames
        if stochastic && ("e1" in yn || "e1" in un)
            yn, un = repr.(yn), repr.(un)
        end
        io = IOBuffer()
        print(io, yn[j], "[k] = ")
        isempty(q.terms) && print(io, "0")
        for (i, (c, t)) in enumerate(zip(q.coefficients, q.terms))
            print(io, i == 1 ? (signbit(c) ? "-" : "") : (signbit(c) ? " - " : " + "), _shown(abs(c), sigdigits))
            t.kind == :one || print(io, " * ", _format(t, yn, un))
        end
        stochastic && print(io, " + e1[k]")
        push!(lines, String(take!(io)))
    end
    return join(lines, "\n")
end
_shown(x, sigdigits) = isnothing(sigdigits) ? x : round.(x; sigdigits)
function Base.show(io::IO, m::Model)
    any(_is_zunit, m.yunits) && println(io, "In standardized channels, z = (x - center) / scale")
    print(io, equation(m))
    for (name, eq) in zip(m.ynames, m.equations)
        isempty(eq.warnings) && continue
        r, p = eq.rank_range, length(eq.terms)
        # Selection marks a rejected candidate. The kept terms have one rank.
        note = eq.rank < 0 ? "" :
            length(r) > 1 ? " (rank $(first(r)) to $(last(r)) of $p)" :
            eq.rank < p ? " (rank $(eq.rank) of $p)" :
            :rank_ambiguous in eq.warnings ? " (a rejected candidate was within rounding of dependence)" : ""
        print(io, "\n  ", name, " warnings: ", join(eq.warnings, ", "), note)
    end
    return
end

"""
    selectionpath(model, output=1)

The steps in which [`FROLS`](@ref) chose the terms of one output, one row each, with the fields `term`,
`index`, `err`, `rss`, `coefficients`, `forced`, `rank`, `condition`, `pivot` and `reduction`. A row describes
the equation after its step. `index` is the position of the added term in the dictionary, `err` the share
of the output energy that it explains (error reduction ratio), `rss` the remaining sum of squares and
`reduction` its decrease. `forced` marks a term that you required, and `pivot` repeats `index`. There are no
rows for [`LeastSquares`](@ref) fits and for models with given coefficients.
"""
function selectionpath(m::Model, output = 1)
    eq = m.equations[output]
    names = Dict(zip(eq.selected, (_format(t, m.ynames, m.unames) for t in eq.terms)))
    rows = NamedTuple[
        (;
            term = get(names, s.index, ""), s.index, s.err, s.rss, coefficients = copy(s.coefficients),
            s.forced, s.rank, s.condition, s.pivot, s.reduction,
        ) for s in eq.path
    ]
    return Table(:selection, isempty(rows) ? rows : identity.(rows))
end

_copyterm(t) = Term(t.kind, t.channel, t.lag, t.key, t.f, Term[_copyterm(a) for a in t.args])
_snapshot(terms) = Term[_copyterm(t) for t in terms]
function _manual(terms, coeffs, T)
    length(terms) == length(coeffs) || throw(DimensionMismatch("one coefficient per term required"))
    b = Vector{T}(coeffs)
    all(isfinite, b) || throw(ArgumentError("coefficients must be finite"))
    if eltype(coeffs) !== T && any(iszero(v) && !iszero(x) for (v, x) in zip(b, coeffs))
        throw(ArgumentError("coefficient underflows $T, rescale or use a wider numeric type"))
    end
    return Equation(_snapshot(terms), b, collect(eachindex(b)), -1, NaN, :specified, NamedTuple[])
end
"""
    Model(spec, records, coefficients)

A model whose coefficients you already know. The records supply only the
channel layout, sample period and numeric type. Pass one coefficient vector
per output, or a single vector for one output. Named tuples must match
output names and order.

```jldoctest
julia> d = Experiment([0.0, 1.0, 1.5], [1.0, 1.0, 0.0], 0.1);

julia> Model(NARX([Y(1), U(1)]), d, [0.5, 1.0])
Model with 2 terms, sampled every 0.1 s (coefficients rounded)
  y1[k] = 0.5 * y1[k-1] + 1.0 * u1[k-1]
```
"""
function Model(spec::NARX, records, coeffs)
    ds = _records(records)
    T = mapreduce(d -> eltype(d.y), promote_type, ds)
    ordered = _fold_sequence(coeffs, "coefficient vectors", first(ds).ynames)
    return _specified(spec, first(ds), ordered, T)
end
function _specified(spec::NARX, d, coeffs, ::Type{T}) where {T}
    lists, w = _resolve(spec, d)
    b = coeffs isa AbstractVector{<:Real} ? [coeffs] : coeffs
    length(lists) == length(b) || throw(DimensionMismatch("supply coefficients for each equation"))
    eqs = Equation{T}[_manual(ts, v, T) for (ts, v) in zip(lists, b)]
    return _model(spec, d, eqs, w)
end
function with_parameters(m::Model, coefs, ::Type{T}) where {T}
    length(m.equations) == length(coefs) || throw(DimensionMismatch("equation count"))
    updated = Equation{T}[]
    for (old, values) in zip(m.equations, coefs)
        q = _manual(old.terms, values, T)
        # Keep the original selection history. No design diagnostics were
        # computed for the new parameters, objective or records.
        push!(
            updated, Equation(
                q.terms, q.coefficients, copy(old.selected), q.rank, q.condition,
                :refined, deepcopy(old.path)
            )
        )
    end
    # Use the same detached layout snapshot as a fresh fit.
    return _model(m, m, updated, m.warmup)
end


# Construct rows only after resetting all signal references at each boundary.
function _matrix(
        ts, ds, w, output; weighting = :rows, errors = nothing, blockrows = 0, max_bytes = 512 * 1024^2,
        ranges = nothing, powers = nothing, ls = nothing, columns = nothing
    )
    weighting isa _RecordWeighting || weighting in (:records, :rows) ||
        throw(ArgumentError("weighting must be :rows or :records"))
    all(d -> length(d) > w, ds) || throw(ArgumentError("a record is too short for the requested warm-up" * _short_hint(ds, w + 1)))
    isnothing(errors) && any(_noise, ts) && throw(
        ArgumentError(
            "noise terms such as E(1) can only be fitted by ELS, as in fit(spec, data, ELS()) or fit(spec, data, ELS(selector=FROLS(max_terms=8)))"
        )
    )
    # Keep the original lag and model checks. A forbidden column must not
    # rotate a small response into a large one before rounding the QR factor.
    if !isnothing(columns) && length(columns) != length(ts)
        ts = ts[columns]
    end
    blockrows isa Integer && blockrows >= 0 || throw(ArgumentError("negative block size"))
    T = mapreduce(d -> eltype(d.y), promote_type, ds)
    n = sum(length(d) - w for d in ds)
    p = length(ts) + 1
    # Blocked mode preserves the entire [X y] inner product by stacking triangular factors.
    blocked = 0 < blockrows < n
    capacity = blocked ? min(n, Base.Checked.checked_add(blockrows, p)) : n
    required = big(capacity) * p * sizeof(T)
    required <= max_bytes || throw(ArgumentError("design needs $required bytes, reduce lags, raise max_bytes or, except for ELS, set blockrows"))
    A = Matrix{T}(undef, capacity, p)
    wide = ls isa Union{LeastSquares, FROLS} && T === Float32 && n > capacity ? _wide_carry(p) : nothing
    rows = _buildmatrix!(A, ts, ds, w, output, weighting, errors, ranges, nothing, powers, wide)
    # Repeated Float32 QR can give identical columns a spurious direction.
    # FROLS selects on the final Float32 snapshot, with its usual cutoffs.
    ls isa FROLS && (wide = nothing)
    if !isnothing(wide) && _penalized(ts, ls)
        # Ridge does not use a residual replay. Keep the compact augmented
        # factor wide through the solve, then narrow the answer just once.
        A = _wide_factor!(wide)
        wide = nothing
    elseif !isnothing(wide) && ls.method === :svd
        wide = nothing
    end
    X, y = @view(A[1:rows, 1:(p - 1)]), @view(A[1:rows, p])
    # Only the fit caller supplies a solver and consumes the QR carry.
    return isnothing(ls) ? (X, y) : (X, y, wide)
end
function _buildmatrix!(A, args...)
    return try
        _fillmatrix!(A, args...)
    catch err
        # The same failure during prediction counts as a diverged path.
        err isa Union{DomainError, OverflowError, DivideError} || rethrow()
        throw(EstimationError(:undefined_term, sprint(showerror, err)))
    end
end
function _fillmatrix!(
        A::Matrix{T}, ts, ds, w, output, weighting, errors, ranges = nothing,
        transform = nothing, powers = nothing, wide = nothing
    ) where {T}
    capacity, p = size(A)
    # Specialize once per record type. Mixed Float32/Float64 records
    # otherwise box the scalar term calculations on every replayed row.
    function fill_record!(d, e, row, carry)
        # Promote before evaluating products and callbacks. Widening an
        # already rounded (or overflowing) regressor cannot recover it.
        y = _probe_signal(T, d.y)
        u = _probe_signal(T, d.u)
        sx, sy = _record_scales(T, length(d) - w, weighting)
        for k in (w + 1):length(d)
            if row == capacity
                if isnothing(wide)
                    isnothing(powers) || _balance_block!(A, row, carry, powers)
                    R = qr!(A).R
                    all(isfinite, R) || throw(EstimationError(:overflow, "nonfinite block QR, rescale channels"))
                    A[1:p, :] .= R
                else
                    _compress_ls32!(A, row, carry, powers, wide)
                end
                row = carry = p
            end
            row += 1
            for j in eachindex(ts)
                x = _evalterm(ts[j], y, u, e, k)
                isfinite(x) || throw(EstimationError(:undefined_term, "nonfinite regressor $j at $(d.id), sample $k"))
                wj = _column_weight(weighting, sx, j)
                v = wj * x
                if weighting !== :rows && _lost_weight(x, wj, v)
                    sx = _lift_weights!(A, carry, row, j, weighting, sx, powers, ranges, transform)
                    v = _column_weight(weighting, sx, j) * x
                end
                isfinite(v) || _weight_loss()
                A[row, j] = v
                if !isnothing(ranges)
                    lo, hi = ranges[j]
                    value = Float64(isnothing(output) ? x : A[row, j])
                    ranges[j] = (min(lo, value), max(hi, value))
                end
            end
            # A design-only diagnostic must not fail because the unused
            # response norm in [X y] overflows during block compression.
            t = isnothing(output) ? zero(T) : y[output, k]
            isfinite(t) || throw(EstimationError(:overflow, "nonfinite response at $(d.id), sample $k"))
            z = sy * t
            if weighting !== :rows && _lost_weight(t, sy, z)
                sy = _lift_weights!(A, carry, row, p, weighting, sy, powers, ranges, transform)
                z = sy * t
            end
            isfinite(z) || _weight_loss()
            A[row, p] = z
            isnothing(transform) || transform(A, row)
            transform isa _ResidualScore && (row = 0) # stream into a single scratch row
        end
        return row, carry
    end
    row = carry = 0
    for (i, d) in enumerate(ds)
        e = isnothing(errors) ? nothing : errors[i]
        row, carry = fill_record!(d, e, row, carry)
    end
    if carry > 0 && !isnothing(wide)
        _compress_ls32!(A, row, carry, powers, wide)
        return p
    end
    carry > 0 && !isnothing(powers) && _balance_block!(A, row, carry, powers)
    return row
end

"""
    designmatrix(spec, records; output=1, weighting=:rows, max_bytes=512*1024^2)

Return the regression problem for one output with the fields `X`, `y`,
`terms`, `rows` and `warmup`. `X` and `y`
hold the weighted design and response, `terms` the regressor of each column,
`rows` the record `id` and sample `k` of each row, and `warmup` the number of
initial samples excluded from every record.
"""
function designmatrix(spec::NARX, records; output = 1, weighting = :rows, max_bytes = 512 * 1024^2)
    ds = _records(records)
    lists, w = _resolve(spec, first(ds))
    ts = lists[output]
    X, y = _matrix(ts, ds, w, output; weighting, max_bytes)
    rows = [(id = d.id, k = k) for d in ds for k in (w + 1):length(d)]
    return (; X, y, terms = _snapshot(ts), rows, warmup = w)
end

# Scale each entire operand, never individual columns. A common binary
# shift preserves the physical minimum-norm convention and rank cutoff.
# Keep ordinary inputs on their original arithmetic path.
function _ls_operand(A)
    peak = maximum(abs, A)
    T = eltype(A)
    isfinite(peak) || throw(EstimationError(:overflow, "nonfinite least-squares operand"))
    if iszero(peak) || sqrt(floatmin(T)) <= peak <= sqrt(floatmax(T))
        return A, 0
    end
    e = exponent(peak)
    scaled = ldexp.(A, -e)
    # Rounding to a nonzero subnormal can be just as destructive as
    # flushing an entry to zero. Require a reversible shift.
    if e > 0
        for i in eachindex(A, scaled)
            ldexp(scaled[i], e) == A[i] || throw(
                EstimationError(
                    :underflow,
                    "least-squares operand spans too many exponents, rescale channels"
                )
            )
        end
    end
    return scaled, e
end

function _ls_restore(value, shift)
    b = ldexp(value, shift)
    !iszero(value) && iszero(b) &&
        throw(EstimationError(:underflow, "coefficient below working precision, rescale channels"))
    return b
end

# Project the compensated residual in column order. r and lo are a
# small panel borrowed from the now-unused augmented response buffer.
function _ridge_score32!(g, X, y, b, r, lo)
    fill!(g, 0)
    @inbounds for start in 0:length(r):(length(y) - 1)
        m = min(length(y) - start, length(r))
        @simd for i in 1:m
            r[i] = y[start + i]
            lo[i] = 0
        end
        for j in eachindex(b)
            a = -b[j]
            @simd for i in 1:m
                x = Float64(X[start + i, j])
                prod = x * a
                t = r[i] + prod
                v = t - r[i]
                lo[i] += (r[i] - (t - v)) + (prod - v) + fma(x, a, -prod)
                r[i] = t
            end
        end
        for j in eachindex(g)
            s = 0.0
            @simd for i in 1:m
                s += Float64(X[start + i, j]) * (r[i] + lo[i])
            end
            g[j] += s
        end
    end
    return nothing
end

# A solution gets one correction from the residual of the original rows. It changes a coefficient far below the others by more
# than its own size if the first solution had none of its digits, and how many it had depends on the processor.
# So go on while a coefficient still moves by more than 1.5e-5 of itself. What is left then is far smaller, and data with ordinary noise
# seldom need a second pass.
const _LS_PASSES = 10
_ls_settled(step, b) = all(j -> abs(step[j]) <= ldexp(abs(b[j]), -16), eachindex(b))

# Strong, unshifted dense Float32 ridge QR. A,z are private augmented
# copies. Refine in physical units against X,y. A second correction
# matters when a large offset amplifies the first step's factor error.
function _ridge_qr32!(A, z, X, y, penalty, lambda)
    p = length(penalty)
    G = qr!(A, ColumnNorm())
    b = Float64.(_full_solve!(G, z))
    R = UpperTriangular(view(G.factors, 1:p, 1:p))
    perm = G.p
    g, step = similar(b), similar(b)
    # Each pair of Float64 scratch entries uses four Float32 slots.
    # Restrict the panel for cache locality and allow odd lengths.
    m = min(512, length(z) ÷ 4)
    r = reinterpret(Float64, view(z, 1:2m))
    lo = reinterpret(Float64, view(z, (2m + 1):4m))
    for pass in 1:_LS_PASSES
        _ridge_score32!(g, X, y, b, r, lo)
        # A[:,perm] = Q*R. Subtract the penalty in physical coordinates
        # and solve R'R in the pivoted order without forming a Gramian.
        for j in eachindex(step)
            k = perm[j]
            step[j] = iszero(penalty[k]) ? g[k] : fma(-lambda, b[k], g[k])
        end
        ldiv!(transpose(R), step)
        ldiv!(R, step)
        for j in eachindex(step)
            b[perm[j]] += step[j]
        end
        pass > 1 && all(j -> abs(step[j]) <= eps(Float32) / 8 * abs(b[perm[j]]), eachindex(step)) && break
    end
    return Float32.(b)
end

# Solve with a pivoted QR whose rank is already decided. The library's own
# solve truncates R again, and columns in different units make R graded.
function _full_solve!(G, z)
    p = size(G, 2)
    lmul!(G.Q', z)
    ldiv!(UpperTriangular(view(G.factors, 1:p, 1:p)), view(z, 1:p))
    b = z[1:p]
    b[G.p] = z[1:p]
    return b
end

# Appending penalty rows can turn the unpenalized column into a numerical
# null direction. A huge penalty can also hide the entire data block from
# the augmented SVD. Detect this before forming the augmented system.
function _ridge_imbalance(X, penalty, weight)
    guard = sqrt(eps(eltype(X)))
    for j in axes(X, 2)
        peak = maximum(abs, view(X, :, j))
        0 < peak < guard * weight && return true
    end
    free = findfirst(iszero, penalty)
    isnothing(free) && return false
    return maximum(abs, view(X, :, free)) < guard * maximum(abs, X)
end

function _ridge_result(T, b)
    result = T.(b)
    all(isfinite, result) || throw(EstimationError(:overflow, "ridge coefficient overflow"))
    any(i -> !iszero(b[i]) && iszero(result[i]), eachindex(b)) &&
        throw(EstimationError(:underflow, "ridge coefficient below working precision"))
    return result
end

_penalized(ts, opt) = opt.ridge > 0 && (opt.penalize_intercept || any(t -> t.kind != :one, ts))

# Can this design be weak in *some* choice of column units? Scaling columns to
# unit length is within sqrt(p) of the best conditioning any scaling can reach
# (van der Sluis, 1969), so a design that passes here is strong in all of them.
_maybe_weak(n, p, S, spacing) = p > 1 && (n < p || last(S) <= sqrt(p * spacing) * first(S))

# Binary shifts that bring every column to a length in [1,2) times the
# longest one's power of two, and finer signals above that, see `_grades`. They
# are exact, so no regressor changes.
function _column_shifts(lengths, grades = Int[])
    e = [iszero(v) ? typemin(Int) : exponent(v) for v in lengths]
    top = maximum(e)
    shifts = [k == typemin(Int) ? 0 : top - k for k in e]
    isempty(grades) || return shifts .+ grades
    return maximum(shifts) <= 1 ? nothing : shifts
end

# A column of zeros takes no part in any singular vector. The computed vectors hold
# rounding there, and the column has no length to compare it with. Next to long columns
# that rounding would look like a regressor of its own.
_clear_idle!(V, lengths) = (V[iszero.(lengths), :] .= 0; V)

# Decide the rank on columns of unit length, as design_report does. Units then
# cancel, and rounding of the stored regressors moves a singular value by at
# most u*norm(S) in any of them (Weyl). `V` and `S` describe the working design
# A = U*S*V'. The columns of V*S are graded but nearly orthogonal, so dividing
# their rows by the column lengths keeps the small singular values accurate.
# `spacing` is that of the coarsest signal in the design, relative to its size. If the signals are unlike,
# the limit applies to columns weighted by their spacing, see `_grades`. `moves` is the share of each column
# of unit length that rounding of the signals can change beyond that, see `_RecordRounding`. `extra` is for all columns alike.
function _rank_decision(V, S, lengths, spacing; rtol = length(lengths) * spacing, extra = 0.0, grades = Int[], moves = Float64[])
    p = length(lengths)
    W = _unit_columns(V, S, lengths)
    share = _last_share(V, S, lengths)
    isempty(grades) && isempty(moves) &&
        return (; _rank_decision(_graded_values(W), p, spacing; rtol, extra)..., share)
    return (; _weighted_decision(W, p, spacing, rtol, extra, grades, moves)..., share)
end
function _unit_columns(V, S, lengths)
    W = Float64.(V) .* transpose(Float64.(S))
    return W ./= [iszero(v) ? 1.0 : Float64(v) for v in lengths]
end
function _weighted_decision(W, p, spacing, rtol, extra, grades, moves)
    # The largest value of the unweighted columns gives the scale of the limit.
    size_, total = first(svdvals(W)), norm(W)
    iszero(size_) && return _rank_decision(Float64[], p, spacing)
    B = isempty(grades) ? W : ldexp.(W, grades)
    F = _refinement!(() -> copy(B), copy(B); left = true)
    tau = rtol * size_
    doubt = spacing / 2 * total * (1 + rtol) + 4p * spacing * tau + extra
    inner = _possible_ranks(F.values, tau, doubt)
    range = isempty(moves) ? inner :
        _moved_ranks(F.values, F.left, isempty(grades) ? moves : ldexp.(moves, grades), tau, doubt)
    weakest = length(F.values) < p ? 0.0 : last(F.values)
    volume = iszero(weakest) ? -Inf : sum(log, F.values) - log(2) * sum(grades)
    return (;
        rank = count(>(tau), F.values), range, ratio = weakest / size_, volume, share = NaN, inner, rtol = tau / first(F.values),
        plain = isempty(grades) ? weakest / size_ : length(F.values) < p ? 0.0 : last(_graded_values(copy(W))) / size_,
    )
end
# Size of the coefficients that form the last column from the others, all of unit length. They are
# in the last column of the inverse Gram matrix. A singular value of zero counts as a very small one.
function _last_share(V, S, lengths)
    least = eps()^4 * Float64(first(S))
    M = Float64.(lengths) .* Float64.(V) ./ transpose(max.(Float64.(S), least))
    g = M * view(M, size(M, 1), :)
    return norm(view(g, 1:(length(g) - 1))) / last(g)
end
# `ratio` is the smallest value over the largest, for signals of unlike precision that of the weighted columns, and
# `plain` that of the columns of unit length. `inner` leaves out what rounding of a removed level, or in products
# and functions, can do beyond one rounding of each entry. It can be far more than the cutoff, and a selection
# should not end for that. `level` counts it for all values alike.
_possible_ranks(S, tau, doubt) = max(1, count(>(tau + doubt), S)):count(>(tau - doubt), S)
function _rank_decision(S, p, spacing; rtol = p * spacing, extra = 0.0, level = 0.0)
    (isempty(S) || iszero(first(S))) && return (; rank = 0, range = 0:0, ratio = 0.0, volume = -Inf, share = NaN, inner = 0:0, rtol, plain = 0.0)
    tau = rtol * first(S)
    u = spacing / 2
    # Rounding of the regressors, then of the refined decomposition, which is
    # relative to each value.
    doubt = u * norm(S) * (1 + rtol) + 8p * u * tau + extra
    # The logarithm of the volume that the columns span.
    volume = length(S) < p ? -Inf : sum(log, S)
    ratio = length(S) < p ? 0.0 : last(S) / first(S)
    return (;
        rank = count(>(tau), S), range = _possible_ranks(S, tau, doubt + level), ratio, volume, share = NaN,
        inner = _possible_ranks(S, tau, doubt), rtol, plain = ratio,
    )
end

# Near underflow rounding is absolute, not relative. It moves a column of unit
# length by up to floor/length. A dense design only holds rounded products. A
# factor built row by row has rounded the column again and again, so assume the
# loss of every subnormal digit.
_stored_floor(T, n) = ceil(sqrt(n) / 2) * Float64(nextfloat(zero(T))) # half of the smallest number is zero
_factor_floor(T) = Float64(floatmin(T))
# The lengths are `lengths .* 2.0^shift`. Work with exponents, since a length below the smallest
# number would otherwise count as a column of zeros.
_underflow_doubt(lengths, floor, shift = 0) = norm(_shares(floor, lengths, shift))
# `parts` of columns of the given lengths. Rounding can exceed a column, by far if it holds nothing else. The limit
# only keeps the numbers finite.
_shares(parts, lengths, shift = 0) = _share.(parts, lengths, shift)
_share(f, v, k) = iszero(v) || iszero(f) ? 0.0 : !isfinite(f) ? 1.0e100 :
    min(1.0e100, ldexp(significand(Float64(f)) / significand(Float64(v)), exponent(f) - exponent(v) - k))

# Roundings after that of the record, the same in every column. `floors` is that near the smallest number.
function _further_doubt(floors, p, T, model_type, online_factor, weighted, grades)
    # The rotations of an online fit have rounded the regressors once more.
    extra = online_factor ? max(floors, sqrt(p) * Float64(eps(T)) / 2) : floors
    extra += _weight_doubt(p, model_type, weighted)
    # Weighted by the spacing, such a rounding is as large in a fine column as that of the coarsest signal.
    return isempty(grades) ? extra : ldexp(extra, maximum(grades))
end

_unit_volume(A) = sum(log, _graded_values(Float64.(A) ./ transpose(Float64.(norm.(eachcol(A))))))

# A design is weak if its condition exceeds the inverse square root of the spacing. Among unlike signals
# that has to hold for the coarsest one in weighted columns and for the finest one in plain ones.
function _rank_warnings(decision, p, spacing, finest = spacing)
    w = Symbol[]
    decision.rank < p && push!(w, :rank_deficient)
    length(decision.range) > 1 && push!(w, :rank_ambiguous)
    decision.rank == p > 1 && (decision.ratio < sqrt(spacing) || decision.plain < sqrt(finest)) && push!(w, :ill_conditioned)
    return w
end

# b is a least-squares solution in shifted columns and V spans the retained
# directions. Move along the null space to the solution of least norm in
# physical units. A direct truncation in physical units loses this split, and
# then the fit, once the units of the columns differ by about 1/sqrt(eps).
# The lost directions are null only up to the rank cutoff, and `V` is rounded. So
# `moved(d)`, the change of the fitted values by a step d, and rounding of the new
# coefficients have to stay below `limit`. Otherwise b itself is the answer.
#
# A hundredth of the residual raises it by at most one per cent, at any length of the record.
# Without a residual only the rounding of the coefficients is left. `left` is the norm of the
# residual if a correction pass has found it. This is a function of its own, since closures over
# variables of `_solve` would cost it its types and the first fit of a session its speed.
function _least_norm(A, rotation, z, left, b, V, shifts, lengths, spacing)
    turned(d) = isnothing(rotation) ? d : Float64.(rotation) * d
    residual = isnothing(left) ? norm(z - A * turned(Float64.(b))) : left
    limit = 0.01residual + 2spacing * sum(abs.(b) .* lengths)
    return _least_norm(b, V, shifts, lengths, spacing, d -> norm(A * turned(d)), limit)
end
function _least_norm(b, V, shifts, lengths, spacing, moved, limit)
    p, r = size(V)
    r == 0 && return zero(b)
    # A column of zeros is a null direction of its own. Mixed with the others it
    # takes any step at no cost, and the rest of the mixture spoils the fit.
    live = findall(!iszero, lengths)
    k = length(live)
    k <= r && return b
    N = zeros(p, k - r)
    N[live, :] = (qr(Float64.(V[live, :])).Q * Matrix{Float64}(I, k, k))[:, (r + 1):k]
    # An exact zero of the null space must stay zero under extreme units.
    N[abs.(N) .<= 8p * spacing] .= 0
    W = maximum(shifts) > 400 ? BigFloat : Float64
    W === BigFloat && _check_extended_precision()
    physical = _null_step(W.(b), W.(N), ldexp.(one(W), shifts))
    harmless(c) = moved(Float64.(c - b)) + spacing * Float64(norm(c .* lengths)) <= limit
    # A long step means that the physical split rests on entries of N close
    # to rounding. Its error would reach the fitted values. Use the split of
    # least norm in unit-length columns, whose step is always short.
    maximum(abs, physical - b) <= 16p * maximum(abs, b) && harmless(physical) && return eltype(b).(physical)
    unit = _null_step(Float64.(b), N, Float64.(lengths))
    return harmless(unit) ? eltype(b).(unit) : b
end
# Rows of very different size need a sorted, pivoted QR. The second pass
# recovers coefficients that the first one leaves by cancellation.
function _null_step(c, N, D)
    order = sortperm(D; rev = true)
    F = qr((D .* N)[order, :], ColumnNorm())
    for _ in 1:2
        c -= N * (F \ (D .* c)[order])
    end
    return c
end

# Minimize ||B*c-z||^2 + ||w.*c||^2, where B = U*S*V' has columns of the given lengths
# and the penalty has the entries w. Work in columns of unit length, so units only
# enter through w. A huge penalty must not blur the free column, if any. Project it off
# the others first. Units give the rows of the stacked system very different sizes.
# Householder QR with sorted rows and pivoted columns keeps the relative accuracy of
# each row (Cox and Higham, 1998).
#
# Directions beyond the decided rank are taken out of B. The columns of N span them.
# Written as c = a + N*x, with a zero on the pivots of N, only a reaches the data. The
# system solves for a, and x then follows from the penalty alone.
# The system covers the live columns only. `rtol` is the limit of the rank decision,
# which counts all columns. Both have to agree on what is lost.
function _ridge_system(S, V, lengths, decision, ex, penalty, ridge, spacing, rtol, grades = Int[])
    powers = -1 .* ex .* ones(Int, length(penalty))
    # Weights further apart than this can underflow against each other.
    extreme = !all(k -> abs(k) <= 400, powers) || maximum(powers) - minimum(powers) > 40
    extreme && _check_extended_precision()
    return _ridge_system(extreme ? BigFloat : Float64, S, V, lengths, decision, powers, penalty, ridge, spacing, rtol, grades)
end
function _ridge_system(::Type{W}, S, V, lengths, decision, powers, penalty, ridge, spacing, rtol, grades) where {W}
    p = length(penalty)
    lengths = Float64.(lengths)
    w = [iszero(v) ? zero(W) : ldexp(sqrt(W(ridge)), k) / l for (v, k, l) in zip(penalty, powers, lengths)]
    B = Float64.(S) .* transpose(Float64.(V)) ./ transpose(lengths)
    F = _svd(transpose(B); full = true)
    values = [F.S;zeros(p - length(F.S))]
    # A direction of doubtful rank does no harm once the penalty outweighs it. What rounding of a level or in a product
    # could do changes the warnings, not the gains, so `inner` decides.
    kept = count(1:p) do i
        i <= decision.rank || (i <= last(decision.inner) && values[i] < norm(w .* view(F.U, :, i)))
    end
    N, G, rows, pivots, ratio, plain = zeros(W, p, 0), nothing, Int[], Int[], 1.0, 1.0
    null = zeros(p, 0)
    base = w
    if kept < p
        # A penalty below the rounding of the data cannot choose between solutions.
        # Left alone it would ask for huge coefficients that cancel in exact arithmetic only.
        base = [iszero(v) ? v : max(v, W(spacing) / 2) for v in w]
        # Accept what the rank decision calls dependent, never a direction it kept. Two sensors
        # alone have a slightly larger singular value than the whole design. Without the
        # margin a pair at the limit is missed, and unrelated columns take part.
        cut = min(max(rtol * first(values), 1.1 * values[kept + 1]), kept == 0 ? Inf : prevfloat(values[kept]))
        null = _light_null(B, base, p - kept, max(cut, values[kept + 1]))
        N = null
        B -= (B * N) * transpose(N)
        pivots = qr(Matrix(transpose(base .* N)), ColumnNorm()).p[1:(p - kept)]
        N = W.(N) / W.(N[pivots, :])
        N ./= transpose([norm(c) for c in eachcol(base .* N)])
        rows = sortperm([maximum(abs, r) for r in eachrow(base .* N)]; rev = true)
        G = qr((base .* N)[rows, :], ColumnNorm())
    else
        full = [B;Matrix(Diagonal(w))]
        full = Float64.(full ./ transpose([norm(c) for c in eachcol(full)]))
        spectrum = svdvals(full)
        ratio = plain = last(spectrum) / first(spectrum)
        isempty(grades) || (ratio = last(_graded_values(ldexp.(full, transpose(grades)))) / first(spectrum))
    end
    free = findfirst(iszero, penalty)
    costly = findall(!iszero, penalty)
    js = setdiff(costly, pivots)
    q = isnothing(free) ? zeros(W, size(B, 1)) : W.(B[:, free])
    a = norm(q)
    isnothing(free) || iszero(a) && throw(EstimationError(:unidentified, "empty unpenalized column"))
    M = W.(B[:, js])
    isnothing(free) || (q ./= a)
    means = transpose(M) * q
    M -= q * transpose(means)
    K = [M zeros(W, size(M, 1), p - kept); Matrix(Diagonal(base))[costly, js] (base .* N)[costly, :]]
    scale = [norm(c) for c in eachcol(K)]
    K ./= transpose(scale)
    order = sortperm([maximum(abs, r) for r in eachrow(K)]; rev = true)
    return (; B, w, base, null, lengths, free, costly, js, q, a, means, scale, order, F = qr(K[order, :], ColumnNorm()), N, G, rows, ratio, plain)
end
# t = U'*(z-B*c). Return the minimizer, starting from c.
function _ridge_step(K, t, c)
    W = eltype(K.w)
    c, t = W.(c), W.(t)
    u = c .* K.lengths
    response = dot(K.q, t)
    # The exact weights here let the correction undo the lower limit of `base`.
    rhs = [t - response * K.q; -(K.w .* u)[K.costly]]
    x = UpperTriangular(K.F.R) \ (K.F.Q' * rhs[K.order])[1:length(K.scale)]
    x = (x[invperm(K.F.p)] ./ K.scale)[1:length(K.js)]
    step = zero(u)
    step[K.js] = x
    isnothing(K.free) || (step[K.free] = (response - dot(K.means, x)) / K.a)
    # The joint system knows the rest only to eps/w, too little for the data.
    # Solve for it again, relative to its own penalty.
    if !isnothing(K.G)
        for _ in 1:2
            step -= K.N * (K.G \ (K.base .* (u + step))[K.rows])
        end
    end
    return c + step ./ K.lengths
end

# Orthonormal N whose d columns B maps to at most `cut`. A singular vector of a
# duplicated channel holds 1e-16 on unrelated columns. If their penalty is 1e10 times
# larger, the minimizer trades that entry against a step of 1e16, which the regressors
# do not ignore. So add the columns from the lightest penalty to the heaviest and take
# each direction as soon as it appears. It is then exactly zero on all heavier columns.
function _light_null(B, w, d, cut)
    p = length(w)
    order = sortperm(w)
    # A further column never lowers this count (interlacing), so bisection works.
    lost(m) = m - count(>(cut), svdvals(B[:, order[1:m]]))
    N = zeros(p, d)
    m = 0
    for k in 1:d
        lo, hi = m + 1, p - d + k
        while lo < hi
            mid = (lo + hi) ÷ 2
            lost(mid) >= k ? (hi = mid) : (lo = mid + 1)
        end
        m = lo
        light = order[1:m]
        Q = _svd(B[:, light]; full = true).V[:, (m - k + 1):m]
        # Remove the directions already found.
        old = N[light, 1:(k - 1)]
        N[light, k] = _svd(Q - old * (transpose(old) * Q)).U[:, 1]
    end
    return N
end

# A least squares problem as `_solve` got it, and how precise its numbers are.
struct _Problem{T, S, M <: AbstractMatrix{T}, V <: AbstractVector{T}, R}
    X::M
    y::V
    model_type::Type{S}                   # of the records and coefficients. X can be wider.
    spacing::Float64                      # of the coarsest signal, see `_design_spacing`
    grades::Vector{Int}                   # of signals of unlike precision, see `_grades`
    weighted::Bool                        # by records
    online_factor::Bool                   # X is the triangular factor of a live fit
    replay::R                             # how to read the records again, or nothing
    compressed::Bool                      # X is a factor of more rows
end

# What the solver knows about a design before it solves. The design is A .* 2.0.^ex' and the response z .* 2.0^ey. The types M and V are
# those of the design and response as given, so that Julia compiles each step once, and not again for a scaled copy.
struct _Inspected{T, M <: AbstractMatrix{T}, V <: AbstractVector{T}}
    A::Union{M, Matrix{T}}
    z::Union{V, Vector{T}}
    ex::Union{Int, Vector{Int}}           # one exponent for all columns, or one for each
    ey::Int
    penalty::Vector{T}                    # the root of the ridge penalty on each coefficient, empty without one
    imbalanced::Bool                      # the penalty and the data are too far apart to stack them
    values::Vector{T}                     # the singular values of A
    largest::T                            # the largest of them before any shift of the columns
    suspect::Bool                         # the design could be weak. Only then the fields below are known.
    lengths::Vector{T}                    # of the columns of A
    shifts::Union{Nothing, Vector{Int}}   # what gave the columns similar lengths, if they had not
    floors::NTuple{2, Float64}            # rounding near the smallest number, in the records and in a factor of them
    factors::Union{Nothing, LinearAlgebra.SVD{T, T, Matrix{T}, Vector{T}}}
    refined::Union{Nothing, _Refined{T}}  # a better decomposition, if a direction is weak
    rotation::Union{Nothing, Matrix{T}}   # what turned the columns in a replay of the records
    # Nothing but M and V says which types were given, so the caller has to name them.
    _Inspected{T, M, V}(fields...) where {T, M, V} = new{T, M, V}(fields...)
end

# The rank is that of the design before ridge, with columns of unit length.
# QR is fast on full-rank systems. When rank is lost, SVD gives the solution
# of least norm in physical units.
#
# `spacings` are those of the signals in each term, if a record is coarser than the design, and `rounding`
# is what their rounding does to each column beyond that, see `_RecordRounding`.
#
# Returns the coefficients, the rank, the condition and the rank decision.
function _solve(
        X, y, ts, opt::LeastSquares; online_factor = false, replay = nothing, model_type::Type{S} = eltype(X), wide = nothing,
        weighted = false, spacings = nothing, rounding = nothing
    ) where {S}
    T, p = eltype(X), size(X, 2)
    p == 0 && return T[], 0, Inf, (; rank = 0, range = 0:0, ratio = 0.0, volume = 0.0, share = NaN, inner = 0:0, rtol = 0.0, plain = 0.0)
    compressed = !isnothing(replay) && _compressed(X, replay.ds, replay.w)
    P = _Problem(X, y, model_type, _design_spacing(S, spacings), _grades(S, spacings), weighted, online_factor, replay, compressed)
    s = _inspect(P, ts, opt)
    decision, basis, sharp = _design_rank(P, s, rounding)
    rank, condition = decision.rank, _condition(s, sharp, decision.rank)
    if !isempty(s.penalty)
        # A single column of zeros. The penalty alone decides, so it asks for zero.
        rank < p && !s.suspect && return zeros(T, p), rank, condition, decision
        # A design that is weak for its records and not for its own numbers has not been refined.
        faint = P.spacing > eps(S) && decision.ratio < sqrt(P.spacing)
        s.imbalanced || rank < p || !isnothing(s.refined) || faint || (opt.method === :svd && s.suspect) ||
            return _strong_ridge(P, s, opt), rank, condition, decision
        coefficients, decision = _weak_ridge(P, s, opt.ridge, decision, basis)
        return coefficients, rank, condition, decision
    end
    # Columns that hold no data take no part in the choice of the solver.
    live = !online_factor ? (1:0) : isempty(s.lengths) ? (1:p) : findall(!iszero, s.lengths)
    if !isempty(live) && rank == length(live)
        b = zeros(T, p)
        b[live] = _triangular_solution(view(s.A, :, live), s.z)
        return _unshift!(b, s.ex, s.ey), rank, condition, decision
    end
    b, left = _plain_solution(P, s, opt.method, rank, wide)
    # The rows of an idle input can be so light that its share of the response is only
    # rounding. A copy in a tiny unit gets its small share in the next step.
    online_factor && s.suspect && (b[abs.(b) .* s.lengths .<= p * eps(T) * norm(s.z)] .= 0)
    if !isnothing(s.shifts) && rank < p
        spacing = isempty(P.grades) ? P.spacing : Float64(eps(T))
        b = _least_norm(s.A, s.rotation, s.z, left, b, view(basis, :, 1:rank), s.shifts, s.lengths, spacing)::Vector{T}
    end
    # The solution of least norm gives an input that never moved no share.
    s.suspect && (b[iszero.(s.lengths)] .= 0)
    return _unshift!(b, s.ex, s.ey), rank, condition, decision
end

# From the numbers that the solver worked with back to coefficients.
function _unshift!(b, ex, ey)
    all(==(ey), ex) || (b .= _ls_restore.(b, ey .- ex))
    all(isfinite, b) || throw(EstimationError(:overflow, "coefficient overflow, rescale the signals"))
    return b
end

# The penalty and whether it is imbalanced, see `_Inspected`.
function _ridge_weights(P::_Problem{T, S}, ts, opt) where {T, S}
    weight = T(sqrt(opt.ridge))
    isfinite(S(weight)) || throw(EstimationError(:overflow, "ridge weight above working range"))
    iszero(S(weight)) && throw(EstimationError(:underflow, "ridge weight below working range"))
    penalty = T[(!opt.penalize_intercept && t.kind == :one) ? 0 : weight for t in ts]
    peaks = isnothing(P.replay) || isnothing(P.replay.ranges) ? P.X : _block_peaks(S, P.replay.ranges)
    return penalty, _ridge_imbalance(peaks, penalty, _record_penalty(S(weight), P.replay))
end

# Find the singular values. If they, the units or the penalty leave a doubt about the design, bring its columns to similar length,
# so that `_design_rank` can look closer.
function _inspect(P::_Problem{T, S, M, V}, ts, opt) where {T, S, M, V}
    (; X, y, replay) = P
    n, p = size(X)
    A, ex = _ls_operand(X)
    z, ey = _ls_operand(y)
    xpower, ypower = isnothing(replay) ? (0, 0) : (replay.powers[1], replay.powers[2])
    ex, ey = ex + xpower, ey + ypower
    penalty, imbalanced = _penalized(ts, opt) ? _ridge_weights(P, ts, opt) : (T[], false)
    values = svdvals(A)
    largest = first(values)
    rows = isnothing(replay) ? n : sum(d -> length(d) - replay.w, replay.ds)
    # Near underflow rounding is absolute, and it can decide the rank of a strong design too. No
    # column is shorter than the smallest singular value.
    suspect = _maybe_weak(n, p, values, P.spacing) ||
        p > 1 && ldexp(Float64(last(values)), ex) * sqrt(eps(S)) < _stored_floor(S, rows)
    # An SVD of columns of very different length rounds the short ones.
    uneven = opt.method === :svd && p > 1 && !isnothing(_column_shifts(norm.(eachcol(A))))
    suspect || uneven || imbalanced || return _Inspected{T, M, V}(
        A, z, ex, ey, penalty, false, values, largest, false, T[], nothing, (0.0, 0.0), nothing, nothing, nothing
    )
    lengths = norm.(eachcol(A))
    stored, factor = _underflow_doubt(lengths, _stored_floor(S, rows), ex), 0.0
    if P.online_factor || P.compressed
        # A lift for record weights also scales rows that are already rounded.
        lift = isnothing(replay) ? 0 : first(_weight_exponents(replay.weighting))
        factor = _underflow_doubt(lengths, _factor_floor(T), ex - xpower - lift)
    end
    # Different units alone can make a sound design look weak. Work in
    # columns of similar length, with the penalty in the same columns.
    shifts = _column_shifts(lengths, P.grades)
    if !isnothing(shifts)
        A = ldexp.(A, transpose(shifts))
        lengths = ldexp.(lengths, shifts)
        ex = ex .- shifts
    end
    factors = _svd(A)
    A, z, refined, rotation = _resolve_weak(P, A, z, ex, ey, factors, factor)
    values = isnothing(refined) ? factors.S : refined.values
    return _Inspected{T, M, V}(
        A, z, ex, ey, penalty, imbalanced, values, largest, true, lengths, shifts, (stored, factor), factors, refined, rotation
    )
end

# Turn a weak direction into a column of its own, which keeps its digits. A compressed design has lost them, so read the records again.
# Returns the design and response to go on with, their decomposition and the rotation.
function _resolve_weak(P::_Problem{T, S}, A, z, ex, ey, factors, factor) where {T, S}
    # Noise can make equal columns of a factor look independent.
    _weak_direction(A, factors.S) || (P.compressed && factor > eps(T)) || return A, z, nothing, nothing
    # The widened ridge factor already represents every original
    # Float32 row in Float64. Its compact buffer is not a replay panel.
    P.compressed && T === S || return A, z, _refined_svd(A, factors), nothing
    _replay_turned!(P, factors.Vt, ex, ey)
    return P.X, P.y, _refinement(P.X), factors.Vt
end
# Overwrite X and y with a factor of the original rows in turned columns. With coefficients y becomes their residual.
function _replay_turned!(P, rotation, ex, ey, coef = nothing)
    kx, ky = _weight_exponents(P.replay.weighting)
    return _replay_ls!(P.X, P.replay, rotation, ex .+ kx, ey + ky, coef)
end

# The rank decision, and for a suspect design its right singular vectors: those that belong to the solution, and
# those that are precise in every column.
function _design_rank(P, s, rounding)
    s.suspect && return _suspect_rank(P, s, rounding)
    (; spacing, grades) = P
    p = size(P.X, 2)
    # A row-compressed QR factor has the same singular values as its original
    # design. Keep the physical model precision for both cutoffs and
    # for the QR/SVD choice even when the working factor was widened.
    decision = (;
        rank = count(>(p * spacing * first(s.values)), s.values),
        range = p:p, ratio = 1.0, volume = NaN, share = NaN, inner = p:p, rtol = p * spacing, plain = 1.0,
    )
    if decision.rank < p
        decision = (; decision..., range = decision.rank:decision.rank, ratio = 0.0, inner = decision.rank:decision.rank, plain = 0.0)
    elseif p > 1 && !isnothing(rounding)
        # A strong design can still lose a rank to the rounding of a level or in a function. The columns as they
        # are give a lower limit for the smallest value of columns of unit length, which often is enough.
        lengths = norm.(eachcol(s.A))
        lowest = Float64(last(s.values)) / Float64(maximum(lengths))
        _asked(rounding, lowest, p * spacing * sqrt(p), lengths, s.ex, grades) || return decision, nothing, nothing
        R = qr(s.A).R
        units = svdvals(Float64.(R) ./ transpose(Float64.(lengths)))
        moves = _asked_moves(rounding, units, p * spacing * first(units), lengths, s.ex, grades)
        isempty(moves) && return decision, nothing, nothing
        G = _svd(R)
        extra = _further_doubt(0.0, p, eltype(P.X), P.model_type, P.online_factor, P.weighted, grades)
        decision = _rank_decision(Matrix(G.V), G.S, lengths, spacing; grades, moves, extra)
    end
    return decision, nothing, nothing
end
function _suspect_rank(P::_Problem{T, S}, s, rounding) where {T, S}
    (; spacing, grades) = P
    p = size(P.X, 2)
    # A replay has returned to the original rows. The factor is all there
    # is for an online fit and for a widened ridge factor.
    floors = P.online_factor || T !== S ? maximum(s.floors) : first(s.floors)
    extra = _further_doubt(floors, p, T, S, P.online_factor, P.weighted, grades)
    G = isnothing(s.refined) ? s.factors : s.refined
    basis = _clear_idle!(isnothing(s.rotation) ? Matrix(G.V) : s.rotation' * G.V, s.lengths)
    sharp = isnothing(s.refined) ? basis :
        _clear_idle!(isnothing(s.rotation) ? s.refined.basis : s.rotation' * s.refined.basis, s.lengths)
    moves = Float64[]
    if !isnothing(rounding)
        units = svdvals(_unit_columns(sharp, s.values, s.lengths))
        moves = _asked_moves(rounding, units, p * spacing * first(units), s.lengths, s.ex, grades)
    end
    return _rank_decision(sharp, s.values, s.lengths, spacing; extra, grades, moves), basis, sharp
end

# The largest singular value of the design in physical units over the smallest.
function _condition(s, sharp, rank)
    rank < size(s.A, 2) && return Inf
    isnothing(s.shifts) && return Float64(first(s.values) / last(s.values))
    # The smallest physical singular value is the reciprocal norm of the
    # inverse, which the shifted factors give without cancellation.
    inverse = ldexp.(Float64.(sharp), s.shifts) ./ transpose(Float64.(s.values))
    return all(isfinite, inverse) ? min(floatmax(Float64), Float64(s.largest) * opnorm(inverse)) : floatmax(Float64)
end

# A ridge fit in which the penalty settles directions that the data hardly show, see `_ridge_system`.
# Returns the coefficients and the rank decision.
function _weak_ridge(P::_Problem{T, S}, s, ridge, decision, basis) where {T, S}
    (; spacing, grades) = P
    p = size(P.X, 2)
    G = isnothing(s.refined) ? s.factors : s.refined
    # Float32 factors know a weak direction only to about 1e-7 of the contributions
    # along it, which can be thousands of times the response. Lost or not, the
    # penalty then settles the wrong direction.
    if T === Float32
        G = _svd(Float64.(s.A))
        basis = _clear_idle!(Matrix(G.V), s.lengths)
    end
    # The penalty alone decides about a column of zeros, so it asks for zero.
    live = findall(!iszero, s.lengths)
    isempty(live) && return zeros(T, p), decision
    powers = (s.ex .* ones(Int, p))[live]
    # Unit length for the coarsest columns, and the weights of the rank decision for finer ones.
    units = isempty(grades) ? s.lengths : ldexp.(s.lengths, -grades)
    K = _ridge_system(G.S, basis[live, :], units[live], decision, powers, s.penalty[live], ridge, spacing, decision.rtol, isempty(grades) ? grades : grades[live])
    first_fit = _ridge_step(K, G.U' * s.z, zeros(T, length(live)))
    # Directions taken out must not enter the residual, or the other terms would
    # fit what they add.
    u = first_fit .* K.lengths
    kept = T.((u - K.null * (transpose(K.null) * u)) ./ K.lengths)
    c = zeros(T, p)
    c[live] = kept
    # One correction from the residual of the original rows.
    r = _residual_of(P, s, c, P.compressed && T === S)
    # Go on from the first fit itself. Without its dropped part a copy in a tiny
    # unit would hold a share that its penalty then has to cancel exactly.
    step = _ridge_step(K, G.U' * r + K.B * (kept .* K.lengths - u), first_fit)
    # A steady channel beside a constant has the coefficient zero. Extended precision
    # leaves a residue that explains nothing, and its underflow is no loss.
    share = abs.(step .* K.lengths)
    step[(share .<= eps(S) * maximum(share)) .& iszero.(S.(ldexp.(step, s.ey .- powers)))] .= 0
    coefficients = _ls_restore.(step, s.ey .- powers)
    b = zeros(eltype(coefficients), p)
    b[live] = coefficients
    # The penalty may settle the weak directions of the design.
    decision.rank == p && (decision = (; decision..., ratio = K.ratio, plain = K.plain))
    return _ridge_result(T, b)::Vector{T}, decision
end

# A strong design in columns of unit length. QR treats every column
# relative to its own length, so the physical ones will do, with the penalty in rows below them.
function _strong_ridge(P::_Problem{T}, s, opt) where {T}
    (; X, y, replay) = P
    n, p = size(X)
    A, ex = isnothing(replay) || iszero(replay.powers[1]) ? _ls_operand([X;Diagonal(s.penalty)]) :
        _record_augmented(X, replay.powers[1], s.penalty, replay)
    z = [s.z;zeros(T, p)]
    b = if opt.method === :svd
        _svd_solution(_refined_svd(A), z, p)
    elseif T === Float32 && n > p && n + p >= 4 && isnothing(replay) && !P.online_factor && iszero(ex) && iszero(s.ey)
        _ridge_qr32!(A, z, X, y, s.penalty, opt.ridge)
    else
        _full_solve!(qr(A, ColumnNorm()), z)
    end
    return _unshift!(b, ex, s.ey)
end

# Least squares without a penalty, in the columns of A. Also returns the norm of the residual if a correction has found it.
function _plain_solution(P::_Problem{T, S}, s, method, rank, wide) where {T, S}
    p = size(P.X, 2)
    usesvd = method == :svd || rank < p ||
        (method == :auto && first(s.values) / last(s.values) > inv(sqrt(eps(S))))
    if !isnothing(wide) && T === Float32 && !usesvd && isnothing(s.refined) && iszero(s.ex) && iszero(s.ey) &&
            s.A === P.X && s.z === P.y && _weight_exponents(P.replay.weighting) == (0, 0) && _score_range(wide)
        return _score_solve(P.replay, wide), nothing
    end
    F = if usesvd
        !isnothing(s.refined) ? s.refined : s.suspect ? s.factors : _refined_svd(s.A)
    elseif !isnothing(s.refined)
        # A rank-revealing QR may declare a different rank a second time.
        # Rotate into the validated basis and solve the full triangular
        # system there when the caller explicitly requests QR.
        qr!(_rotate_design!(similar(s.A), s.A, s.refined.Vt))
    else
        qr(s.A, ColumnNorm())
    end
    b = usesvd ? _svd_solution(F, s.z, rank) : _qr_solution(F, s.refined, s.z)
    isnothing(s.rotation) || (b = s.rotation' * b)
    # A compressed Float64 fit that lost a direction spends a pass on it only if the
    # directions it kept are weak too. An exact copy or an idle input alone needs none.
    correctable = rank == p || !P.compressed ||
        (rank > 1 && (T === Float32 || _weak_direction(s.A, view(s.values, 1:rank))))
    # One correction also helps single precision on well-conditioned
    # tall designs.
    correctable && (!isnothing(s.refined) || (T === Float32 && !P.online_factor)) || return b, nothing
    return b, _correct!(b, P, s, F, usesvd, rank)
end
# The solution of least norm in the first `rank` directions.
function _svd_solution(F, z, rank)
    a = F.U' * z
    for i in eachindex(a)
        a[i] = i <= rank ? a[i] / F.S[i] : zero(eltype(a))
    end
    return F.V * a
end
# `G` is a factorization of the design, or of the design in the basis of a refined decomposition.
_qr_solution(G, ::Nothing, z) = G \ z
_qr_solution(G, refined, z) = refined.V * (G.R \ (G.Q' * z)[1:size(G, 2)])

# Correct a solution from the residual of the original rows until it settles, see `_LS_PASSES`. For compressed fits, only the
# response in [X*V y] changes on replay, so the same left factors still apply. Returns the norm of the last residual.
function _correct!(b, P, s, F, usesvd, rank)
    left = 0.0
    for _ in 1:_LS_PASSES
        r = _residual_of(P, s, b, P.compressed)
        left = norm(r)
        correction = if usesvd
            # A direction that the data cannot separate stays out.
            F.V[:, 1:rank] * ((F.U' * r) ./ F.S)[1:rank]
        else
            _qr_solution(F, s.refined, r)
        end
        isnothing(s.rotation) || (correction = s.rotation' * correction)
        b .+= correction
        _ls_settled(correction, b) && break
    end
    return left
end
function _residual_of(P, s, b, replayed)
    replayed || return _ls_residual!(similar(s.z), s.A, s.z, b)
    _replay_turned!(P, s.rotation, s.ex, s.ey, b)
    return P.y
end

function _estimate(
        X, y, ts, opt::LeastSquares; online_factor = false, replay = nothing, model_type = eltype(X), wide = nothing,
        weighted = false, spacings = nothing, rounding = nothing
    )
    b, r, c, decision = _solve(X, y, ts, opt; online_factor, replay, model_type, wide, weighted, spacings, rounding)
    model_type === eltype(X) || (b = _ridge_result(model_type, b))
    stop = r < length(ts) ? :rank_deficient : opt.ridge > 0 ? :ridge : :fixed
    return Equation(
        _snapshot(ts), b, collect(eachindex(ts)), r, c, stop, NamedTuple[], decision.range,
        _rank_warnings(decision, length(ts), _design_spacing(model_type, spacings), _finest_spacing(model_type, spacings))
    )
end

function _normalize_basis!(v)
    s = norm(v)
    m = one(eltype(v))
    if !isfinite(s) || s < floatmin(eltype(v))
        m = maximum(abs, v)
        iszero(m) && return (m, m)
        v ./= m
        s = norm(v)
    end
    v ./= s
    return (s, m)
end

function _frols_columns(ts, opt)
    p = length(ts)
    all(j -> 1 <= j <= p, vcat(opt.forced, opt.forbidden)) || throw(ArgumentError("invalid support constraint"))
    return isempty(opt.forbidden) ? Base.OneTo(p) : setdiff(1:p, opt.forbidden)
end

# The candidates of a selection and what is known of their columns.
struct _Candidates{T, M <: AbstractMatrix{T}, V <: AbstractVector{T}, F}
    X::M
    y::V
    ts::Vector{Term}
    energy::Float64                  # of the response
    # Near underflow rounding is absolute and exceeds the relative one of every other column.
    # A compression rounds in every block. That noise stays below sqrt(eps) of the length of all
    # columns that are not faint, for up to 1e9 rows of 30 terms, and nearer ones ask the records.
    faint::Vector{Bool}
    spacings::Union{Nothing, Vector{Float64}}
    rounding::Union{Nothing, _RecordRounding, _OnlineRounding}
    original::F                      # fits terms to the records, for a compressed design
    rounds::Int                      # the number of QR updates behind X
    online_factor::Bool
    weighted::Bool
end
_precision_of(P, kept) = (; spacings = isnothing(P.spacings) ? nothing : P.spacings[kept], rounding = _rounding_of(P.rounding, kept))
# The rank decision for some terms, from the records if there are any. The response is zero, since
# the coefficient of a term that is only looked at need not be representable.
function _ranks(P, kept)
    isnothing(P.original) || return last(P.original(P.ts[kept], false, _rounding_of(P.rounding, kept)))
    return last(_solve(P.X[:, kept], zero(P.y), P.ts[kept], LeastSquares(); P.online_factor, P.weighted, _precision_of(P, kept)...))
end

# What a selection has found so far.
mutable struct _Selection{T}
    selected::Vector{Int}
    V::Matrix{T}                     # the candidates, of unit length at first, without their parts along the kept terms
    residual::Vector{T}
    rss::Float64
    eligible::BitVector
    turned::BitVector                # turned away with an open rank, or without asking because the last one was open, or lost
    # Terms that the rank check turned away although they are far from the kept ones. Then the kept
    # ones are nearly dependent themselves, and the limit grows with the number of terms.
    barred::BitVector
    rank_rejected::Bool              # has the rank check turned a term away since the last step?
    doubtful::Bool                   # was a candidate turned away within rounding of the dependence limit?
    condition::Float64               # of the kept terms in columns of unit length
    volume::Float64                  # the logarithm of the volume that these span, NaN if nobody has asked for it
    coefficients::Vector{T}
    rank::Int
    range::UnitRange{Int}
    physical_condition::Float64      # of the kept terms in their units
    warnings::Vector{Symbol}
    path::Vector{NamedTuple}
end
function _start_selection(P, ranges)
    T, p = eltype(P.X), size(P.X, 2)
    # Normalize for projection only. Report coefficients from the unscaled refit.
    V, eligible, turned = copy(P.X), trues(p), falses(p)
    for j in 1:p
        s, _ = _normalize_basis!(view(V, :, j))
        iszero(s) || continue
        eligible[j] = false
        turned[j] = !isnothing(ranges) && any(!iszero, ranges[j])
    end
    return _Selection{T}(
        Int[], V, copy(P.y), P.energy, eligible, turned, falses(p), false, false, 1.0, 0.0,
        T[], 0, 0:0, Inf, Symbol[], NamedTuple[]
    )
end

# The spacing of the coarsest signal in the kept terms and one more, and of the finest.
_coarsest_with(S, P, j) = isnothing(P.spacings) ? Float64(eps(eltype(P.X))) :
    max(_design_spacing(eltype(P.X), view(P.spacings, S.selected)), P.spacings[j])
_finest_with(S, P, j) = isnothing(P.spacings) ? Float64(eps(eltype(P.X))) :
    _finest_spacing(eltype(P.X), P.spacings[[S.selected;j]])
# A distance from the kept terms that is no rounding. Every QR update rounds the columns again, and
# nearly dependent kept terms magnify that by their condition. The rank check would accept such a
# term: with unit columns the smallest singular value is at least 0.7 times that of the kept ones
# times the distance, and so several times the cutoff step*eps*sqrt(step).
_resolved(S, P, j) = norm(view(S.V, :, j)) >
    8(length(S.selected) + 1)^1.5 * max(_coarsest_with(S, P, j), P.rounds * eps(Float64)) * S.condition
# Farther from the kept terms than sqrt(eps) of its length, and than rounding of the data can feign.
# That moves it by eps times the coefficients that form it from the kept ones. They are large for the
# difference of two close terms, and not for one that merely resembles them. The computed distance has
# a larger error. In doubt the volume with and without the term gives it, since the singular values
# are accurate. The first line only saves that work.
function _apart!(S, P, j, decision = nothing)
    limit = _coarsest_with(S, P, j)
    norm(view(S.V, :, j)) >= sqrt(limit) || return false
    _resolved(S, P, j) && return true
    isnan(S.volume) && (S.volume = _unit_volume(P.X[:, S.selected]))
    answer = isnothing(decision) ? _ranks(P, [S.selected;j]) : decision
    return answer.volume - S.volume >= log(max(sqrt(limit), limit * (1 + answer.share)))
end
# Was a term turned away that the data still allow to be independent, or that clearly is? An open rank of one of them is a doubt.
function _kept_out!(S, P)
    S.rank_rejected && return true
    found = false
    for j in findall(S.turned)
        allowed = _ranks(P, [S.selected;j]).inner
        last(allowed) > length(S.selected) || continue
        found = true
        S.doubtful |= first(allowed) <= length(S.selected)
    end
    return found || any(j -> _apart!(S, P, j), findall(S.barred))
end

# For a compressed design `original(ts,output,rounding)` fits the terms `ts` to the records and returns the
# coefficients, the condition and the rank decision. Without an output the response is zero.
# `rounds` counts the QR updates behind `X`, and `ranges` has the extreme values of its columns in the
# records. A block can round a column near the smallest number to zeros.
function _estimate(
        X, y, ts, opt::FROLS; nobs = length(y), columns = nothing, online_factor = false, original = nothing,
        rounds = 1, ranges = nothing, weighted = false, spacings = nothing, rounding = nothing
    )
    if isnothing(columns)
        # An online snapshot already contains the full triangular factor.
        columns = _frols_columns(ts, opt)
        isempty(opt.forbidden) || (X = view(X, :, columns))
    end
    if !isempty(opt.forbidden)
        ts = ts[columns]
        isnothing(spacings) || (spacings = spacings[columns])
        rounding = _rounding_of(rounding, columns)
    end
    T = eltype(X)
    energy = _response_energy(y)
    faint = Bool[norm(Float64.(v)) * eps(T) < 4_stored_floor(T, nobs) for v in eachcol(X)]
    P = _Candidates(X, y, ts, energy, faint, spacings, rounding, original, rounds, online_factor, weighted)
    S = _start_selection(P, ranges)
    # Short excursions can remain resolvable even at small residual energy.
    # Compare the squared projection with the rounding scale of one RMS
    # target and the Float64 accumulation floor. Keep the original row
    # count even when the design has been compressed by QR.
    gain_floor = max(eps(Float64)^2, (Float64(eps(T)) / 2)^2 / nobs) * energy
    reason = :budget
    while length(S.selected) < opt.max_terms
        step = length(S.selected) + 1
        forced = step <= length(opt.forced)
        if !forced && (iszero(energy) || iszero(S.rss))
            reason = iszero(energy) ? :zero_energy : :exact
            break
        end
        near_exact = S.rss <= eps(T) * energy
        fixed = forced ? searchsortedfirst(columns, opt.forced[step]) : 0
        gain, j = _best_candidate!(S, P, forced ? (fixed:fixed) : axes(X, 2))
        if iszero(j)
            forced && _refuse_forced(S, P, fixed)
            reason = _kept_out!(S, P) ? :numerical_failure : :exhausted
            break
        elseif !forced && (gain <= opt.min_err * energy || (near_exact && gain <= gain_floor))
            reason = _why_little_gain!(S, P)
            break
        end
        verdict = _try_term!(S, P, j, columns[j], forced, near_exact)
        if verdict === :numerical_failure
            reason = verdict
            break
        end
    end
    S.doubtful && push!(S.warnings, :rank_ambiguous)
    return Equation(
        _snapshot(ts[S.selected]), S.coefficients, columns[S.selected], S.rank, S.physical_condition, reason, S.path, S.range, unique(S.warnings)
    )
end

function _response_energy(y)
    energy = sum(abs2, Float64.(y))
    isfinite(energy) || throw(EstimationError(:overflow, "target energy overflow; rescale outputs"))
    energy < floatmin(Float64) && any(!iszero, y) &&
        throw(EstimationError(:underflow, "target energy below normal range, rescale outputs"))
    return energy
end

# The largest reduction of the squared residual that one of the candidates brings, and that candidate, or zero
# if none is left. Copies of the kept terms are set aside on the way.
function _best_candidate!(S, P, candidates)
    T, step = eltype(P.X), length(S.selected) + 1
    best, jstar = -1.0, 0
    for j in candidates
        S.eligible[j] || continue
        v = view(S.V, :, j)
        normv = norm(v)
        if normv <= step * _finest_with(S, P, j)
            _set_copy_aside!(S, P, j)
            continue
        end
        # Widen before accumulation. An exact Float32 fit can have
        # a projection larger than floatmax(Float32).
        projection = T === Float32 ?
            sum(i -> Float64(v[i]) * Float64(S.residual[i]), eachindex(v, S.residual)) :
            dot(v, S.residual)
        gain = abs2(projection / Float64(normv))
        if gain > best
            best, jstar = gain, j
        end
    end
    return best, jstar
end
# A shortcut, the rank check in `_try_term!` would turn the term away too. With unit columns the
# smallest singular value is at most normv/2 times the largest: the new column is S*a
# up to normv, and abs(a)+1/abs(a) >= 2. The rounding of normv lifted the ratio to 0.7
# of the cutoff in searches, and rounding of the data matters from about 0.75 on. Only
# a compression can have shortened the column, and rounding near underflow. The product with
# a record weight rounds twice, which matters from about 0.5 on, so those designs ask too. So do
# online fits, for the same reason, and standardized records.
function _set_copy_aside!(S, P, j)
    S.eligible[j] = false
    P.weighted || P.online_factor || !isnothing(P.rounding) || !isnothing(P.original) ||
        P.faint[j] || any(P.faint[S.selected]) || return
    if S.doubtful && S.rank_rejected
        S.turned[j] = true
        return
    end
    step, answer = length(S.selected) + 1, _ranks(P, [S.selected;j])
    S.turned[j] = last(answer.inner) == step
    S.turned[j] && (S.rank_rejected = true)
    S.doubtful |= last(answer.range) == step
    return
end
function _refuse_forced(S, P, j)
    allowed = _ranks(P, [S.selected;j]).range
    throw(
        EstimationError(
            :forced_term, "forced column is zero or linearly dependent" *
                (last(allowed) == length(S.selected) + 1 ? ", but rounding of the data allows it to be independent" : "")
        )
    )
end

# The reason for the end if no candidate gains enough.
# The gain decides only if a term is left that the rank check would accept. Rounding decides
# whether a copy of the kept terms passes `_best_candidate!`, and kept terms that are nearly
# dependent themselves turn every term away.
function _why_little_gain!(S, P)
    step = length(S.selected) + 1
    reason = :threshold
    accepted = possible = distant = open = false
    for j in findall(S.eligible)
        accepted = _resolved(S, P, j) && !P.faint[j] && !any(P.faint[S.selected])
        accepted && break
        answer = _ranks(P, [S.selected;j])
        possible |= last(answer.inner) == step
        open |= last(answer.range) == step
        distant |= _apart!(S, P, j, answer)
        accepted = first(answer.inner) == step
        accepted && break
    end
    if !accepted
        reason = distant ? :numerical_failure : :exhausted
        possible && (S.rank_rejected = true)
        S.doubtful |= open
    end
    return _kept_out!(S, P) ? :numerical_failure : reason
end

# Fit the kept terms with candidate j. Keep it if the rank check accepts it and the residual does not grow.
# Returns `:kept`, `:refused` if the search can go on without it, or `:numerical_failure`.
function _try_term!(S, P, j, index, forced, near_exact)
    push!(S.selected, j)
    S.eligible[j] = false
    fitted = _fit_selected(P, S.selected)
    (; decision) = fitted
    step, open = length(S.selected), length(decision.range) > 1
    S.doubtful |= fitted.hidden
    # A borderline pivot can pass screening but fail the rank
    # check. Keep the old residual and basis for the next candidate.
    # A forced one is no longer eligible and ends the fit in `_refuse_forced`.
    if fitted.rank < step
        pop!(S.selected)
        # A term that clearly depends on the others is no failure.
        S.turned[j] = last(decision.inner) == step
        S.rank_rejected |= S.turned[j]
        S.doubtful |= open
        S.barred[j] = _apart!(S, P, j, decision)
        return :refused
    end
    # A refused step must leave the old residual for the next choice.
    residual = mul!(similar(S.residual), fitted.A, fitted.b)
    @. residual = P.y - residual
    rss = sum(abs2, Float64.(residual))
    rising = rss > S.rss + 16eps(eltype(P.X)) * P.energy
    if !isfinite(rss) || rising || (!forced && near_exact && rss >= S.rss)
        forced && throw(
            EstimationError(
                :forced_term, "the forced terms are too close to dependent for a reliable step" *
                    (first(decision.range) < step ? ", and rounding of the data allows them to be dependent" : "")
            )
        )
        pop!(S.selected)
        S.doubtful |= open
        isfinite(rss) && rising || return :numerical_failure
        # The gains of a term so close to the kept ones are too large to reduce the residual. Others may.
        # If the rank check still accepts it in the end, that is a numerical failure.
        S.turned[j] = true
        return :refused
    end
    _keep_term!(S, P, j, index, forced, fitted, residual, rss)
    return :kept
end
function _fit_selected(P, selected)
    T, step = eltype(P.X), length(selected)
    A = P.X[:, selected]
    b, rank, condition, decision = _solve(A, P.y, P.ts[selected], LeastSquares(); P.online_factor, P.weighted, _precision_of(P, selected)...)
    limit, low = isnothing(P.spacings) ? (Float64(eps(T)), Float64(eps(T))) :
        (_design_spacing(T, view(P.spacings, selected)), _finest_spacing(T, view(P.spacings, selected)))
    precise, hidden = b, false
    if !isnothing(P.original) && (any(P.faint[selected]) || !isempty(_rank_warnings(decision, step, limit, low)))
        # Every compression has rounded the columns again, which can hide or invent a weak
        # direction. The factor cannot give the residual of one that it has lost.
        precise, condition, decision = P.original(P.ts[selected], true, _rounding_of(P.rounding, selected))
        hidden = rank < step == decision.rank
        rank = min(rank, decision.rank)
    end
    # The residual belongs to the compressed design. Coefficients of nearly dependent terms
    # can be far off there, while their sum fits as well. So `b` gives the residual and `precise` the result.
    return (; A, b, precise, rank, condition, decision, hidden, warnings = _rank_warnings(decision, step, limit, low))
end
function _keep_term!(S, P, j, index, forced, fitted, residual, rss)
    (; decision, rank, condition) = fitted
    step = length(S.selected)
    S.rank_rejected = false
    q = view(S.V, :, j)
    q ./= norm(q)
    # Twice. In a long column that hardly varies all products q[i]*v[i] round the same way,
    # and one pass leaves up to 1e3 eps of q in v. That can be more than the signal.
    for i in axes(S.V, 2)
        S.eligible[i] || S.barred[i] || continue
        v = view(S.V, :, i)
        for pass in 1:2
            axpy!(-dot(q, v), q, v)
        end
    end
    S.coefficients, S.rank, S.range = fitted.precise, rank, decision.range
    S.physical_condition, S.warnings = condition, fitted.warnings
    # Without a weak direction the decision has no ratio of its own. No scaling of the columns has
    # a condition below that of unit columns over sqrt(step).
    S.volume = decision.volume
    S.condition = step == 1 ? 1.0 : isnan(decision.volume) ? sqrt(step) * condition : inv(decision.plain)
    reduction = max(0.0, S.rss - rss)
    S.residual, S.rss = residual, rss
    push!(
        S.path, (;
            index, err = iszero(P.energy) ? 0.0 : reduction / P.energy, rss, coefficients = copy(fitted.precise), forced, rank, condition,
            pivot = index, reduction,
        )
    )
    return
end

function _fit(spec::NARX, records, solver; weighting = :rows, errors = nothing, blockrows = 0, max_bytes = 512 * 1024^2)
    ds = _records(records)
    lists, w = _resolve(spec, first(ds))
    any(isempty, lists) && throw(ArgumentError("empty candidate dictionary"))
    T = mapreduce(d -> eltype(d.y), promote_type, ds)
    eqs = Equation{T}[]
    for (j, ts) in enumerate(lists)
        options = (; weighting, errors, blockrows, max_bytes)
        if solver isa FROLS
            columns = _frols_columns(ts, solver)
            ranges = blockrows > 0 ? fill((Inf, -Inf), length(columns)) : nothing
            X, y = _matrix(ts, ds, w, j; options..., ls = solver, columns, ranges)
            nobs = sum(d -> length(d) - w, ds)
            original = _compressed(X, ds, w) ?
                (kept, response, rounding) -> _original_fit(kept, ds, w, response ? j : nothing, rounding; options...) : nothing
            rounds = isnothing(original) ? 1 : cld(nobs, blockrows)
            push!(
                eqs, _estimate(
                    X, y, ts, solver; columns, nobs, original, rounds, ranges, weighted = weighting === :records,
                    spacings = _term_spacings(ts, ds), rounding = _record_rounding(ts, ds, w, weighting)
                )
            )
        else
            X, y, source = _fixed_problem(ts, ds, w, j, solver; options...)
            push!(eqs, _estimate(X, y, ts, solver; source..., model_type = T))
        end
    end
    return _model(spec, first(ds), eqs, w)
end

function _fixed_problem(ts, ds, w, output, solver; weighting, errors, blockrows, max_bytes)
    powers = blockrows isa Integer && blockrows > 0 ? zeros(Int, 2) : nothing
    ranges = !isnothing(powers) && solver.ridge > 0 ? fill((Inf, -Inf), length(ts)) : nothing
    mode = weighting === :records ? _RecordLift(0, 0) : weighting
    X, y, wide = _matrix(ts, ds, w, output; weighting = mode, errors, blockrows, max_bytes, powers, ranges, ls = solver)
    return X, y, (;
            replay = _record_source(X, ts, ds, w, output, mode, errors, powers, ranges), wide, weighted = weighting === :records,
            spacings = _term_spacings(ts, ds), rounding = _record_rounding(ts, ds, w, weighting),
        )
end

# `rounding` keeps what earlier steps have found out about it.
function _original_fit(ts, ds, w, output, rounding; options...)
    X, y, source = _fixed_problem(ts, ds, w, output, LeastSquares(); options...)
    b, _, condition, decision = _solve(X, y, ts, LeastSquares(); source..., rounding)
    return b, condition, decision
end

"""
    fit(spec::NARX, records, solver=LeastSquares(); weighting=:rows, blockrows=0, max_bytes=512*1024^2)

Estimate the coefficients of an equation and return a [`Model`](@ref). `records` is one
[`Experiment`](@ref) or a vector of them. The end of one recording never acts on the start of the next.

The solver decides what happens to the terms: [`LeastSquares`](@ref) keeps all of them, [`FROLS`](@ref)
selects some, and [`ELS`](@ref) also models the noise.

# Keywords
- `weighting=:records` gives every recording the same total weight, whatever its length. With `:rows` every sample counts the same.
- `blockrows=2048` compresses the data on the way in blocks of so many rows and saves memory for long recordings.
- `max_bytes` limits the memory of the regression problem.

Doubts about the fit are in the `warnings` of each equation and are printed with the model. A function in a
[`basis`](@ref) term must give the same value whenever it is called with the same numbers.

```jldoctest
julia> d = Experiment([0.0, 1.0, 2.5, 1.25], [1.0, 2.0, 0.0, 1.0], 0.1);

julia> m = fit(NARX([Y(1), U(1)]), d)
Model with 2 terms, sampled every 0.1 s (coefficients rounded)
  y1[k] = 0.5 * y1[k-1] + 1.0 * u1[k-1]
```
"""
function fit(spec::NARX, records, solver::Union{LeastSquares, FROLS} = LeastSquares(); kwargs...)
    _check_keywords(
        :fit, (:weighting, :blockrows, :max_bytes), kwargs,
        "Options of an estimator go to it, as in LeastSquares(ridge=0.1) or FROLS(max_terms=5)."
    )
    return _fit(spec, records, solver; kwargs...)
end
