"""
    ELS(; selector=LeastSquares(), maxiter=80, tol=1e-8, max_innovation=Inf)

Estimate an equation with noise terms such as `E(1)` (extended least squares, then maximum likelihood). Use it if the sensor is noisy, see
[Correct for a noisy sensor](@ref). A disturbance inside the process that changes slowly needs more lags of `Y` and `U` instead. What it returns is under [`fit`](@ref).

# Keywords
- `selector=FROLS(max_terms=3)` selects among the terms without noise, once at the start. The noise terms all stay. By default all terms stay.
- `maxiter` limits the passes of each of the three stages.
- `tol` is the relative change of the predictions below which the fit has settled.
- `max_innovation` ends the fit if an error exceeds this size, in units of the output.

# Example
A library with noise terms, of which the fit keeps the three best others:
```julia
library = NARX(ylags=1:2, ulags=1:2, elags=1:2, basis=PolynomialBasis(2))
fit(library, runs, ELS(selector=FROLS(max_terms=3)))
```

# How it works
The fit repeats least squares with the errors of the last pass as terms. If that does not settle, it starts over with Newton steps. From its solution it goes on
to the maximum of the likelihood, in which the errors before the start of each recording are unknown. The rest of the package takes them as zero
when it predicts a new recording.
"""
struct ELS{S}
    selector::S
    maxiter::Int
    tol::Float64
    max_innovation::Float64
    function ELS(;
            selector = LeastSquares(), maxiter::Integer = 80,
            tol::Real = 1.0e-8, max_innovation::Real = Inf
        )
        selector isa Union{LeastSquares, FROLS} ||
            throw(ArgumentError("choose LeastSquares or FROLS for deterministic initialization"))
        maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
        isfinite(Float64(tol)) && Float64(tol) > 0 ||
            throw(ArgumentError("tol must be finite and positive"))
        Float64(max_innovation) > 0 || throw(ArgumentError("max_innovation must be positive"))
        return new{typeof(selector)}(selector, Int(maxiter), Float64(tol), Float64(max_innovation))
    end
end

# A rounded product can cancel exactly against a different term. Check
# the residual before subtraction. Near the bottom of the exponent range
# even that residual can underflow (up to 106 bits in an exact product).
@inline function _probe_mul_rounded(a, b, p)
    (iszero(a) || iszero(b)) && return false
    return abs(p) < ldexp(floatmin(Float64), 53) || !iszero(fma(Float64(a), Float64(b), -Float64(p)))
end

@inline _probe_add_rounded(a, b, s) = abs(a) >= abs(b) ? s - a != b : s - b != a

# Track the coarsest spacing involved, in units of a Float64 spacing.
# Zero means exact so far. A callback can have rounded at its argument type.
@inline _probe_unit(T) = eps(T) / eps(Float64)
@inline _probe_cancelled(v, scale, unit) = unit > 0 && abs(v) <= 8 * unit * eps(scale)

# Carry the signed finite change divided by the impulse δ, separately from
# the measured trajectory. In particular, even a small change in E can
# propagate without ever being added to a large deterministic prediction.
function _probe_term(t, y::AbstractMatrix{T}, u, e, g, i, δ)::Tuple{T, Float64, Bool, Float64} where {T}
    if t.kind === :e
        j = i - t.lag
        gain, unit = j < g.origin ? (0.0, 0.0) : g.history[j - g.origin + 1]
        return e[1, j], gain, false, unit
    elseif !_noise(t)
        return _evalterm(t, y, u, e, i), 0.0, false, t.kind === :basis ? _probe_unit(T) : 0.0
    elseif t.kind === :mul
        x, dx, lost = one(T), 0.0, false
        unit = base_unit = 0.0
        for a in t.args
            z, dz, unresolved, child_unit = _probe_term(a, y, u, e, g, i, δ)
            # (x + δ dx)(z + δ dz) - xz, divided by δ. Keep the
            # finite-impulse cross term even at a zero derivative.
            l, r = x * dz, z * dx
            shift = iszero(dz) ? 0.0 : δ * dx
            cross = shift * dz
            s = l + r
            change = s + cross
            unit = max(unit, child_unit, iszero(dz) ? 0.0 : base_unit)
            if iszero(unit) && (
                    _probe_mul_rounded(x, dz, l) || _probe_mul_rounded(z, dx, r) ||
                        (!iszero(dz) && _probe_mul_rounded(δ, dx, shift)) ||
                        _probe_mul_rounded(shift, dz, cross) || _probe_add_rounded(l, r, s) ||
                        _probe_add_rounded(s, cross, change)
                )
                unit = 1.0
            end
            active = (!iszero(dz) && (!iszero(x) || !iszero(dx) || base_unit > 0)) ||
                (!iszero(z) && !iszero(dx))
            scale = max(abs(l), abs(r), abs(cross))
            lost |= unresolved || (active && _probe_cancelled(change, scale, unit))
            product = x * z
            iszero(z) && (base_unit = 0.0)
            _probe_mul_rounded(x, z, product) && (base_unit = _probe_unit(T))
            x = product
            dx = change
        end
        return x, dx, lost, unit
    end

    # A user basis is opaque. Re-evaluate its arguments in the model's
    # working precision. A plateau and a rounded-away change can look alike.
    before, after = T[], T[]
    moving = lost = false
    for a in t.args
        z, dz, unresolved, _ = _probe_term(a, y, u, e, g, i, δ)
        shifted = T(muladd(δ, dz, Float64(z)))
        isfinite(shifted) || throw(OverflowError("innovation probe argument"))
        push!(before, z)
        push!(after, shifted)
        moving |= !iszero(dz)
        lost |= unresolved || (!iszero(dz) && _probe_close(z, shifted))
    end
    v = convert(T, _call(t.f, T, map(Float64, before)...))
    moving || return v, 0.0, lost, _probe_unit(T)
    p = convert(T, _call(t.f, T, map(Float64, after)...))
    return v, (Float64(p) - v) / δ, lost || _probe_close(v, p), _probe_unit(T)
end

_probe_close(x, y) = abs(Float64(x) - y) <= 8 * max(eps(x), eps(y))

function _probe_response(eq, noise, y, u, e, g, i, δ)
    response, largest = 0.0, 0.0
    lost, unit = false, 0.0
    for j in noise
        _, change, unresolved, term_unit = _probe_term(eq.terms[j], y, u, e, g, i, δ)
        c = eq.coefficients[j]
        part = c * change
        lost |= !iszero(c) && (unresolved || (!iszero(change) && iszero(part)))
        # Structural zeros contribute no error. Exact cancellations can
        # be essential to a persistent multi-lag response.
        next = response - part
        iszero(part) || (unit = max(unit, term_unit))
        if iszero(unit) && (_probe_mul_rounded(c, change, part) || _probe_add_rounded(response, -part, next))
            unit = 1.0
        end
        response = next
        largest = max(largest, abs(part))
    end
    return response, lost || _probe_cancelled(response, largest, unit), unit
end

# A factor of an innovation that follows an input can stay at any level that the
# input has had. One that follows an output or an innovation moves with the noise.
_innovation_free(t) = !(t.kind in (:y, :e)) && all(_innovation_free, t.args)
_input_gain(t) = t.kind === :e || t.kind === :mul && count(_noise, t.args) == 1 &&
    all(a -> _noise(a) ? _input_gain(a) : _innovation_free(a), t.args)
const _LEVEL_WINDOW = 5

# The inputs of one sample, at every lag.
struct _Held{T} <: AbstractMatrix{T}
    u::Matrix{T}
    sample::Int
end
Base.size(x::_Held) = size(x.u)
Base.getindex(x::_Held, channel::Int, ::Int) = x.u[channel, x.sample]

# How much an error of the innovations grows per sample while the signals stay as
# they are: the spectral radius of the recursion with the gains that the noise terms
# have there. An impulse misses growth that ends within its window or comes
# elsewhere. If only inputs move the gains, hold all lags at each recorded sample and take the
# largest radius. Otherwise take the largest mean over a few samples of the record.
function _level_gain(m, e, y, u, δ)
    eq, w, n = m.equations[1], m.warmup, size(y, 2)
    noise = findall(_noise, eq.terms)
    q = maximum(_lag_of_noise, eq.terms[noise])
    gains, companion = zeros(q), diagm(-1 => ones(q - 1))
    # The radius, or `below` if it is no larger. The test is Cauchy's bound on the roots.
    function radius(below)
        all(isfinite, gains) || return NaN
        q == 1 && return abs(only(gains))
        below > 0 && sum(l -> abs(gains[l]) / below^l, 1:q) <= 1 && return below
        companion[1, :] .= gains
        return maximum(abs, eigvals(companion))
    end
    if all(_input_gain, eq.terms[noise])
        # Such a term is an innovation times its gain, so an innovation of one gives the gain.
        unit = ones(eltype(e), 1, w + 1)
        moves = any(t -> t.kind !== :e, eq.terms[noise])
        largest = 0.0
        for k in (moves ? (1:n) : (1:1))
            moves && k > 1 && @views(u[:, k] == u[:, k - 1]) && continue
            fill!(gains, 0.0)
            inputs = _Held(u, k)
            for j in noise
                t = eq.terms[j]
                gains[_lag_of_noise(t)] -= eq.coefficients[j] * try
                    Float64(_evalterm(t, y, inputs, unit, w + 1))
                catch err
                    err isa Union{DomainError, OverflowError, DivideError} || rethrow()
                    NaN
                end
            end
            r = radius(largest)
            isnan(r) || (largest = max(largest, r))
        end
        return largest
    end
    history = _one_impulse(q)
    function measured(i)
        for l in 1:q
            response, lost = _innovation_gain(eq, noise, y, u, e, i, l, δ, history)
            gains[l] = lost ? NaN : response
        end
        return radius(0.0)
    end
    window = min(_LEVEL_WINDOW, n - w)
    logs = [log(measured(i)) for i in (w + 1):n]
    return exp(maximum(i -> (v = sum(@view logs[i:(i + window - 1)]) / window; isnan(v) ? -Inf : v), 1:(length(logs) - window + 1)))
end

# By how much the innovation at sample i moves with the one l samples before, all others held fixed.
_one_impulse(q) = [(1.0, 0.0); fill((0.0, 0.0), q)]
_innovation_gain(eq, noise, y, u, e, i, l, δ, history) = try
    _probe_response(eq, noise, y, u, e, (; origin = i - l, history), i, δ)
catch err
    err isa Union{DomainError, OverflowError, DivideError} || rethrow()
    (NaN, true, 0.0)
end

# What is left of a large error after `h` samples, relative to its size, or the sample at which it left the range.
const _LARGE_PROBES = 40
function _large_probe(eq, noise, y, u, e, k, h, w, size, history)
    left = 0.0
    iszero(size) && return left, nothing
    for i in (k + 1):(k + h)
        response, lost, unit = try
            _probe_response(eq, noise, y, u, e, (; origin = k, history), i, size)
        catch err
            err isa InterruptException && rethrow()
            # So large an error may leave the range of a user function, which may fail there in any way.
            # That says nothing on the errors of the record.
            err isa OverflowError || return 0.0, nothing
            (Inf, false, 0.0)
        end
        (lost || isnan(response)) && return left, nothing
        isfinite(response) && isfinite(eltype(e)(size * response)) || return Inf, i
        history[i - k + 1] = (response, unit)
        # Once small, an error follows the gains of the record, see `_level_gain`.
        i >= k + w && all(j -> abs(first(history[j])) < 0.01, (i - k - w + 2):(i - k + 1)) && return 0.0, nothing
        i > k + h - w && (left = max(left, abs(response)))
    end
    return left, nothing
end
_lag_of_noise(t) = t.kind === :e ? t.lag : maximum(_lag_of_noise, t.args; init = 0)

# Test the inverse-noise recursion with an innovation impulse. Perturbing y
# instead would also perturb the deterministic lagged-output regressors.
function _noise_probe(m, d, e, steps)
    w, n = m.warmup, length(d)
    h = min(steps, n - w - 1)
    bad = findfirst(!isfinite, vec(e))
    isnothing(bad) || return (
        status = :diverged, peak_gain = Inf, tail_gain = Inf,
        level_gain = NaN, horizon = 0, first_invalid = bad,
    )
    h >= 2w || return (
        status = :short, peak_gain = NaN, tail_gain = NaN,
        level_gain = NaN, horizon = h, first_invalid = nothing,
    )
    eq = m.equations[1]
    peak = tail = 0.0
    T = eltype(e)
    # Follow the units of the output. An absolute floor would push a small
    # signal far outside the range where its noise terms were identified.
    largest = maximum(abs, e)
    δ = Float64(cbrt(eps(T))) * (iszero(largest) ? 1.0 : largest)
    noise = findall(_noise, eq.terms)
    # Only strictly past changes are read. Pre-impulse changes are zero.
    history = Vector{Tuple{Float64, Float64}}(undef, h + 1)
    history[1] = (1.0, 0.0)
    y = convert(typeof(e), d.y)
    u = convert(typeof(e), d.u)
    for k in unique([w + 1, (w + 1 + n - h) ÷ 2, n - h])
        g = (; origin = k, history)
        for i in (k + 1):(k + h)
            # Apply the same policy as prediction. Only recognized numerical
            # failures are reported. Mistakes in a callback surface.
            response, lost, unit = try
                _probe_response(eq, noise, y, u, e, g, i, δ)
            catch err
                err isa DomainError &&
                    return (
                    status = :invalid_domain, peak_gain = NaN, tail_gain = NaN,
                    level_gain = NaN, horizon = h, first_invalid = i,
                )
                err isa Union{OverflowError, DivideError} || rethrow()
                (Inf, false, 0.0)
            end
            isfinite(response) && isfinite(T(muladd(δ, response, Float64(e[1, i])))) ||
                return (
                status = :diverged, peak_gain = Inf, tail_gain = Inf,
                level_gain = NaN, horizon = h, first_invalid = i,
            )
            lost && return (
                status = :underresolved, peak_gain = NaN, tail_gain = NaN,
                level_gain = NaN, horizon = h, first_invalid = i,
            )
            history[i - k + 1] = (response, unit)
            gain = abs(response)
            peak = max(peak, gain)
            i > k + h - w && (tail = max(tail, gain))
        end
    end
    level = _level_gain(m, e, y, u, δ)
    if !all(_input_gain, eq.terms[noise])
        # Gains that follow an output or an innovation can let a large error grow where a small one dies out.
        for k in unique(round.(Int, range(w + 1, n - h; length = _LARGE_PROBES))), size in (-largest, largest)
            left, failed = _large_probe(eq, noise, y, u, e, k, h, w, size, history)
            isnothing(failed) || return (
                status = :diverged, peak_gain = Inf, tail_gain = Inf,
                level_gain = level, horizon = h, first_invalid = failed,
            )
            tail = max(tail, left)
        end
    end
    # An impulse can still be on its first swing at the end, on a short record or with slow zeros. If the gains are constant, their
    # growth per sample is exact and decides.
    swing = level^steps < 0.99 && all(t -> t.kind === :e, eq.terms[noise])
    return (;
        status = tail >= 0.99 && !swing || level >= 1 ? :persistent : :decayed, peak_gain = peak, tail_gain = tail,
        level_gain = level, horizon = h, first_invalid = nothing,
    )
end

"""
    innovation_check(model, experiment; steps=96)

Does a small error in the noise terms die out, or does it grow and spoil later predictions? This makes a small error at up to three samples of a recording and follows it for `steps` samples.

Returns the fields `status`, `peak_gain`, `tail_gain`, `level_gain`, `horizon` and `first_invalid`. `status` is

- `:decayed`: the error died out.
- `:persistent` or `:diverged`: it did not. Do not predict with these noise terms.
- `:short`: no answer. Take a longer recording, or set `steps` to at least twice the largest lag. `:underresolved` or `:invalid_domain`: no answer, try `steps=10`.

`peak_gain` and `tail_gain` are the largest size of the error during and at the end of the check, relative to its start. `level_gain` is its growth in one sample if the inputs stay as they are, the largest over the
recording. The check looks at one recording and proves nothing about others.
"""
function innovation_check(m::Model, d::Experiment; steps::Integer = 96)
    steps > 0 || throw(ArgumentError("steps must be positive"))
    length(m.equations) == 1 && any(_noise, m.equations[1].terms) ||
        throw(ArgumentError("expected one output and explicit lagged innovations"))
    return _noise_probe(m, d, innovations(m, d), Int(steps))
end

# Each experiment has its own causal residual history. In particular, zeros
# in the prefix are neither observations nor rows in the fitting objective.
# That holds for the first stages. The last one estimates these values, see `_els_filter`.
_els_weight(x, w, weighting) = weighting === :rows ? 1.0 : 1.0 / (length(x) - w)

function _els_loss(records, errors, w, weighting, cap)
    ss = mass = 0.0
    for (d, e) in zip(records, errors)
        weight = _els_weight(e, w, weighting)
        mass += (length(d) - w) * weight
        for i in (w + 1):length(d)
            v = Float64(e[1, i])
            ss += weight * abs2(v)
            if abs(v) > cap || !isfinite(ss)
                return (loss = Inf, innovation_change = Inf, record = d.id, first_invalid = i)
            end
        end
    end
    return (; loss = ss / mass, innovation_change = 0.0, record = nothing, first_invalid = nothing)
end

# Stack the scored samples with their weights. `norm` of the result does not
# underflow for small units, unlike a plain sum of squares.
_els_rows(xs, w, weighting) =
    reduce(vcat, [sqrt(_els_weight(x, w, weighting)) .* Float64.(vec(x)[(w + 1):end]) for x in xs])

# Change in the one-step predictions when the coefficients move by `change`
# and the regressors stay as they are. It has the units of the output,
# whatever the units of the inputs and coefficients.
function _els_shift(terms, change, ds, errors, w)
    moved = Equation(terms, change, collect(eachindex(terms)), -1, NaN, :specified, NamedTuple[])
    return map(ds, errors) do d, e
        y, u = convert(typeof(e), d.y), convert(typeof(e), d.u)
        shift = zero(e)
        for k in (w + 1):length(d)
            shift[1, k] = _evaleq(moved, y, u, e, k)
        end
        shift
    end
end

_els_equation(eq, c) =
    Equation(eq.terms, c, eq.selected, eq.rank, eq.condition, eq.stop, eq.path, eq.rank_range, eq.warnings)
_els_model(m, eq) = Model([eq], m.warmup, m.Ts, m.ynames, m.unames, m.yunits, m.uunits, m.availability, m.contemporaneous)

# Near the solution a refit can multiply an error by minus eighty. An iterate
# rounded to Float32 then never settles, so the iteration runs in Float64.
# Its fits must not decide a rank by the records, `_els_rank` does.
_els_wide(d::Experiment) = Experiment(
    Float64.(d.y), Float64.(d.u), d.Ts, d.id, d.ynames, d.unames,
    d.yunits, d.uunits, d.availability, d.timestamps, d.atol
)

_els_relative(change, e) = iszero(change) ? 0.0 : change / norm(e)

# The last step left the fraction r of the last correction, measured along
# it. On a linear map a step 1/(1-r) times as long would have left nothing.
# Keep full refits unless more than half of a full correction comes back
# with the opposite sign. If r >= 1 the secant gives no usable length.
function _els_step(step, r)
    step == 1 && r >= -0.5 && return 1.0
    return r < 1 ? min(1.0, step / (1 - r)) : step
end

# The second attempt halves a step, at most this many times, while it raises
# the RMS innovation by more than this factor.
const _ELS_GROWTH = 1.5
const _ELS_HALVINGS = 10
# The innovations of a solution are about as large as the residuals at the start,
# or smaller. A first attempt that has gone this far beyond them seldom converges,
# and the second attempt is the better use of the passes.
const _ELS_RUNAWAY = 100
# Running out of fewer passes than this says nothing about the refits.
const _ELS_ENOUGH = 10

# The regressor columns of the given terms, with the innovations as they are.
_els_columns(terms, ds, errors, w, weighting) =
    [_els_rows(_els_shift([t], [one(eltype(first(errors)))], ds, errors, w), w, weighting) for t in terms]

# An innovation times measured signals. An innovation of one gives the gain.
_one_innovation(t) = t.kind === :e || t.kind === :mul && count(_noise, t.args) == 1 &&
    all(a -> !_noise(a) || _one_innovation(a), t.args)
function _add_gain!(gains, t, c, y, u, w)
    l, unit = _lag_of_noise(t), ones(eltype(gains), size(y))
    for i in axes(gains, 2)
        gains[l, i] -= c * (t.kind === :e ? 1.0 : _evalterm(t, y, u, unit, w + i))
    end
    return
end

# The last stage of `ELS`. The innovations before a record are unknown. Zeros there leave an error that dies out like the
# noise model does and comes again in every record, so more records do not average it out. Take them as unknown, with the variance s^2 of
# all others, and estimate the last q innovations before each sample from what came before it: a Kalman filter whose
# state they are. The next innovation then has the variance s^2*F with a known F >= 1. That gives the exact likelihood of the outputs after the
# first ones, and this stage maximizes it.
#
# The unknown innovations are not independent of the first outputs, which hold them, nor of an input that a controller has moved in answer. Without this
# link the terms of the process are biased, more so with many records. It is the same for all records of one experiment, whatever the
# controller is. So their mean is linear in the regressors of the first prediction, with coefficients that are estimated too, see `_start_links`, and
# so is the share of their variance that this leaves.
struct _Filtered
    v::Vector{Float64}              # innovations
    F::Vector{Float64}
    X::Matrix{Float64}              # regressors, with the estimated lags
    lags::Matrix{Float64}           # the estimates, as innovations of the record
end
# The regressors without noise terms, one column for each prediction. They are the same in every run of the filter.
function _els_fixed(terms, y, u, w)
    fixed, none = zeros(length(terms), size(y, 2) - w), zero(y)
    for (j, t) in enumerate(terms)
        _noise(t) && continue
        for i in axes(fixed, 2)
            fixed[j, i] = _evalterm(t, y, u, none, w + i)
        end
    end
    return fixed
end
# `start` holds the means of the innovations before the first prediction, the last one first, and `share` what is left of their variances.
function _els_filter(eq, b, y, u, w, start, share, size_of_errors, fixed = _els_fixed(eq.terms, y, u, w); regressors = true)
    n, p, q, terms = size(y, 2) - w, length(b), length(start), eq.terms
    noise = findall(_noise, terms)
    direct, others = filter(j -> _one_innovation(terms[j]), noise), filter(j -> !_one_innovation(terms[j]), noise)
    m, h, Ph, P, C, known = copy(start), zeros(q), zeros(q), diagm(share), zeros(q, q), false
    e, lags, unit = zeros(1, size(y, 2)), zeros(1, size(y, 2)), ones(1, size(y, 2))
    out = _Filtered(zeros(n), ones(n), zeros(regressors ? n : 0, p), lags)
    moving = [_noise(t) for t in terms]
    for i in 1:n
        k = w + i
        for l in 1:q
            e[1, k - l] = m[l]
        end
        v = y[1, k]
        for j in 1:p
            x = moving[j] ? _evalterm(terms[j], y, u, e, k) : fixed[j, i]
            regressors && (out.X[i, j] = x)
            v -= b[j] * x
        end
        if known
            for l in q:-1:2
                m[l] = m[l - 1]
            end
            m[1] = v
        else
            fill!(h, 0.0)
            for j in direct
                h[_lag_of_noise(terms[j])] += b[j] * (terms[j].kind === :e ? 1.0 : _evalterm(terms[j], y, u, unit, k))
            end
            isempty(others) || for l in 1:q
                δ, up, down = 1.0e-3size_of_errors, 0.0, 0.0
                e[1, k - l] = m[l] + δ
                for j in others
                    up += b[j] * _evalterm(terms[j], y, u, e, k)
                end
                e[1, k - l] = m[l] - δ
                for j in others
                    down += b[j] * _evalterm(terms[j], y, u, e, k)
                end
                e[1, k - l] = m[l]
                h[l] += (up - down) / 2δ
            end
            mul!(Ph, P, h)
            f = 1 + dot(h, Ph)
            if !(f >= 1 - 1.0e-6)
                # Large gains of products have rounded the variances away. There is no likelihood at these coefficients.
                fill!(out.v, NaN)
                return out
            end
            f = max(f, 1.0)
            out.F[i] = f
            # The best estimates of the lags and of this innovation, which is the first lag of the next sample.
            for l in q:-1:2
                m[l] = m[l - 1] + Ph[l - 1] * v / f
            end
            m[1] = v / f
            for c in 1:(q - 1), r in 1:(q - 1)
                C[r + 1, c + 1] = P[r, c] - Ph[r] * Ph[c] / f
            end
            C[1, 1] = 1 - 1 / f
            for l in 1:(q - 1)
                C[1, l + 1] = C[l + 1, 1] = -Ph[l] / f
            end
            copyto!(P, C)
            known = maximum(abs, P) < 1.0e-14
        end
        lags[1, k] = m[1]
        out.v[i] = v
    end
    return out
end

# What the start of a record can depend on, one row for each record: one, the regressors of the first prediction without noise terms, and all
# readings before it that a later one uses. A lag list with holes, such as `Y(4)` alone, reads outputs later that hold the unknown innovations too.
# They come as independent directions, each with the mean zero and the size one over the records, so the squares of the links add up to the share of the
# variance that they explain. The readings themselves can be nearly alike, and then only their small differences tell of the start. The ones stand for the
# mean of the unknown innovations over the records, which is in the means of the regressors too. A single record leaves nothing.
function _start_links(terms, ys, us, w)
    R, plain = length(ys), _start_terms(terms, size(first(us), 1))
    R == 1 && return zeros(R, 0)
    first_ = reduce(vcat, [[Float64(_evalterm(t, y, u, zero(y), w + 1)) for t in plain]' for (y, u) in zip(ys, us)])
    all(isfinite, first_) || return zeros(R, 0)
    means = vec(sum(first_; dims = 1)) ./ R
    sizes = [norm(c .- m) / sqrt(R) for (c, m) in zip(eachcol(first_), means)]
    kept = findall(j -> sizes[j] > 1.0e-9maximum(abs, @view first_[:, j]; init = 0.0), eachindex(sizes))
    isempty(kept) && return ones(R, 1)
    U, S, _ = svd((first_[:, kept] .- means[kept]') ./ sizes[kept]')
    return [ones(R) sqrt(R) .* U[:, S .> 1.0e-9S[1]]]
end
const _ELS_USUAL_SHARE = -2.0
function _start_terms(terms, inputs)
    deepest(kind, channel) = maximum(t -> maximum(_lags_in(t, kind, channel); init = 0), terms; init = 0)
    return unique([filter(!_noise, terms); [Y(l) for l in 1:deepest(:y, 1)]; [U(l, c) for c in 1:inputs for l in 1:deepest(:u, c)]])
end

# The share of the variance goes from one to zero as t goes from minus to plus infinity.
_share(t) = 1 / (1 + exp(t))
# The innovations of one record with their derivatives by all unknowns, both over sqrt(F), and those of log(F).
struct _Sloped
    f::_Filtered
    r::Vector{Float64}
    G::Matrix{Float64}
    L::Matrix{Float64}
end
# Column j of `moves` is a small change of all coefficients, the one that belongs to `steps[j]` of unknown j.
function _els_slopes(eq, b, y, u, w, start, shares, links, size_of_errors, moves, steps, fixed; central = false)
    run(b, start, t = shares) = _els_filter(eq, b, y, u, w, start, isempty(t) ? ones(length(start)) : _share.(t), size_of_errors, fixed; regressors = false)
    f = run(b, start)
    n, p, q, d = length(f.v), length(b), length(start), length(links)
    G, L = zeros(n, p + q * d + length(shares)), zeros(n, p + q * d + length(shares))
    for j in 1:p
        move = @view moves[:, j]
        up, down = run(b .+ move, start), central ? run(b .- move, start) : f
        width = central ? 2steps[j] : steps[j]
        for i in 1:n
            G[i, j] = (up.v[i] - down.v[i]) / width / sqrt(f.F[i])
            L[i, j] = (log(up.F[i]) - log(down.F[i])) / width
        end
    end
    for l in 1:q
        moved = copy(start)
        moved[l] += 0.01size_of_errors
        up = run(b, moved)
        for i in 1:n, z in 1:d
            G[i, p + (l - 1) * d + z] = (up.v[i] - f.v[i]) / (moved[l] - start[l]) / sqrt(f.F[i]) * size_of_errors * links[z]
        end
    end
    for l in eachindex(shares)
        moved = copy(shares)
        moved[l] += 1.0e-4
        up = run(b, start, moved)
        for i in 1:n
            G[i, p + q * d + l] = (up.v[i] - f.v[i]) / (moved[l] - shares[l]) / sqrt(f.F[i])
            L[i, p + q * d + l] = (log(up.F[i]) - log(f.F[i])) / (moved[l] - shares[l])
        end
    end
    return _Sloped(f, f.v ./ sqrt.(f.F), G, L)
end

const _ELS_EDGE = 3.0
# The likelihood of the records as a function of the unknowns x: first z, then for each innovation before the record its links in units of
# the innovations, and what they leave of its variance.
#
# The coefficients are base+directions*z. The unknowns z move the predictions in independent directions, each by about the size of all innovations. On a
# high level of the output, such as a temperature in kelvin, the constant and the lags are nearly alike, and
# what a single coefficient does would drown in the rounding of differences.
struct _Likelihood{E}
    eq::E
    ys::Vector{Matrix{Float64}}
    us::Vector{Matrix{Float64}}
    w::Int
    p::Int                           # number of coefficients
    q::Int                           # number of innovations before the first prediction that count
    d::Int                           # number of links of each
    links::Matrix{Float64}
    base::Vector{Float64}
    directions::Matrix{Float64}
    # Priors bind the links and shares if there are few records: the links explain at most about as much as one
    # innovation has, their mean over the records is as small as that of so many innovations, and most of the variance is left. With one record there is neither.
    prior::Vector{Float64}
    tied::Vector{Float64}
    rows::Vector{Int}                # of each record
    weights::Vector{Float64}         # of the records, with the mean one
    size_of_errors::Float64
    plain::Bool                      # no noise term but plain lags such as E(1)
    fixed::Union{Nothing, Vector{Matrix{Float64}}} # see `_els_fixed`, nothing if a function failed
    failure::Base.RefValue{Any}      # the last error of a user function
end
function _Likelihood(eq, b, known, ys, us, w, weighting, size_of_errors)
    p, q = length(b), maximum(_lag_of_noise, eq.terms)
    links = _start_links(known, ys, us, w)
    d = size(links, 2)
    shares = d == 0 ? 0 : q
    prior = [zeros(p + q * d); fill(_ELS_USUAL_SHARE, shares)]
    tied = [zeros(p); repeat([i == 1 ? length(ys) : d - 1 for i in 1:d], shares); fill(1 / 9, shares)]
    rows = [size(y, 2) - w for y in ys]
    weights = weighting === :rows ? ones(length(ys)) : sum(rows) ./ length(ys) ./ rows
    plain = all(t -> t.kind === :e, filter(_noise, eq.terms))
    failure = Ref{Any}(nothing)
    fixed = _note_failure(() -> [_els_fixed(eq.terms, y, u, w) for (y, u) in zip(ys, us)], failure)
    return _Likelihood(
        eq, ys, us, w, p, q, d, links, copy(b), Matrix(1.0I, p, p), prior, tied, rows, weights, size_of_errors, plain, fixed, failure
    )
end
_note_failure(f, failure) = try
    f()
catch err
    err isa Union{InterruptException, OutOfMemoryError, StackOverflowError} && rethrow()
    failure[] = err
    nothing
end

# The parts of x in their own units: the coefficients, the means of the innovations before record r, and the logits of their shares of the variance.
_coefficients_at(L, x) = L.base .+ L.directions * @view(x[1:L.p])
_start_at(L, x, r) = [L.size_of_errors * dot(@view(L.links[r, :]), @view(x[(L.p + (l - 1) * L.d + 1):(L.p + l * L.d)])) for l in 1:L.q]
_share_logits_at(L, x) = x[(L.p + L.q * L.d + 1):end]

# Beyond the edge of invertibility the likelihood goes on, and the mirror image of a noise model is nearly as likely. Stay inside. With little data the
# highest value often lies on the edge itself, where the noise model differences the data. A weak prior, for a single lag (1-c^2)^1.5,
# keeps the maximum off the edge. On a long record it moves nothing.
function _companion(L, b)
    companion = diagm(-1 => ones(L.q - 1))
    for (c, t) in zip(b, L.eq.terms)
        t.kind === :e && (companion[1, t.lag] -= c)
    end
    return companion
end
function _is_invertible(L, x)
    L.plain || return true
    companion = _companion(L, _coefficients_at(L, x))
    return all(isfinite, companion) && maximum(abs, eigvals(companion)) < 1
end
function _edge_penalty(L, b)
    L.plain || return 0.0
    companion = _companion(L, b)
    return -_ELS_EDGE * log(max(floatmin(), det(I - kron(companion, companion))))
end
# Half its derivatives by all unknowns.
function _edge_slope(L, x)
    g, b = zeros(L.p), _coefficients_at(L, x)
    L.plain && for (j, t) in enumerate(L.eq.terms)
        t.kind === :e || continue
        c = copy(b)
        c[j] += 1.0e-6
        up = _edge_penalty(L, c)
        c[j] = b[j] - 1.0e-6
        g[j] = (up - _edge_penalty(L, c)) / 4.0e-6
    end
    return [L.directions' * g; zeros(length(x) - L.p)]
end

# Run the filter at x. `fit` is minus twice the logarithm of the likelihood with the best variance, and `value` adds the priors. Nothing where
# there is no likelihood.
function _likelihood_at(L, x)
    !isnothing(L.fixed) && _is_invertible(L, x) || return nothing
    b, shares = _coefficients_at(L, x), L.d == 0 ? ones(L.q) : _share.(_share_logits_at(L, x))
    fs = _note_failure(L.failure) do
        [_els_filter(L.eq, b, y, u, L.w, _start_at(L, x, r), shares, L.size_of_errors, L.fixed[r]) for (r, (y, u)) in enumerate(zip(L.ys, L.us))]
    end
    (isnothing(fs) || !all(f -> all(isfinite, f.v) && all(isfinite, f.X), fs)) && return nothing
    loss, logs, N = 0.0, 0.0, sum(L.rows)
    for (c, f) in zip(L.weights, fs), i in eachindex(f.v)
        loss += c * f.v[i]^2 / f.F[i]
        logs += c * log(f.F[i])
    end
    fit = N * log(loss) + logs
    return (; fs, loss, fit, value = fit + sum(L.tied .* (x .- L.prior) .^ 2) + _edge_penalty(L, b))
end

# Independent directions of the predictions, for `_Likelihood`. False if a regressor is empty.
function _turn_directions!(L, now)
    X = reduce(vcat, [sqrt(c) .* f.X ./ sqrt.(f.F) for (c, f) in zip(L.weights, now.fs)])
    lengths = [norm(x) for x in eachcol(X)]
    all(x -> isfinite(x) && x > 0, lengths) || return false
    same = Matrix(1.0I, L.p, L.p)
    R = size(X, 1) < L.p ? same : qr!(X ./ lengths').R
    # Terms that are the same within rounding keep directions of their own.
    minimum(abs, diag(R)) > 1.0e-10 || (R = same)
    L.directions .= (UpperTriangular(R) \ I) ./ lengths .* sqrt(now.loss)
    return true
end

# Steps of z for the differences, each a small part of all innovations.
_difference_steps(L, now) = cbrt(eps()) * sqrt(now.loss) ./
    sqrt.(vec(sum(c .* sum(abs2, f.X * L.directions ./ sqrt.(f.F); dims = 1) for (c, f) in zip(L.weights, now.fs))))
function _differentiate(L, x, steps; central = false)
    b, shares = _coefficients_at(L, x), _share_logits_at(L, x)
    slopes = _note_failure(L.failure) do
        [
            _els_slopes(L.eq, b, y, u, L.w, _start_at(L, x, r), shares, L.links[r, :], L.size_of_errors, L.directions .* steps', steps, L.fixed[r]; central)
                for (r, (y, u)) in enumerate(zip(L.ys, L.us))
        ]
    end
    return isnothing(slopes) || !all(s -> all(isfinite, s.G) && all(isfinite, s.L), slopes) ? nothing : slopes
end
# Half the derivatives of the value by all unknowns, and Fisher's information.
function _derivatives(L, x, slopes, level)
    gradient, information = L.tied .* (x .- L.prior) .+ _edge_slope(L, x), diagm(L.tied)
    for (c, s) in zip(L.weights, slopes)
        gradient .+= c .* (s.G' * s.r ./ level .+ s.L' * (1 .- s.r .^ 2 ./ level) ./ 2)
        information .+= c .* (s.G' * s.G ./ level .+ s.L' * s.L ./ 2)
    end
    return gradient, information
end

# The covariance of all unknowns, of which the coefficients come first. Fisher's information is an average over records like
# these. With little data the curvature at the maximum is the better guide. The second matrix says what the records tell alone, without the priors on the links.
# If a needless lag has an effect only through the start, these priors would make it look well determined.
function _covariance_at(L, x, now, steps)
    (; p, q, d) = L
    slopes = _differentiate(L, x, steps; central = true)
    isnothing(slopes) && return fill(NaN, p, p), fill(NaN, p, p)
    variance = sum(f -> sum(i -> f.v[i]^2 / f.F[i], eachindex(f.v)), now.fs) / max(1, sum(L.rows) - p)
    inner = diagm(L.tied)
    # With weights the products of the slopes do not have the size of the curvature.
    extra = zero(inner)
    for (c, s) in zip(L.weights, slopes)
        part = s.G' * s.G ./ variance .+ s.L' * s.L ./ 2
        inner .+= c .* part
        extra .+= (c^2 - c) .* part
    end
    curvature = _curvature_at(L, x, steps, inner, variance)
    isnothing(curvature) || (inner = curvature)
    C = _inverse_curvature(L, inner, extra)
    links = (p + 1):(p + q * d)
    return C, d == 0 ? C : _inverse_curvature(L, inner .- diagm([zeros(p); 0.999 .* L.tied[links]; zeros(length(x) - p - q * d)]), extra)
end
# The second derivatives by differences of the first. Nothing if rounding spoils them or they show no maximum. `information` gives the sizes of the steps.
function _curvature_at(L, x, steps, information, variance)
    (; p, q, d) = L
    # The links enter the innovations linearly, so the curvature along them is known. Take differences along the others only.
    sizes, seen = sqrt.(diag(information)), copy(information)
    others, linked = [1:p; (p + q * d + 1):length(x)], (p + 1):(p + q * d)
    for j in others
        sides = map((1, -1)) do side
            z = copy(x)
            z[j] += side * 1.0e-2 / sizes[j]
            moved = _is_invertible(L, z) ? _differentiate(L, z, steps) : nothing
            isnothing(moved) ? nothing : first(_derivatives(L, z, moved, variance))
        end
        seen[:, j] .= any(isnothing, sides) ? NaN : (sides[1] .- sides[2]) .* sizes[j] ./ 2.0e-2
    end
    seen[others, linked] .= seen[linked, others]'
    # The two halves of the matrix come from different differences. If they disagree, rounding has taken over.
    clean = all(isfinite, seen) && maximum(abs, (seen .- seen') ./ sizes ./ sizes') < 0.1
    seen = (seen .+ seen') ./ 2
    return clean && isposdef(Symmetric(seen ./ sizes ./ sizes')) ? seen : nothing
end
# The covariance of the coefficients from the curvature of all unknowns.
function _inverse_curvature(L, curvature, extra)
    p = L.p
    scale = sqrt.(max.(diag(curvature), 0.0))
    half = try
        inv(cholesky(Symmetric(curvature ./ scale ./ scale'))) ./ scale ./ scale'
    catch
        return fill(Inf, p, p)
    end
    C = L.directions * (half * (curvature .+ extra) * half)[1:p, 1:p] * L.directions'
    # Two signals that are the same leave a combination without any information. Rounding can make its variance negative.
    any(<(0), diag(C)) && return fill(Inf, p, p)
    return (C .+ C') ./ 2
end

# Maximize the likelihood from the coefficients b, with steps that have to raise it. The start can depend on the terms in `known`. `noted` adds a pass to the trace.
function _els_likelihood(eq, b, known, ys, us, w, weighting, maxiter, tol, size_of_errors, noted)
    L = _Likelihood(eq, b, known, ys, us, w, weighting, size_of_errors)
    p, N = L.p, sum(L.rows)
    x = copy(L.prior)
    now = _likelihood_at(L, x)
    isnothing(now) && return _likelihood_result(L, x, :diverged, now)
    now.loss > 0 || return _perfect_result(L, x, now)
    _turn_directions!(L, now) || return _likelihood_result(L, x, :maxiter, now)
    rounding = p * eps() * sqrt(sum(c * sum(abs2, @view y[1, (w + 1):end]) for (c, y) in zip(L.weights, ys)))
    last_pass = nothing
    for _ in 1:maxiter
        now.loss > 0 || return _perfect_result(L, x, now)
        steps = _difference_steps(L, now)
        all(isfinite, steps) || return _likelihood_result(L, x, :maxiter, now)
        slopes = _differentiate(L, x, steps)
        isnothing(slopes) && return _likelihood_result(L, x, :diverged, now)
        gradient, information = _derivatives(L, x, slopes, now.loss / N)
        scale = sqrt.(diag(information))
        all(v -> isfinite(v) && v > 0, scale) && all(isfinite, gradient) && all(isfinite, information) ||
            return _likelihood_result(L, x, :maxiter, now)
        curvature = _next_curvature(last_pass, gradient, information)
        # Differences give the derivatives, so no step gets below their own rounding.
        limit = max(tol, 1.0e-9, rounding / sqrt(now.loss))
        (; best, tried, step, move, effect, whole) = _step_uphill(L, x, now, gradient, information, curvature, scale, limit)
        # Differences leave a little noise in the slopes. So close to the maximum the steps can stop shrinking before they reach the limit.
        last_whole = isnothing(last_pass) ? Inf : last_pass.whole
        done = effect <= limit || whole <= 1.0e-6 && (isnothing(best) || whole > last_whole / 2)
        done && (effect = min(effect, whole))
        if !done && isnothing(best) && curvature !== information
            # A curvature gone wrong gets one new beginning.
            last_pass = (; last_pass..., curvature = nothing)
            continue
        end
        change = done ? effect : isnothing(best) ? Inf : _innovation_change(L, best, now) / step
        next = done || isnothing(best) ? x : x .+ step .* move
        reason = done || !isnothing(best) ? :continue : isnothing(tried) ? :diverged : :maxiter
        noted(;
            loss = now.loss / sum(c * n for (c, n) in zip(L.weights, L.rows)), innovation_change = change, parameter_change = effect, step = done || isnothing(best) ? 0.0 : step,
            coefficients = _coefficients_at(L, next), limit, reason
        )
        done && return _settled_result(L, x, now, steps)
        isnothing(best) && return _likelihood_result(L, x, reason, now)
        last_pass = (; curvature, gradient, move = step .* move, whole)
        x, now = next, best
    end
    return _likelihood_result(L, x, :maxiter, now)
end
_likelihood_result(L, x, reason, now; more...) =
    (; b = _coefficients_at(L, x), unknowns = [_coefficients_at(L, x); x[(L.p + 1):end]], reason, failure = L.failure[], now, more...)
# The covariance takes many runs of the filter, and only the best of several starts needs it.
_settled_result(L, x, now, steps) = _likelihood_result(L, x, :converged, now; covariance = () -> _covariance_at(L, x, now, steps))
_perfect_result(L, x, now) = _likelihood_result(L, x, :converged, now; covariance = () -> (zeros(L.p, L.p), zeros(L.p, L.p)))

# Fisher's information starts the matrix of second derivatives, and every step corrects it (BFGS).
function _next_curvature(last_pass, gradient, information)
    (isnothing(last_pass) || isnothing(last_pass.curvature)) && return information
    (; curvature, move) = last_pass
    turn, along = gradient - last_pass.gradient, curvature * move
    rise = dot(turn, move)
    return rise > 1.0e-8dot(move, along) ? curvature .- along * along' ./ dot(move, along) .+ turn * turn' ./ rise : information
end

# Look for a step that raises the likelihood. `effect` is what the full `move` changes in the innovations, relative to their size, `whole` the same
# without damping, and `step` the part of the move that led to `best`.
function _step_uphill(L, x, now, gradient, information, curvature, scale, limit)
    H, best, tried, step, move, effect = Symmetric(curvature ./ scale ./ scale'), nothing, nothing, 1.0, zero(x), Inf
    whole = NaN
    # A direction that the record hardly determines gets a shorter step by a small addition to the diagonal.
    for damping in (0.0, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 100.0)
        K = cholesky(H + damping * I; check = false)
        issuccess(K) || continue
        move, step = -(K \ (gradient ./ scale)) ./ scale, 1.0
        effect = sqrt(max(0.0, dot(move, information * move)) / sum(L.rows))
        isfinite(effect) || continue
        # The first is the complete step.
        isnan(whole) && (whole = effect)
        effect <= limit && break
        while step >= 1 / 16
            tried = _likelihood_at(L, x .+ step .* move)
            # At the maximum rounding decides which value is higher. The slopes know better there.
            !isnothing(tried) && (effect <= 1.0e-5 || tried.value <= now.value + 1.0e-4step * dot(gradient, move) + 64eps() * abs(now.value)) && (best = tried; break)
            step /= 2
        end
        isnothing(best) || break
    end
    return (; best, tried, step, move, effect, whole)
end
# Between two places, relative to the size of the innovations.
_innovation_change(L, new, old) =
    sqrt(sum(c * sum(abs2, f.v ./ sqrt.(f.F) .- g.v ./ sqrt.(g.F)) for (c, f, g) in zip(L.weights, new.fs, old.fs)) / old.loss)

# How much do later inputs add to what the filter can know about the unknown innovations before a record? The likelihood takes them for unrelated.
# But a periodic input shows its phase after a while, and with it where the process was. The starts themselves are too few to tell. So start
# the recursion with zeros at many samples of the records, as after a gap, and explain the innovations before it by what the filter knows, without and with
# the inputs that follow. In a loop these answer the outputs, which it knows too, so they add nothing. The result is a share of the variance, or
# nothing if there are too few samples to look.
const _ELS_AHEAD = (10, 5, 3)
function _els_told(terms, b, ys, us, lags, w, q)
    channels = filter(c -> any(t -> !isempty(_lags_in(t, :u, c)), terms), axes(first(us), 1))
    isempty(channels) && return 0.0
    known_terms = _start_terms(terms, size(first(us), 1))
    before(ahead) = 1 + length(known_terms) + ahead
    starts(ahead) = [(r, k) for r in eachindex(ys) for k in (w + q + 1):(size(ys[r], 2) - ahead)]
    # Look less far ahead if there are few samples. Each regressor needs ten rows, and the scatter of the result, sqrt(2*later)/rows, a third of the limit.
    enough(ahead) = (later = ahead * length(channels); length(starts(ahead)) >= max(10(before(ahead) + later), 3sqrt(2later) / _ELS_TOLD))
    i = findfirst(enough, _ELS_AHEAD)
    isnothing(i) && return nothing
    ahead = _ELS_AHEAD[i]
    known, later, places = before(ahead), ahead * length(channels), starts(ahead)
    places = places[1:cld(length(places), 3000):end]
    M, sought = zeros(length(places), known + later), zeros(length(places), q)
    # The innovations after each new start. All before it stay zero.
    e = zeros(1, maximum(y -> size(y, 2), ys))
    for (i, (r, k)) in enumerate(places)
        y, u = ys[r], us[r]
        sought[i, :] .= @view lags[r][1, k:-1:(k - q + 1)]
        M[i, 1] = 1
        for (j, t) in enumerate(known_terms)
            M[i, 1 + j] = _evalterm(t, y, u, e, k + 1)
        end
        for j in 1:ahead
            e[1, k + j] = y[1, k + j] - sum(b[a] * _evalterm(terms[a], y, u, e, k + j) for a in eachindex(b))
            M[i, 1 + length(known_terms) + j] = e[1, k + j]
            for (a, c) in enumerate(channels)
                M[i, known + (a - 1) * ahead + j] = u[c, k + j]
            end
        end
        e[1, (k + 1):(k + ahead)] .= 0
    end
    all(isfinite, M) || return nothing
    # The variance that is left, with the rows less the rank.
    function left(X)
        F = qr!(X ./ max.(floatmin(), [norm(x) for x in eachcol(X)])', ColumnNorm())
        rank_ = count(>(1.0e-8abs(F.R[1, 1])), abs.(diag(F.R)))
        return [sum(abs2, @view (F.Q' * x)[(rank_ + 1):end]) / (size(X, 1) - rank_) for x in eachcol(sought)]
    end
    return maximum(1 .- left(M) ./ max.(left(M[:, 1:known]), floatmin()))
end

# A start that owes nothing to the refits. For a given noise model a regression of the filtered signals gives the other coefficients. So try a few zeros for
# the shortest plain noise lag, and take the one with the smallest innovations. What dies out from before a record is taken out of all columns.
const _ELS_ZEROS = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
# Divide by 1-root*q^-lag, and take out what fades from each of the first `lag` rows.
function _els_unwind!(x::AbstractVector{Float64}, root::Float64, lag::Int)
    n = length(x)
    @inbounds for k in (lag + 1):n
        x[k] += root * x[k - lag]
    end
    @inbounds for first_ in 1:min(lag, n)
        top = below = 0.0
        fade = 1.0
        for k in first_:lag:n
            top += fade * x[k]; below += fade^2; fade *= root
            fade < 1.0e-20 && break
        end
        fade = top / below
        for k in first_:lag:n
            x[k] -= fade; fade *= root
            abs(fade) <= 1.0e-20abs(top) && break
        end
    end
    return x
end
function _els_scan(terms, ds, w, weighting)
    plain, rest = findall(t -> t.kind === :e, terms), findall(!_noise, terms)
    (isempty(plain) || isempty(rest)) && return nothing
    noise = argmin(j -> terms[j].lag, plain)
    lag = terms[noise].lag
    signals = [_els_rows([d.y for d in ds], w, weighting) reduce(hcat, _els_columns(terms[rest], ds, [zeros(size(d.y)) for d in ds], w, weighting))]
    all(isfinite, signals) || return nothing
    ends = cumsum([size(d.y, 2) - w for d in ds])
    found, least = nothing, Inf
    for root in _ELS_ZEROS
        x = copy(signals)
        for (i, last_) in enumerate(ends), column in eachcol(x)
            _els_unwind!(view(column, (i == 1 ? 1 : ends[i - 1] + 1):last_), root, lag)
        end
        sizes = [norm(c) for c in eachcol(x)]
        all(v -> isfinite(v) && v > 0, sizes) || continue
        y, X = x[:, 1], x[:, 2:end] ./ sizes[2:end]'
        b = qr(X, ColumnNorm()) \ y
        all(isfinite, b) || continue
        loss = sum(abs2, y .- X * b)
        loss < least || continue
        least, found = loss, zeros(length(terms))
        found[rest] .= b ./ sizes[2:end]
        found[noise] = -root
    end
    return found
end

# Two starts: the solution with zeros before each record, and the same with the noise terms of pure sensor noise. In a step test of a
# process with two poles the likelihood can have several maxima. Keep the highest. In a loop around a slow process the refits can settle on a wrong
# solution, and both starts with them. If the third start is more likely after three passes than what the others reached, go on from there too.
function _els_start(m, ds, known, zero_start, solver, weighting, trace, compare)
    eq, w = only(m.equations), m.warmup
    # A plant that is off, at zero or at some level, says nothing about the coefficients. It would only make the noise of the others look smaller.
    stands(x) = all(c -> all(==(first(c)), c), eachrow(x))
    still = [all(iszero, @view e[1, (w + 1):end]) || stands(d.y) && stands(d.u) for (e, d) in zip(zero_start, ds)]
    if any(still) && !all(still)
        r = _els_start(m, ds[.!still], known, zero_start[.!still], solver, weighting, trace, compare)
        r.reason === :converged || return r
        q, rest = maximum(_lag_of_noise, eq.terms), Iterators.Stateful(r.errors)
        errors = [s ? _unless_error(() -> _els_filter(eq, r.b, d.y, d.u, w, zeros(q), zeros(q), 1.0).lags, zeros(size(d.y))) : popfirst!(rest) for (s, d) in zip(still, ds)]
        return (; r..., errors)
    end
    ys, us = [d.y for d in ds], [d.u for d in ds]
    starts = [eq.coefficients]
    sensor = copy(eq.coefficients)
    for (j, t) in enumerate(eq.terms)
        t.kind === :e || continue
        i = findfirst(s -> s.kind === :y && s.lag == t.lag, eq.terms)
        sensor[j] = isnothing(i) ? 0.0 : -eq.coefficients[i]
    end
    sensor == eq.coefficients || push!(starts, sensor)
    size_of_errors = norm(reduce(vcat, [@view e[1, (w + 1):end] for e in zero_start])) / sqrt(sum(e -> length(e) - w, zero_start))
    passes = [NamedTuple[] for _ in starts]
    climb(b, maxiter, list) = _els_likelihood(eq, copy(b), known, ys, us, w, weighting, maxiter, solver.tol, size_of_errors, (; kw...) -> push!(list, NamedTuple(kw)))
    results = NamedTuple[climb(b, solver.maxiter, list) for (b, list) in zip(starts, passes)]
    settled() = filter(i -> results[i].reason === :converged, eachindex(results))
    highest(good) = minimum(i -> results[i].now.value, good; init = Inf)
    third = _unless_error(() -> _els_scan(eq.terms, ds, w, weighting), nothing)
    if !isnothing(third)
        there = climb(third, min(3, solver.maxiter), NamedTuple[]).now
        if !isnothing(there) && there.value < highest(settled()) - 1.0e-6
            push!(passes, NamedTuple[])
            push!(results, climb(third, solver.maxiter, last(passes)))
        end
    end
    good = settled()
    # If two reach the same maximum, rounding must not choose between them.
    lowest = highest(good)
    i = something(findfirst(i -> i in good && results[i].now.value <= lowest + 1.0e-6, eachindex(results)), 1)
    r = results[i]
    for x in passes[i]
        push!(
            trace, (;
                iteration = length(trace) + 1, x.loss, x.innovation_change, record = nothing, first_invalid = nothing, x.parameter_change, update = :likelihood,
                x.step, rank = eq.rank, condition = eq.condition, x.coefficients, tolerance = solver.tol, x.limit, maxiter = solver.maxiter, x.reason,
            )
        )
    end
    isempty(passes[i]) || (trace[end] = (; trace[end]..., reason = r.reason))
    r.reason === :converged || return (; r.reason, r.failure)
    compare || return (; r.b, r.reason, errors = [f.lags for f in r.now.fs], covariance = fill(NaN, length(r.b), length(r.b)), r.now.fit)
    X = reduce(vcat, [sqrt(_els_weight(d.y, w, weighting)) .* f.X ./ sqrt.(f.F) for (d, f) in zip(ds, r.now.fs)])
    size_ = sqrt(sum(_els_weight(d.y, w, weighting) * sum(abs2.(f.v) ./ f.F) for (d, f) in zip(ds, r.now.fs)))
    told = length(ds) < _ELS_FEW ? 0.0 : _unless_error(() -> _els_told(eq.terms, r.b, ys, us, [f.lags for f in r.now.fs], w, maximum(_lag_of_noise, eq.terms)), nothing)
    covariance, alone = r.covariance()
    return (; r.b, r.reason, errors = [f.lags for f in r.now.fs], covariance, alone, X, size = size_, r.now.fit, told)
end

# From this number of records on, and from this share of the variance on, inputs that tell of the start count as a fault of the standard errors.
const _ELS_FEW = 5
const _ELS_TOLD = 0.05

# If the orders are too high, or an input has almost no effect, a factor of the noise terms can cancel against one of
# the other terms. The predictions then hardly depend on it, and its coefficients can be anything. A model with one lag less then
# describes the records nearly as well.
#
# A lag of small effect passes that test too, with coefficients that are well determined. So one of two signs has to come first.
#
# The noise coefficients look loose: their standard errors stay large beside those of a regression, 1/sqrt(rows),
# however long the record is. Measure them by what they do to the predictions, in units of the innovations. Take the worst
# combination of the terms with the same innovation: a single coefficient depends on where its channels have
# their zero, since that of `E(1)` beside `U(1)*E(1)` is a value extrapolated to an input of zero.
#
# Or the last lag contradicts itself: its coefficients look precise and far from zero, so by the errors the record needs them far
# more than it does. In a right model the two agree but for a factor, and for chance if the lag has no effect.
# The limits are from simulations.
const _ELS_LOOSE = 0.1
const _ELS_INFLATED = 2.2
const _ELS_CLEARLY = 3
const _ELS_CONTRADICTION = 2
const _ELS_CHANCE = 3
function _els_looseness(covariance, noise, factor, size_of_errors)
    C = covariance[noise, noise]
    all(isfinite, C) || return any(isinf, C) ? Inf : NaN
    return sqrt(max(0.0, eigmax(Symmetric(factor * C * factor')))) / size_of_errors
end
function _els_loose(terms, covariance, X, size_of_errors)
    noise = findall(_noise, terms)
    limit = max(_ELS_LOOSE, _ELS_INFLATED / sqrt(size(X, 1)))
    return any(unique(_lag_of_noise.(terms[noise]))) do lag
        same = filter(j -> _lag_of_noise(terms[j]) == lag, noise)
        _els_looseness(covariance, same, Matrix(qr(X[:, same]).R), size_of_errors) > limit
    end
end

_has_lag(t, kind, channel, lag) = t.kind === kind && t.channel == channel && t.lag == lag ||
    any(a -> _has_lag(a, kind, channel, lag), t.args)
_lags_in(t, kind, channel) = t.kind === kind && t.channel == channel ? [t.lag] :
    reduce(vcat, (_lags_in(a, kind, channel) for a in t.args); init = Int[])
# A common factor needs one lag more of the output, of the innovations and of each input that has several.
function _one_lag_less(terms, inputs)
    highest(kind, channel, least) = (
        l = unique(reduce(vcat, (_lags_in(t, kind, channel) for t in terms); init = Int[]));
        length(l) < least ? nothing : (kind, channel, maximum(l))
    )
    gone = filter(!isnothing, [highest(:y, 1, 1); highest(:e, 1, 1); [highest(:u, c, 2) for c in 1:inputs]])
    return findall(t -> !any(g -> _has_lag(t, g...), gone), terms)
end
# By how much is the larger model more likely than the one with one lag less? In units of twice the logarithm.
function _els_gain(fewer, terms, kept, ds, fit_, w, weighting, solver, max_bytes)
    # `ELS` needs a term without innovations to start from. Both models know the same first values of a record.
    smaller_terms = terms[kept]
    !isempty(smaller_terms) && all(_noise, smaller_terms) && (smaller_terms = [constant(); smaller_terms])
    smaller = _unless_error(nothing) do
        # What goes wrong here says nothing about the fit itself.
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            any(_noise, smaller_terms) && return _fit_els(fewer(smaller_terms), ds, ELS(; solver.maxiter, solver.tol); weighting, max_bytes, compare = false, known = terms).fit
            left = isempty(smaller_terms) ? [d.y for d in ds] : (m = _fit(fewer(smaller_terms), ds, LeastSquares(); weighting, max_bytes); [innovations(m, d) for d in ds])
            # Weights with the mean one, as in the likelihood.
            weights = [_els_weight(e, w, weighting) for e in left]
            N = sum(e -> length(e) - w, left)
            N * log(sum(c * sum(abs2, @view e[1, (w + 1):end]) for (c, e) in zip(weights, left)) * N / sum(c * (length(e) - w) for (c, e) in zip(weights, left)))
        end
    end
    return isnothing(smaller) ? nothing : smaller - fit_
end
# The same number as the standard errors have it, for the last lags: their squared distance from zero.
function _els_claim(b, covariance, gone)
    C = Symmetric(covariance[gone, gone])
    return all(isfinite, C) ? dot(b[gone], pinv(C) * b[gone]) : Inf
end
function _els_undetermined(fewer, terms, b, stage, ds, w, weighting, solver, max_bytes)
    kept = _one_lag_less(terms, size(first(ds).u, 1))
    fallen = max(1, length(terms) - length(kept))
    loose, claim = _els_loose(terms, stage.alone, stage.X, stage.size), _els_claim(b, stage.covariance, setdiff(eachindex(terms), kept))
    chance = _ELS_CHANCE * (fallen + 1)
    loose || claim > chance || return false
    gain = _els_gain(fewer, terms, kept, ds, stage.fit, w, weighting, solver, max_bytes)
    isnothing(gain) && return loose
    # By the Bayesian information criterion a model is better from one on.
    return gain > _ELS_CLEARLY * fallen * log(sum(d -> length(d) - w, ds)) ? false : loose || claim > _ELS_CONTRADICTION * max(gain, 0.0) + chance
end

# At a solution every regressor is orthogonal to the innovations. The cosines
# between them do not depend on units.
_els_cosines(X, e) = [dot(x / norm(x), e / norm(e)) for x in X]

# Newton's method on that condition. A refit takes the lagged innovations as
# given. This step also counts how they respond to the coefficients, so slow
# and fast directions no longer have to share one step length. Each
# coefficient costs one more causal run. A step has to earn its length. At
# full length it halves the cosines. Return nothing if no length down to 1/8
# does its share.
function _els_newton(evaluate, terms, b, ds, errors, w, weighting, rounding)
    p = length(b)
    noise = findall(_noise, terms)
    rows(x) = _els_rows(x, w, weighting)
    e = rows(errors)
    X = _els_columns(terms, ds, errors, w, weighting)
    ne, nx = norm(e), norm.(X)
    now = _els_cosines(X, e)
    J = zeros(p, p)
    # Move the predictions by a small fraction of the innovations that still
    # stands clear of rounding.
    small = max(cbrt(eps(Float64)), sqrt(rounding / ne))
    for j in 1:p
        c = copy(b)
        c[j] += small * ne / nx[j]
        h = (c[j] - b[j]) * nx[j] / ne
        moved = evaluate(c)
        # An undefined value here would reach the user functions below.
        (isnothing(moved) || !isfinite(norm(rows(moved)))) && return nothing
        x = copy(X)
        x[noise] = _els_columns(terms[noise], ds, moved, w, weighting)
        r = rows(moved)
        J[:, j] = [(dot(x[i] / nx[i], r / ne) - now[i]) / h for i in 1:p]
    end
    all(isfinite, J) || return nothing
    F = lu(J; check = false)
    issuccess(F) || return nothing
    move = -(F \ now) .* (ne ./ nx)
    all(isfinite, move) || return nothing
    for step in (1.0, 0.5, 0.25, 0.125)
        next = b .+ step .* move
        trial = evaluate(next)
        isnothing(trial) && continue
        r = rows(trial)
        norm(r) <= _ELS_GROWTH * ne || continue
        after = _els_cosines(_els_columns(terms, ds, trial, w, weighting), r)
        norm(after) <= (1 - step / 2) * norm(now) && return next, trial, step
    end
    return nothing
end

# Does a user function raise an error, or return no finite value for finite
# arguments, at the first undefined innovation? If not, the recursion itself has
# left the range of numbers or passed the cap. One failure in any record is enough.
function _function_fails(terms, ds, errors, cap)
    # The sum of squares ends at such values too.
    cap = min(cap, sqrt(floatmax(Float64)))
    for (d, e) in zip(ds, errors)
        k = findfirst(v -> !(abs(v) <= cap), vec(e))
        isnothing(k) && continue
        !isfinite(e[1, k]) && any(t -> _function_fails(t, d.y, d.u, e, k), terms) && return true
    end
    return false
end
function _function_fails(t::Term, y, u, e, k)
    any(a -> _function_fails(a, y, u, e, k), t.args) && return true
    t.kind === :basis || return false
    # An inner function that raises an error for finite arguments was found above.
    x = _unless_error(() -> [_evalterm(a, y, u, e, k) for a in t.args], [NaN])
    all(isfinite, x) || return false
    return !_unless_error(() -> isfinite(convert(eltype(e), _call(t.f, eltype(e), map(Float64, x)...))), false)
end
_unless_error(f, other) = try
    f()
catch err
    err isa Union{InterruptException, OutOfMemoryError, StackOverflowError} && rethrow()
    other
end
_els_report(::Nothing) =
    @warn "ELS stopped because a user function raised an error or returned no finite value"
_els_report(err) =
    @warn "ELS stopped because a user function raised an error" exception = err

# The precision of the data, not of the iteration, decides which rank they
# resolve. Units must not matter, so judge columns of unit length. A design with
# a condition below the first limit is strong in any unit, see `_maybe_weak`.
function _els_rank(eq, spacings, moves, weighted, columns)
    p, spacing = length(eq.terms), _design_spacing(Float64, spacings)
    spacing <= eps() && isempty(moves) && return eq
    isempty(moves) && eq.rank == p && eq.condition * sqrt(p * spacing) <= 1 && return eq
    X = reduce(hcat, columns())
    lengths = [norm(c) for c in eachcol(X)]
    # An exact scaling, since one over the smallest lengths leaves the number range.
    shifts = [iszero(v) ? 0 : -exponent(v) for v in lengths]
    X, lengths = ldexp.(X, transpose(shifts)), ldexp.(lengths, shifts)
    lengths[iszero.(lengths)] .= 1
    # LAPACK alone is accurate only to roundings of the largest value, which is the size of the cutoff.
    F = _refined_svd(X, _svd(X ./ transpose(lengths)), lengths)
    grades = _grades(Float64, spacings)
    extra = ldexp(_weight_doubt(p, Float64, weighted), maximum(grades; init = 0))
    decision = _rank_decision(F.basis, F.values, ones(p), spacing; grades, moves, extra)
    return Equation(
        eq.terms, eq.coefficients, eq.selected, decision.rank, eq.condition, eq.stop, eq.path,
        decision.range, union(setdiff(eq.warnings, _RANK_FLAGS), _rank_warnings(decision, p, spacing, _finest_spacing(Float64, spacings)))
    )
end
const _RANK_FLAGS = (:rank_deficient, :rank_ambiguous, :ill_conditioned)
_els_warnings!(warnings, eq) =
    any(in(_RANK_FLAGS), eq.warnings) && push!(warnings, :weak_excitation)

"""
    fit(spec::NARX, records, solver::ELS; weighting=:rows, max_bytes=512*1024^2)

Fit an equation with noise terms such as `E(1)`, which corrects the bias of a noisy sensor. One output only.
The result stands in for its model, as in `predict(result, d)`, if it converged.

# Result
- `model`, `converged` and `reason`, which says why the fit ended.
- `stderr` and `covariance` of the coefficients. They are `NaN` if the fit did not converge, or with the warnings
  `:start_not_estimated` and `:possible_noninvertibility`.
- `warnings`, explained in [Warnings and what to do](@ref).
- `trace` has one entry for each pass: its `loss`, the `update` (`:refit`, `:newton` or `:likelihood`), the fraction `step` of it that was
  applied, the `parameter_change` and `innovation_change` that a full step would bring, and the `reason` that ended a stage.
- `support` lists the kept terms by their position in `spec`, and `checks` holds an [`innovation_check`](@ref) for every recording.
- `initial_model` and `initial` describe the start of the iteration, `options` and `weighting` the settings.

The standard errors assume that the equation is right, that its errors are white with one variance, and that you fixed the terms beforehand.
"""
fit(spec::NARX, records, solver::ELS; weighting = :rows, max_bytes = 512 * 1024^2) =
    Report(:ELS, _fit_els(spec, _records(records), solver; weighting, max_bytes))

# What all passes of an ELS fit share.
struct _ElsProblem{D, S}
    spec::NARX                       # the kept terms
    terms::Vector{Term}
    ds::D
    wide::Vector{Experiment{Float64}} # the records in Float64, see `_els_wide`
    w::Int
    weighting::Symbol
    solver::S
    max_bytes::Real
    spacings::Vector{Float64}
    b::Vector{Float64}               # the coefficients to start from
    errors::Vector{Matrix{Float64}}  # their innovations
    warnings::Vector{Symbol}         # of the fit without noise terms
    rounding::Float64                # of the predictions
    far::Float64                     # larger innovations have run away, see `_ELS_RUNAWAY`
end
function _ElsProblem(spec, terms, ds, w, weighting, solver, max_bytes, initial, b)
    wide = map(_els_wide, ds)
    eq = only(initial.equations)
    start = _els_model(initial, _els_equation(eq, Float64.(eq.coefficients)))
    errors = [innovations(start, d) for d in wide]
    rounding = length(b) * eps(Float64) * norm(_els_rows([d.y for d in wide], w, weighting))
    far = _ELS_RUNAWAY * norm(_els_rows(errors, w, weighting)) + rounding
    warnings = Symbol[]
    _els_warnings!(warnings, eq)
    return _ElsProblem(spec, terms, ds, wide, w, weighting, solver, max_bytes, _term_spacings(terms, ds), b, errors, warnings, rounding, far)
end
# What a pass changes.
mutable struct _ElsState
    model::Model                     # its equation has the rank and condition of the last refit
    b::Vector{Float64}
    errors::Vector{Matrix{Float64}}
    reason::Symbol                   # for the end
    warnings::Vector{Symbol}
    trace::Vector{NamedTuple}
end

function _fit_els(spec, ds, solver; weighting, max_bytes, compare = true, known = nothing)
    terms, w = _els_terms(spec, ds, solver)
    noise, others = findall(_noise, terms), findall(!_noise, terms)
    sub(ts) = NARX(ts; contemporaneous = spec.contemporaneous, warmup = w)
    initial = _fit(sub(terms[others]), ds, solver.selector; weighting, max_bytes)
    eq0 = only(initial.equations)
    selected = others[eq0.selected]
    isempty(selected) && return _els_without_terms(initial, solver, weighting, compare)
    support = sort(vcat(selected, noise))
    b0 = zeros(length(terms))
    b0[selected] .= eq0.coefficients
    P = _ElsProblem(sub(terms[support]), terms[support], ds, w, weighting, solver, max_bytes, initial, b0[support])
    s = _ElsState(initial, P.b, P.errors, :initial_divergence, copy(P.warnings), NamedTuple[])
    start = _els_loss(ds, P.errors, w, weighting, solver.max_innovation)
    if isnothing(start.first_invalid)
        # The second attempt runs only if the first one fails.
        s.reason = _els_attempt!(s, P, false)
        s.reason === :restart && (s.reason = _els_attempt!(s, P, true))
    else
        push!(s.warnings, :unstable_initialization)
    end
    stage = _els_last_stage!(s, P, isnothing(known) ? P.terms : known, compare)
    T = eltype(eq0.coefficients)
    isempty(s.trace) || (s.model = _els_model(s.model, _els_equation(only(s.model.equations), T.(s.b))))
    covariance = isnothing(stage) ? fill(NaN, length(s.b), length(s.b)) : stage.covariance
    compare && !isnothing(stage) && _els_doubts!(s.warnings, sub, P, s.b, stage)
    _els_rounded_rank!(s, P)
    # The selection may have turned a term away whose rank was open.
    flags = only(s.model.equations).warnings
    solver.selector isa FROLS && :rank_ambiguous in setdiff(eq0.warnings, flags) && push!(flags, :rank_ambiguous)
    T !== Float64 && s.reason === :converged && !all(isfinite, only(s.model.equations).coefficients) &&
        throw(EstimationError(:overflow, "a coefficient exceeds the range of $T, rescale the channels or use Float64"))
    checks = _els_checks!(s, ds)
    s.reason !== :converged && push!(s.warnings, :not_converged)
    # The later innovations of such a model depend on the coefficients without limit, which would pass for precision.
    :possible_noninvertibility in s.warnings && fill!(covariance, NaN)
    result = (;
        s.model, converged = s.reason === :converged, s.reason, s.trace, initial_model = initial,
        initial = start, options = solver, weighting, support, checks, warnings = unique(s.warnings),
        stderr = sqrt.(diag(covariance)), covariance,
    )
    # Of the smaller model in the comparison only the likelihood is needed.
    return compare ? result : (; result..., fit = isnothing(stage) ? nothing : stage.fit)
end

# Check the request. Returns the terms and the warm-up.
function _els_terms(spec, ds, solver)
    all(d -> size(d.y, 1) == 1, ds) || throw(ArgumentError("ELS requires one output"))
    lists, w = _resolve(spec, first(ds))
    terms = only(lists)
    any(_noise, terms) || throw(ArgumentError("ELS needs a noise term. Add E(1) to the list, or elags=1:2 to a generated one"))
    all(_noise, terms) && throw(ArgumentError("ELS needs terms besides the noise terms to start from"))
    s = solver.selector
    s isa FROLS && (s.max_terms == 0 || s.min_err == 1 || issubset(1:count(!_noise, terms), s.forbidden)) &&
        throw(ArgumentError("the ELS selector cannot retain any deterministic term"))
    return terms, w
end
# An unexcited record is a failed estimate, not an invalid request.
function _els_without_terms(initial, solver, weighting, compare)
    start = (loss = Inf, innovation_change = Inf, record = nothing, first_invalid = nothing)
    return (;
        model = initial, converged = false, reason = :no_deterministic_terms,
        trace = NamedTuple[], initial_model = initial, initial = start, options = solver,
        weighting, support = Int[], checks = NamedTuple[],
        warnings = only(initial.equations).stop === :exhausted ? [:weak_excitation, :not_converged] : [:not_converged],
        stderr = Float64[], covariance = zeros(0, 0), (compare ? (;) : (; fit = nothing))...,
    )
end

# Repeat least squares with the errors of the last pass as terms, from the start until they settle. The second, careful attempt shortens
# steps and takes Newton steps where the refits are slow. Returns the reason for the end, `:restart` if the first attempt gives up.
function _els_attempt!(s, P, careful)
    (; solver) = P
    s.b, s.errors, s.warnings = P.b, P.errors, copy(P.warnings)
    e = _els_rows(s.errors, P.w, P.weighting)
    step, last_shift, update = 1.0, nothing, :refit
    for i in 1:solver.maxiter
        failure = Ref{Any}(nothing)
        refit = _els_refit(P, s.errors, i, careful, failure)
        if isnothing(refit)
            # The last innovations grew out of the range that a refit
            # can handle, or a user function changed its answer.
            push!(s.warnings, isnothing(failure[]) ? :unstable_innovations : :failed_function)
            isnothing(failure[]) || _els_report(failure[])
            return _els_end!(s.trace, careful ? :diverged : :restart)
        end
        s.model, eq = refit, only(refit.equations)
        _els_warnings!(s.warnings, eq)
        resolved = eq.rank == length(eq.terms)
        # The complete correction decides convergence. The step decides
        # how much of it to apply before the next pass.
        correction = eq.coefficients - s.b
        shift = _els_rows(_els_shift(eq.terms, correction, P.wide, s.errors, P.w), P.w, P.weighting)
        limit = max(solver.tol * norm(e), P.rounding)
        update === :refit && !isnothing(last_shift) && (step = _els_step(step, dot(shift / norm(last_shift), last_shift / norm(last_shift))))
        slow = !isnothing(last_shift) && norm(shift) > norm(last_shift) / 2
        newton = careful && slow && norm(shift) > limit && resolved
        moved = _els_move(P, refit, eq, s.b, s.errors, e, correction, step, newton, careful, failure)
        step, update = moved.step, moved.update
        stat = _els_loss(P.ds, moved.errors, P.w, P.weighting, solver.max_innovation)
        change = moved.blocked ? Inf : norm(moved.e - e) / moved.applied
        isnothing(stat.first_invalid) && (stat = (; stat..., innovation_change = _els_relative(change, e)))
        stop = if moved.blocked || !isnothing(stat.first_invalid) || !isfinite(norm(shift))
            :diverged
        elseif !resolved
            :rank_deficient
        else
            _els_settled(norm(shift), change, limit, P.rounding) ? :converged : i == solver.maxiter ? :maxiter : :continue
        end
        stop === :diverged && _els_blame!(s.warnings, P, eq.terms, moved, careful, failure[])
        !careful && _els_gives_up(stop, i, moved.e, P) && (stop = :restart)
        if stop === :converged
            # The test speaks about the present coefficients. One more
            # refit could take a repelled iterate away from them.
            moved = (; moved..., s.b, s.errors, e, applied = 0.0)
            stat = (; _els_loss(P.ds, s.errors, P.w, P.weighting, solver.max_innovation)..., stat.innovation_change)
        end
        s.b, s.errors = moved.b, moved.errors
        push!(
            s.trace, (;
                iteration = length(s.trace) + 1, stat...,
                parameter_change = _els_relative(norm(shift), e), update,
                step = moved.applied, rank = eq.rank, condition = eq.condition,
                coefficients = copy(s.b), tolerance = solver.tol,
                limit = _els_relative(limit, e),
                maxiter = solver.maxiter, reason = stop,
            )
        )
        stop === :continue || return stop
        last_shift, e = shift, moved.e
    end
    return :maxiter
end
# An inverse filter amplifies rounding. The innovations can
# then keep changing by more than the predictions do.
_els_settled(shift, change, limit, rounding) = shift <= limit && (change <= limit || limit == rounding)
# Correct the reason in the last entry of the trace.
function _els_end!(trace, reason)
    trace[end] = (; trace[end]..., reason)
    return reason
end

# Least squares with the innovations as terms, and the rank that the records can tell. Nothing if it fails.
function _els_refit(P, errors, i, careful, failure)
    refit = try
        _fit(P.spec, P.wide, LeastSquares(); P.weighting, errors, P.max_bytes)
    catch err
        err isa EstimationError && i > 1 || rethrow()
        # These regressors were defined when the innovations were computed.
        careful && err.reason === :undefined_term && (failure[] = err)
        return nothing
    end
    refit.equations[1] = _els_rank(
        only(refit.equations), P.spacings, Float64[], P.weighting === :records, () -> _els_columns(P.terms, P.wide, errors, P.w, P.weighting)
    )
    return refit
end

# The next coefficients with their innovations: by a Newton step if asked for and found, or the part `step` of the correction by a refit.
function _els_move(P, refit, eq, b, errors, e, correction, step, newton, careful, failure)
    evaluate(c) = _els_evaluate(P, refit, eq, c, careful, failure)
    rows(x) = _els_rows(x, P.w, P.weighting)
    found = newton ? _els_newton(evaluate, eq.terms, b, P.wide, errors, P.w, P.weighting, P.rounding) : nothing
    if !isnothing(found)
        next, next_errors, applied = found
        return (; b = next, errors = next_errors, e = rows(next_errors), applied, step, update = :newton, blocked = false)
    end
    next, next_errors = b, nothing
    # Any step can land on an unstable inverse on the way to a
    # stable one. The second attempt keeps clear of it.
    for attempt in 0:(careful ? _ELS_HALVINGS : 0)
        attempt > 0 && (step /= 2)
        next = step < 1 ? b .+ step .* correction : eq.coefficients
        next_errors = evaluate(next)
        !isnothing(next_errors) && norm(rows(next_errors)) <= _ELS_GROWTH * norm(e) + P.rounding && break
    end
    isnothing(next_errors) && return (; b, errors, e, applied = 0.0, step, update = :refit, blocked = true)
    return (; b = next, errors = next_errors, e = rows(next_errors), applied = step, step, update = :refit, blocked = false)
end
# The innovations of the coefficients c. A record step of the second attempt can reach values that a
# user function does not accept. Such a step is rejected.
function _els_evaluate(P, refit, eq, c, careful, failure)
    refit.equations[1] = _els_equation(eq, c)
    return try
        [innovations(refit, d) for d in P.wide]
    catch err
        careful && !(err isa Union{InterruptException, OutOfMemoryError, StackOverflowError}) || rethrow()
        failure[] = err
        nothing
    end
end

# Say in the warnings if a user function or the innovations made a pass diverge.
function _els_blame!(warnings, P, terms, moved, careful, failure)
    cap = P.solver.max_innovation
    # Divergence under a finite cap is final, also in the first attempt.
    last_attempt = careful || isfinite(cap)
    fails = last_attempt && (moved.blocked || _function_fails(terms, P.wide, moved.errors, cap))
    if fails
        push!(warnings, :failed_function)
        _els_report(failure)
    end
    # The second attempt has tried short steps, so the function is the
    # cause unless the innovations had run away before. After a full
    # step growing innovations may have led it out of its domain.
    grown = norm(filter(isfinite, moved.e)) > P.far
    fails && careful && !grown || push!(warnings, :unstable_innovations)
    return
end
# Is the second attempt the better use of the passes? The first design does not depend on the refits, so its lack
# of rank is final. So is passing a finite cap, which is the
# user's limit.
_els_gives_up(stop, i, e, P) = stop === :diverged ? isinf(P.solver.max_innovation) :
    stop === :rank_deficient ? i > 1 :
    stop === :maxiter ? i >= _ELS_ENOUGH :
    stop === :continue && isinf(P.solver.max_innovation) && norm(e) > P.far

# Go on to the maximum of the likelihood. Returns what `_els_start` found, or nothing if the refits stand.
function _els_last_stage!(s, P, known, compare)
    (; solver) = P
    # Refits can fail where the likelihood has a maximum. Unless the user has set a limit or a function fails, it starts from the deterministic fit then.
    refits_failed = s.reason in (:maxiter, :diverged) && solver.maxiter >= _ELS_ENOUGH && isinf(solver.max_innovation) && !(:failed_function in s.warnings)
    s.reason === :converged || refits_failed || return nothing
    refits_failed || _els_end!(s.trace, :settled)
    from, before = refits_failed ? (P.b, P.errors) : (s.b, s.errors)
    m = _els_model(s.model, _els_equation(only(s.model.equations), from))
    stage = _els_start(m, P.wide, known, before, solver, P.weighting, s.trace, compare)
    if stage.reason === :converged
        s.b, s.errors, s.reason = stage.b, stage.errors, stage.reason
        refits_failed && (s.warnings = copy(P.warnings))
        return stage
    end
    # The solution with zeros before each record stands. It predicts as well, but its noise terms are biased.
    refits_failed || push!(s.warnings, :start_not_estimated)
    # Only a function that the user wrote can fail for finite arguments.
    if stage.reason === :diverged && (!isnothing(stage.failure) || any(_has_function, P.terms))
        push!(s.warnings, :failed_function)
        _els_report(stage.failure)
    end
    return nothing
end

# Warn if the records leave the coefficients open, or if what comes before them could bias the standard errors.
function _els_doubts!(warnings, sub, P, b, stage)
    !all(isnan, stage.covariance) && _els_undetermined(sub, P.terms, b, stage, P.wide, P.w, P.weighting, P.solver, P.max_bytes) &&
        push!(warnings, :undetermined_coefficients)
    isnothing(stage.told) ? push!(warnings, :start_unchecked) : stage.told > _ELS_TOLD && push!(warnings, :start_follows_input)
    return
end

# What rounding does in products, in functions and to a removed level changes no rank, only the ranks that are
# possible. Once, at the end, is enough for that.
function _els_rounded_rank!(s, P)
    s.reason in (:converged, :maxiter, :rank_deficient) || return
    rounding = _record_rounding(P.terms, P.ds, P.w, P.weighting; stored = false)
    isnothing(rounding) && return
    X = reduce(hcat, _els_columns(P.terms, P.wide, s.errors, P.w, P.weighting))
    lengths = [norm(c) for c in eachcol(X)]
    all(isfinite, lengths) || return
    units = svdvals(X ./ transpose([iszero(v) ? 1.0 : v for v in lengths]))
    limit = length(lengths) * _design_spacing(Float64, P.spacings) * first(units)
    moves = _asked_moves(_with_innovations(rounding, s.errors), units, limit, lengths, 0, _grades(Float64, P.spacings))
    isempty(moves) && return
    s.model.equations[1] = _els_rank(only(s.model.equations), P.spacings, moves, P.weighting === :records, () -> [X])
    _els_warnings!(s.warnings, only(s.model.equations))
    return
end

# Does an error in the noise terms die out? Check the model as returned, and as it predicts, on every record.
function _els_checks!(s, ds)
    checks = NamedTuple[]
    s.reason in (:converged, :maxiter, :rank_deficient) || return checks
    for d in ds
        probe = _noise_probe(s.model, d, innovations(s.model, d), 96)
        push!(checks, (; id = d.id, probe...))
        probe.status in (:persistent, :diverged) && push!(s.warnings, :possible_noninvertibility)
        probe.status === :short && push!(s.warnings, :short_probe)
        probe.status === :invalid_domain && push!(s.warnings, :undefined_probe)
        probe.status === :underresolved && push!(s.warnings, :underresolved_probe)
    end
    return checks
end
