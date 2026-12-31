"""
    ParametricMap(key, f, regressors; warmup=0, contemporaneous=Int[])

Declare a deterministic, scalar output map. At one time point the function
`f(parameters, x₁, x₂, ...)` receives an immutable tuple of parameters and
the scalar regressors in the specified order. As in [`NARX`](@ref), use a
nonnegative integer `warmup` and list the channel numbers permitted at
lag zero in `contemporaneous`. Use a unique symbolic key to identify the
function when loading a saved fit. See [`fitmap`](@ref).
"""
struct ParametricMap{F}
    key::Symbol
    f::F
    regressors::Vector{Term}
    warmup::Int
    contemporaneous::Vector{Int}
    function ParametricMap(key::Symbol, f::F, regressors;
                           warmup=0, contemporaneous=Int[]) where F
        # Check the original entries before true can grant access to U(0,1).
        channels = _checkoptions(contemporaneous,warmup)
        warmup <= typemax(Int) || throw(ArgumentError("warmup exceeds the sample index range"))
        terms = Term[regressors...]
        isempty(terms) && throw(ArgumentError("provide at least one regressor"))
        any(_noise, terms) && throw(ArgumentError("innovation dynamics are unsupported in fitmap"))
        new{F}(key, f, terms, Int(warmup), channels)
    end
end

# The serialized model carries a key and numbers. Only the trusted registry
# supplies the corresponding callable at reload time.
struct BoundMap{F,P<:Tuple} <: Function
    f::F
    parameters::P
end
(g::BoundMap)(x...) = g.f(g.parameters, x...)

function _map_model(s::ParametricMap, ds, p)
    size(first(ds).y, 1) == 1 || throw(ArgumentError("fitmap expects one output"))
    g = BoundMap(s.f, Tuple(p))
    spec = NARX(Term[basis(s.key, g, s.regressors...)];
                warmup=s.warmup, contemporaneous=s.contemporaneous)
    # Probes are Float64. A Float32 rollout can round both perturbations to
    # the same measurement and falsely certify a zero gradient.
    _specified(spec, first(ds), [1.0], Float64)
end

_opt_integer(x) = x isa Integer && !(x isa Bool)
_opt_real(x) = x isa Real && !(x isa Bool)

function _parameters(p; bounds=false)
    name = bounds ? "parameter bounds" : "parameters"
    q = Float64[]
    # Validate before conversion. Float64('1') is a character code.
    for x in _fold_sequence(p, name)
        _opt_real(x) && (_record_signal(x) || (bounds && isinf(x))) ||
            throw(ArgumentError("expected real numeric $name representable in Float64"))
        push!(q, Float64(x))
    end
    isempty(q) && throw(ArgumentError("expected nonempty $name"))
    q
end

# Validate the scoring options and return the first scored sample.
function _first_scored(m::Model, ds; objective=:prediction, horizon=1,
                       weighting=:rows, limit=Inf, start=nothing)
    objective isa Symbol && objective in (:prediction, :horizon, :simulation) ||
        throw(ArgumentError("choose :prediction, :horizon or :simulation"))
    weighting isa Symbol && weighting in (:rows, :records) || throw(ArgumentError("invalid weighting"))
    _opt_real(limit) && limit > 0 || throw(ArgumentError("limit must be a positive real number"))
    # Validate the common mask before converting indices or evaluating any record.
    # Int('2') would silently drop the first 49 samples.
    shortest = minimum(length, ds)
    _opt_integer(horizon) && 1 <= horizon <= shortest - m.warmup ||
        throw(ArgumentError("horizon must be a positive sample count leaving targets in every record"))
    objective === :horizon || horizon == 1 ||
        throw(ArgumentError("use objective=:horizon for a multi-step horizon"))
    first_possible = m.warmup + Int(horizon)
    isnothing(start) || (_opt_integer(start) && first_possible <= start <= shortest) ||
        throw(ArgumentError("start must be an integer sample index in $first_possible:$shortest"))
    isnothing(start) ? first_possible : Int(start)
end

# These weights make the sum of squares exactly the requested mean squared
# error, pooled over rows or averaged independently over trials.
function _score_weights(ds, k0, ny, weighting)
    rows = [ny*(length(d)-k0+1) for d in ds]
    weighting === :rows ? fill(inv(sqrt(sum(rows))), length(ds)) :
        [inv(sqrt(length(ds)*n)) for n in rows]
end

function _objective_residuals(m::Model, ds; objective=:prediction, horizon=1,
                              weighting=:rows, limit=Inf, start=nothing)
    k0 = _first_scored(m, ds; objective, horizon, weighting, limit, start)
    ny = length(m.equations)
    r = Vector{Float64}(undef, ny * sum(d -> length(d) - k0 + 1, ds))
    i = 0
    for (d, w) in zip(ds, _score_weights(ds, k0, ny, weighting))
        z = try
            objective === :simulation ?
                simulate(m, d.u; history=prefix(d, m.warmup), limit=limit) :
                predict(m, d; horizon=horizon, limit=limit)
        catch err
            # A user map may leave its real-valued domain during line search.
            (err isa DomainError || err isa OverflowError) || rethrow()
            return fill!(r, Inf)
        end
        z.status === :ok && all(view(z.valid, k0:length(d))) || return fill!(r, Inf)
        for t in k0:length(d), j in 1:ny
            i += 1
            r[i] = w * (Float64(z.values[j,t]) - Float64(d.y[j,t]))
        end
    end
    all(isfinite, r) ? r : fill!(r, Inf)
end

"""
    model_loss(model, trials; objective=:prediction, horizon=1, weighting=:rows,
               limit=Inf, start=nothing)

Return the mean squared output error for one-step prediction, rolling
`:horizon` prediction, or free `:simulation`. By default all eligible rows and
output channels have equal weight. Choose `:records` to weight records equally.
`start` is an optional common first scored sample, without extra initialization.
Use integer sample indices and horizons. `limit` is a positive real or `Inf`.
A divergent trial invalidates the entire evaluation and gives infinite loss.
"""
model_loss(m::Model, trials; kwargs...) =
    sum(abs2, _objective_residuals(m, _records(trials); kwargs...))

"""
    map_residuals(spec, trials, p; kwargs...)

Evaluate a [`ParametricMap`](@ref) at parameters `p`. Concatenate each
record's scaled prediction minus observation in sample order, with fresh
histories for every record. Keywords agree with [`model_loss`](@ref).
"""
function map_residuals(s::ParametricMap, trials, p; kwargs...)
    ds = _records(trials)
    _objective_residuals(_map_model(s, ds, _parameters(p)), ds; kwargs...)
end

"""Return `sum(abs2, map_residuals(spec, trials, p; kwargs...))`."""
map_loss(s::ParametricMap, trials, p; kwargs...) =
    sum(abs2, map_residuals(s, trials, p; kwargs...))

# Jacobian probes must cover exactly the current residual coordinates.
function _jacobian_probe_ok(v, r)
    v isa AbstractVector && axes(v) == axes(r) || return false
    v isa Vector{Float64} && return all(isfinite, v)
    all(i -> isassigned(v,i) && v[i] isa Real && isfinite(v[i]), eachindex(v))
end

# A small odd drift can split two otherwise saturated tails. Require the
# departure on both sides to dominate the split and roundoff. A row
# with zero residual contributes nothing to the directional score.
function _masked_secant(a,b,c)
    !iszero(c) && min(abs(a-c),abs(b-c))/8 > max(abs(a-b),sqrt(eps(Float64))*abs(c))
end

# Nearly identical off-centre probes can be the two tails of a narrow
# response. Shrink within both feasible faces, at most five extra pairs.
# A smooth even response contracts quadratically. Require at least linear
# contraction on still-masked rows, and agreement of successive nonzero
# secants in the column infinity norm. Only split probes supply a secant.
function _retry_equal_probes!(col, residual, p, j, r, plus, minus, outer; split=false)
    split || fill!(col, 0.0)
    h = min(plus[j]-p[j], p[j]-minus[j])
    for _ in 1:5
        h /= 32
        a, b = p[j]+h, p[j]-h
        minus[j] < b < p[j] < a < plus[j] || return false
        plus[j], minus[j] = a, b
        # An interior hole invalidates the pair. Do not compare a one-sided
        # slope with the symmetric estimates or consume a malformed result.
        rp = residual(plus)
        _jacobian_probe_ok(rp, r) || return false
        rm = residual(minus)
        _jacobian_probe_ok(rm, r) || return false
        contracted = true
        peak = 0.0
        change = 0.0
        for i in eachindex(r)
            if rp[i] == rm[i] || (split && _masked_secant(rp[i],rm[i],r[i]))
                gap = abs(outer[i]-r[i])
                contracted &= isfinite(gap) && abs(rp[i]-r[i]) <= gap/32
            end
            slope = (rp[i]-rm[i]) / (a-b)
            isfinite(slope) && (!iszero(slope) || rp[i] == rm[i]) || return false
            peak = max(peak, abs(slope))
            change = max(change, abs(slope-col[i]))
            col[i] = slope
        end
        # A nonzero secant lost on refinement cannot certify a zero column.
        iszero(peak) && !iszero(change) && return false
        contracted && change <= peak/32 && return true
    end
    false
end

# Use the solver's column scaling. The unscaled dot product can overflow
# even when the residual norm and the directional derivative are finite.
function _bound_score(col,r)
    scale = norm(col)
    iszero(scale) && return 0.0
    isfinite(scale) || return NaN
    sum(i -> (col[i]/scale)*r[i], eachindex(r))
end

# A feasible secant can cross a narrow minimum and point out of the box.
# Before excluding that coordinate, require adjacent inward probes to agree
# in both column slope and directional score. Never move the accepted point.
function _check_bound_slope!(col, residual, p, j, r, probe, score)
    for _ in 1:5
        outer = probe[j]
        x = p[j] + (outer-p[j])/32
        min(p[j],outer) < x < max(p[j],outer) || return nothing
        probe[j] = x
        v = residual(probe)
        _jacobian_probe_ok(v,r) || return nothing
        peak = change = 0.0
        for i in eachindex(r)
            slope = (v[i]-r[i])/(x-p[j])
            isfinite(slope) && (!iszero(slope) || v[i] == r[i]) || return nothing
            change = max(change, abs(slope-col[i]))
            peak = max(peak, abs(slope))
            col[i] = slope
        end
        iszero(peak) && !iszero(change) && return nothing
        next = _bound_score(col,r)
        isfinite(next) || return nothing
        if change <= peak/32 && abs(next-score) <= abs(next)/32
            return abs(x-p[j])
        end
        score = next
    end
    nothing
end

# Rows are stacked sample by sample, so output k owns every ny-th one.
_rows(x, k, ny) = view(x, k:ny:length(x))

# Probe both sides of coordinate j. With h = cbrt(eps) times the scale on
# which the response bends, truncation (~h^2) and rounding (~eps/h) both cost
# about eps^(2/3). That scale is unknown. Use the parameter, or `sizes[j]`
# where that is larger. At zero start from `reach[j]` instead. Whether such a
# guess is right shows in the output, compared for each channel with its own
# size `level` plus residual. A step without a visible effect looks like a zero
# slope and must grow. One with a large effect may span the whole response and
# must shrink, but not below the step that the parameter itself asks for.
# A weak effect on a large steady reading, such as 0.5 Hz on 5 MHz, needs a
# compromise. If the output changes by a over the size s of the parameter, the
# slope is wrong by about eps/a * s/h from rounding and (h/s)^2 from curvature.
# Both are equal at h = s*cbrt(eps/a). Go beyond s only if s itself shows nothing.
# The law can also bend on a finer scale than s, such as a narrow spectral line.
# Then the slopes of two steps differ, and that difference replaces the guess (h/s)^2.
# Return nothing if no step shows a slope.
function _probe_pair(residual, p, r, j, lo, hi, limit; sizes, reach, level)
    width(x) = min(limit, cbrt(eps(Float64)) * max(x, abs(p[j])))
    known, own = width(sizes[j]), width(0.0)
    size = min(limit, max(sizes[j], abs(p[j])))
    function probe(δ, guarded=false)
        plus, minus = copy(p), copy(p)
        plus[j], minus[j] = min(hi[j], p[j] + δ), max(lo[j], p[j] - δ)
        # A map may refuse a value that only this search came up with.
        value(q) = try
            residual(q)
        catch err
            guarded && !(err isa InterruptException) || rethrow()
            nothing
        end
        rp = plus[j] > p[j] && isfinite(plus[j]) ? value(plus) : nothing
        rm = minus[j] < p[j] && isfinite(minus[j]) ? value(minus) : nothing
        (; δ, plus, minus, rp, rm, okp=_jacobian_probe_ok(rp, r), okm=_jacobian_probe_ok(rm, r))
    end
    isnothing(reach) && return probe(known)
    ny = length(level)
    scale = [level[k] + norm(_rows(r,k,ny)) for k in 1:ny]
    function effect(a, b, k)
        c = norm(_rows(a,k,ny) .- _rows(b,k,ny))
        iszero(c) ? 0.0 : iszero(scale[k]) ? cbrt(eps(Float64)) : c/scale[k]
    end
    effect(a, b) = maximum(k -> effect(a,b,k), 1:ny)
    # The step between two probes with the least error, by the output that shows
    # the parameter best. Nothing if rounding explains the change of the slope.
    function between(near, far)
        near.okp && near.okm && far.okp && far.okm || return nothing
        k = argmax([effect(near.rp,near.rm,k) for k in 1:ny])
        slopes(x) = (_rows(x.rp,k,ny) .- _rows(x.rm,k,ny)) ./ (x.plus[j]-x.minus[j])
        bend = norm(slopes(far) .- slopes(near))/norm(slopes(near))
        bend > 4eps(Float64)/change(near) || return nothing
        clamp(far.δ*cbrt(eps(Float64)/(change(far)*min(bend,1.0))), near.δ, far.δ)
    end
    change(x) = x.okp || x.okm ? max(x.okp ? effect(x.rp,r) : 0.0, x.okm ? effect(x.rm,r) : 0.0) : Inf
    slope(x) = x.okp && x.okm ? effect(x.rp,x.rm)/2 : change(x)
    # Half the digits of a visible difference survive. A few roundings say
    # nothing. A step of the right width changes the output by about `ideal`.
    visible, unseen = sqrt(eps(Float64)), 64eps(Float64)
    ideal, large = cbrt(eps(Float64)), 1e-3
    guess = max(known, width(reach[j]))
    widest = min(limit, max(hi[j]-p[j], p[j]-lo[j]), 1e30)
    first_try = now = probe(iszero(known) ? guess : known)
    below, above, growth = nothing, nothing, 2.0^10
    # A map that ends before it shows an effect leaves the slope open.
    narrower() = slope(below) > unseen ? below : first_try.okp || first_try.okm ? nothing : first_try
    for _ in 1:24
        c, δ = change(now), now.δ
        ahead = nothing
        if c > large && δ > own && !(isnothing(below) && now.okp && now.okm && now.rp == now.rm)
            above = δ
            next = max(own, δ*ideal/min(c, 1e3))
            isnothing(below) || next > below.δ || (next = sqrt(below.δ*δ))
        elseif c >= visible || δ >= size && known > 0 && c > unseen
            isnothing(below) && return now
            # A linear response would have shown at the narrower step as well.
            # This one crossed a threshold or a sign change, or it is even.
            return c*below.δ/δ >= visible || slope(now) <= unseen ? narrower() : now
        else
            below = now
            δ >= widest && return narrower()
            if δ < size
                balance = c > unseen ? cbrt(eps(Float64)*δ/(c*size))*size : δ*growth
                balance <= 2δ && return now
                next = min(size, balance)
                if c > unseen && isnothing(above)
                    ahead = probe(min(next,widest), true)
                    best = between(now, ahead)
                    if !isnothing(best)
                        pair = probe(best, true)
                        return pair.okp && pair.okm ? pair : now
                    end
                end
            else
                next = c > unseen ? 2δ*visible/c : δ < guess ? guess : δ*growth
                δ >= guess && (growth *= growth)
            end
            isnothing(above) || next < above || (next = sqrt(δ*above))
            next = min(next, widest)
        end
        !isnothing(below) && !isnothing(above) && above < 4below.δ && return narrower()
        now = isnothing(ahead) ? probe(next, true) : ahead
    end
    # A jump at p itself has no scale.
    isnothing(below) ? first_try : narrower()
end

# The solver supplies per-coordinate probe limits when projecting gradients.
# A failed column cannot certify stationarity. Without `directional` a slope
# at a bound need not agree on whether that parameter should move.
# `steps` returns the chosen distances, zero for a parameter without effect, or
# prescribes those that are not NaN.
function _residual_jacobian(residual, p, r, lo, hi, radii=nothing, tolerances=nothing;
                            sizes=ones(length(p)), reach=nothing, level=[1.0],
                            steps=fill(NaN,length(p)), directional=true)
    J = zeros(length(r), length(p))
    for j in eachindex(p)
        lo[j] == hi[j] && continue
        atbound = p[j] == lo[j] || p[j] == hi[j]
        limit = isnothing(radii) || atbound ? Inf : radii[j]
        iszero(steps[j]) && continue
        pair = isnan(steps[j]) ?
            _probe_pair(residual, p, r, j, lo, hi, limit; sizes, reach, level) :
            _probe_pair(residual, p, r, j, lo, hi, steps[j]; sizes=fill(Inf,length(p)), reach=nothing, level)
        steps[j] = isnothing(pair) ? 0.0 : pair.δ
        isnothing(pair) && continue
        (; plus, minus, rp, rm, okp, okm) = pair
        okp || okm || return nothing
        if okp && okm && rp == rm && rp != r && !all(iszero, r)
            _retry_equal_probes!(view(J,:,j), residual, p, j, r, plus, minus, rp) ||
                return nothing
            continue
        end
        a = okp ? plus[j] : p[j]
        b = okm ? minus[j] : p[j]
        J[:,j] .= ((okp ? rp : r) .- (okm ? rm : r)) ./ (a - b)
        if okp && okm && any(i -> _masked_secant(rp[i],rm[i],r[i]), eachindex(r))
            col = view(J,:,j)
            tol = isnothing(tolerances) ? sqrt(eps(Float64))*norm(r) :
                _score_tolerance(col,tolerances)/norm(col)
            if abs(_bound_score(col,r)) <= tol
                _retry_equal_probes!(col,residual,p,j,r,plus,minus,rp;split=true) ||
                    return nothing
                # Keep the resolved scale on subsequent iterations.
                isnothing(radii) || (radii[j] = min(plus[j]-p[j],p[j]-minus[j]))
            end
        elseif directional && !isnothing(radii) && atbound && !all(iszero,r)
            col = view(J,:,j)
            score = _bound_score(col,r)
            isfinite(score) || return nothing
            if (okp ? score : -score) >= 0
                h = _check_bound_slope!(col,residual,p,j,r,okp ? plus : minus,score)
                isnothing(h) && return nothing
                # If this coordinate enters the box, keep subsequent differences
                # local instead of immediately spanning the same minimum again.
                radii[j] = h
            else
                radii[j] = Inf
            end
        end
    end
    all(isfinite, J) ? J : nothing
end

# The score of a column is a sum over outputs, and each term is judged by the
# tolerance of its own output. A flow in m^3/s next to a pressure in Pa would
# otherwise always look settled.
_score_tolerance(col, tolerances) =
    sum(k -> norm(_rows(col,k,length(tolerances)))*tolerances[k], eachindex(tolerances))

# Rounding error of the sum of squares over each output.
_loss_rounding(rows, level) = @. 4eps(Float64)*rows*(rows + level)

_output_norms(r, ny) = [norm(_rows(r,k,ny)) for k in 1:ny]

# Gain in the sum of squares from r to t. The gain of a small output can hide
# in the rounding of a large one, and that rounding must not decide.
function _loss_gain(t, r, level)
    ny = length(level)
    ny == 1 && return sum(abs2,r) - sum(abs2,t)
    gains = [sum(((a,b),) -> (b-a)*(b+a), zip(_rows(t,k,ny),_rows(r,k,ny))) for k in 1:ny]
    resolved = abs.(gains) .> _loss_rounding(_output_norms(r,ny), level)
    any(resolved) ? sum(gains[resolved]) : sum(abs2,r) - sum(abs2,t)
end

# Accept only gains. Progress in a large output must not pay for a step that
# throws a small one off its signal, from where it may not come back.
function _improves(t, r, level)
    all(isfinite, t) || return false
    ny = length(level)
    thrown = ny > 1 && any(_output_norms(t,ny) .> max.(2 .* _output_norms(r,ny), level))
    !thrown && _loss_gain(t,r,level) > 0
end

# How much would an undamped Gauss-Newton step lower the squared residual of
# each output? A small damped step or a small actual gain proves nothing: the
# penalty can hold back a weak direction, and a curved law can jump from one
# side of its minimum to the other. B = Q*R has unit columns, R = U*S*V', and
# h = V'*(B'*r). Along a singular value s an error E of the derivatives gives a
# false promise of up to E/s of the residual. Leave out what that explains. The
# step moves the output by -Q*(U*c) with c = h./S. A change that other outputs pay
# for counts only as far as the sum gains. A rise counts like a gain: a fit
# that approaches its minimum from alternating sides promises both in turn.
function _promised_gains(Q, r, F, h, rows, parts)
    ny = length(rows)
    noise = cbrt(eps(Float64))^2 .* (abs.(F.V)' * (parts'*rows))
    c = [abs(h[i]) > noise[i] ? h[i]/F.S[i] : 0.0 for i in eachindex(h)]
    move = -(Q.Q*[F.U*c; zeros(length(r)-length(F.S))])
    total = sum(abs2,c)
    map(1:ny) do k
        own = -sum(((m,x),) -> m*(2x+m), zip(_rows(move,k,ny),_rows(r,k,ny)))
        min(abs(own), total)
    end
end

# Box-constrained, damped Gauss-Newton on unit columns. The step comes from the
# singular values of the triangular factor, without the normal matrix. Rejected
# steps reuse the Jacobian. For each output `level` is the norm of the measured
# signal in the units of the residual, and `spread` the same about its mean.
# `radii` returns the difference steps that resolved a narrow response.
function _local_lsq(residual, initial, lo, hi, maxiter, atol, rtol, max_bytes;
                    level=[1.0], spread=level, radii=fill(Inf,length(initial)), probes...)
    p = copy(initial)
    r = residual(p)
    raw = sum(abs2, r)
    trace = [(iteration=0, loss=raw, trial_loss=raw, accepted=isfinite(raw),
              damping=1e-3, step=0.0, parameters=copy(p))]
    # A free run that grows without bound shows one direction only, and the search ends
    # far from any minimum. A residual of 1000 times the signal is no solution. A large
    # output would hide this for a small one, so each is compared with its own signal.
    function result(reason, converged=false)
        if converged && any(_output_norms(r,length(level)) .> 1e3 .* level)
            reason, converged = :diverged, false
        end
        (; initial, parameters=copy(p), loss=last(trace).loss, converged, reason, trace)
    end
    isfinite(raw) || return result(:invalid_start)
    # Squares of a residual near 1e-170 are zero and make every point look
    # equally good. A power of two rescales without rounding.
    ny = length(level)
    largest = max(maximum(level), norm(r))
    unit = iszero(largest) ? 1.0 : exp2(exponent(largest))
    rescale(x) = x isa Vector{Float64} ? x ./ unit : x
    scaled(q) = rescale(residual(q))
    squares(x) = sum(abs2,x)*unit*unit
    r = rescale(r)
    level = [iszero(s) ? n : s/unit for (s,n) in zip(level,_output_norms(r,ny))]
    # An output that never varies has only its level to compare with.
    spread = [iszero(v) ? s : v/unit for (v,s) in zip(spread,level)]
    # Guard the dense Jacobian, active columns, their factors and a QR copy.
    n, q = length(r), length(p)
    4 * (big(n) + q) * q * sizeof(Float64) <= max_bytes ||
        throw(ArgumentError("dense solver too large for max_bytes; reduce parameters or samples"))
    reproduced(rows) = rows .<= atol .* spread
    damping = 1e-3
    J = nothing
    local g, h, F, Q, rows, parts
    active = Int[]
    scales = Float64[]
    settled(floor) = all(reproduced(rows) .| (_promised_gains(Q,r,F,h,rows,parts) .<= floor))
    for k in 1:maxiter
        if isnothing(J)
            rows = _output_norms(r,ny)
            # What is reproduced to `atol` of its variation needs no more.
            tolerances = [done ? x : rtol*x for (x,done) in zip(rows,reproduced(rows))]
            J = _residual_jacobian(scaled, p, r, lo, hi, radii, tolerances; level, probes...)
            isnothing(J) && return result(:invalid_jacobian)
            # Scale each direction before testing stationarity. Otherwise
            # merely converting both signals from metres to micrometres
            # changes the gradient by twelve orders of magnitude.
            scales = [norm(col) for col in eachcol(J)]
            all(isfinite, scales) || return result(:invalid_jacobian)
            # A parameter without effect here has a column of zeros. It adds a
            # singular value of rounding errors and says nothing about progress,
            # so it stays where it is until another parameter gives it an effect.
            acts = .!iszero.(scales)
            for j in findall(acts)
                @views J[:,j] ./= scales[j]
            end
            g = J' * r
            all(isfinite, g) || return result(:invalid_jacobian)
            active = [j for j in findall(acts)
                      if !(p[j] == lo[j] && g[j] >= 0 || p[j] == hi[j] && g[j] <= 0)]
            isempty(active) && return result(:gradient, true)
            B = J[:,active]
            Q = qr(B)
            F = _svd(Q.R)
            h = F.Vt*g[active]
            # How strongly each parameter acts on each output.
            parts = [norm(_rows(view(B,:,j),k,ny)) for k in 1:ny, j in axes(B,2)]
            all(j -> abs(g[j]) <= _score_tolerance(view(J,:,j),tolerances), active) &&
                settled(rtol .* rows.^2) && return result(:gradient, true)
        end
        step = -(F.V*(h ./ (F.S.^2 .+ damping))) ./ scales[active]
        all(isfinite, step) || return result(:invalid_step)
        candidate = copy(p)
        candidate[active] = clamp.(p[active] .+ step, lo[active], hi[active])
        moved = abs.(candidate .- p)
        trial = all(isfinite, candidate) ? scaled(candidate) : nothing
        trial_loss = isnothing(trial) ? Inf : squares(trial)
        accepted = !isnothing(trial) && _improves(trial,r,level)
        loss = accepted ? trial_loss : last(trace).loss
        push!(trace, (iteration=k, loss, trial_loss, accepted, damping,
                      step=norm(moved,Inf), parameters=copy(accepted ? candidate : p)))
        if accepted
            small_loss = sum(abs2,r) - sum(abs2,trial) <= rtol*sum(abs2,r)
            small_step = all(j -> moved[j] <= atol + rtol*abs(candidate[j]), active)
            # Clipping a joint step can make both the move and the loss
            # decrease tiny while another coordinate still needs a large
            # change. Moving a free parameter can also reverse the gradient of
            # an excluded one. Recheck the projected gradient at a bound first.
            interior = all(j -> lo[j] == hi[j] || lo[j] < candidate[j] < hi[j], eachindex(p))
            # `settled` asks what an undamped step promises, so a short damped one is no proof.
            done = (small_step || small_loss) && interior &&
                (small_step && all(reproduced(_output_norms(trial,ny))) ||
                 settled(rtol .* rows.^2))
            p, r, J = candidate, trial, nothing
            done && return result(small_step ? :step : :loss, true)
            damping = max(damping/3, eps(Float64))
        else
            # The loss cannot show a gain below the rounding of the output and
            # of the parameters. If a full step promises no more than that, or
            # next to nothing, and fails, the search is over. The gradient
            # belongs to this very point, so bounds need no recheck.
            resolution = level .+ parts*(scales[active] .* abs.(p[active]))
            floor = max.(100rtol .* rows.^2, _loss_rounding(rows,resolution))
            damping <= 0.1 && !isnothing(trial) &&
                all(_output_norms(trial,ny).^2 .<= rows.^2 .+ floor) && settled(floor) &&
                return result(:loss, true)
            damping *= 10
            damping > 1e14 && return result(:stalled)
        end
    end
    result(:maxiter)
end

# Can the record tell the free parameters apart, to first order at p?
# Divide each Jacobian column by its norm, so units do not matter, and look at
# the singular values. The exact ones are out of reach. By Weyl's inequality
# an error E in the matrix moves each of them by at most norm(E), so a value
# below norm(E) could be zero. Two steps, h and h/2, estimate E column by
# column: their slopes differ by 3/4 of the truncation error at h, plus the
# rounding errors of both. Twice that difference covers the error at h. Two
# slopes can agree by luck, so count at least eps^(2/3) per column.
#
# The same errors shift the minimum along the singular direction i by up to
# noise[i]/S[i] of the output. The rank test keeps that small beside the total
# residual. It can still be large beside the residual of a small output, which
# then has its minimum elsewhere without a visible effect on the sum.
function _local_rank(residual, p, lo, hi, radii; level=[1.0], floors=zero(level), probes...)
    q, ny = length(p), length(level)
    free = findall(lo .!= hi)
    column_norms, weakest = fill(NaN,q), zeros(q)
    summary(rank, values, cutoff, unidentified, unresolved_outputs=Int[]) =
        (; rank, condition=isempty(values) ? NaN : iszero(last(values)) ? Inf : first(values)/last(values),
           singular_values=values, cutoff, column_norms, weakest, unidentified, unresolved_outputs)
    isempty(free) && return summary(0, Float64[], NaN, Int[]), Symbol[]
    r = residual(p)
    steps = fill(NaN,q)
    slopes(steps) = all(isfinite,r) ?
        _residual_jacobian(residual, p, r, lo, hi, copy(radii); level, probes..., steps,
                           directional=false) : nothing
    J = slopes(steps)
    K = isnothing(J) ? nothing : slopes(steps ./ 2)
    isnothing(K) && return summary(-1, Float64[], NaN, Int[]), [:rank_ambiguous]
    errors = Float64[]
    flat, seen = Int[], Int[]
    for j in free
        scale = norm(view(J,:,j))
        column_norms[j] = scale
        change = norm(view(J,:,j) - view(K,:,j))
        if iszero(scale) && iszero(change)
            push!(flat,j)
            continue
        end
        push!(seen,j)
        push!(errors, max(cbrt(eps(Float64))^2, iszero(scale) ? 1.0 : min(1.0,change/scale)))
        iszero(scale) || (J[:,j] ./= scale)
    end
    cutoff = 2norm(errors)
    # Fewer residuals than parameters leave exact zeros at the end.
    B = J[:,seen]
    n, m = size(B)
    rows = _output_norms(r,ny)
    parts = [norm(_rows(view(B,:,i),k,ny)) for k in 1:ny, i in 1:m]
    F = _svd(n < m ? [B; zeros(m-n,m)] : B)
    values = [F.S; zeros(length(flat))]
    # With slopes this uncertain a small value proves nothing either way.
    resolved = cutoff <= 1e-3
    null = [i > n || resolved && F.S[i] <= cutoff for i in 1:m]
    unidentified = copy(flat)
    if any(null)
        # The computed null space is itself tilted by up to norm(E)/gap. The
        # largest share of a unit vector is at least 1/sqrt(m).
        gap = all(null) ? 0.0 : F.S[findlast(!,null)]
        least = min(max(1e-3,cutoff/gap), 0.5/sqrt(m))
        append!(unidentified, seen[[norm(F.V[i,null]) > least for i in 1:m]])
    end
    if isempty(flat)
        weakest[seen] = F.V[:,end]
        weakest .*= sign(weakest[argmax(abs.(weakest))])
    else
        weakest[first(flat)] = 1.0
    end
    noise = abs.(F.V)' * (errors .* (parts'*rows))
    shift(k) = norm([null[i] ? 0.0 : noise[i]/F.S[i]*norm(_rows(view(F.U,1:n,i),k,ny)) for i in 1:m])
    unresolved = ny == 1 ? Int[] : [k for k in 1:ny if rows[k] > floors[k] && shift(k) > 0.1rows[k]]
    warnings = Symbol[]
    isempty(unidentified) || push!(warnings,:unidentified)
    any(i -> !null[i] && F.S[i] <= 10cutoff, 1:m) && push!(warnings,:rank_ambiguous)
    isempty(unresolved) || push!(warnings,:unresolved_output)
    summary(count(>(cutoff),values), values, cutoff, sort!(unidentified), unresolved), warnings
end

function _optimize_model(build_model, ds, initial; objective, horizon=1,
                         limit=Inf, weighting=:rows, start=nothing, maxiter=30,
                         lower=nothing, upper=nothing, typical=nothing, starts=1, seed=0,
                         atol=1e-10, rtol=1e-8, max_bytes=512*1024^2)
    p = _parameters(initial)
    bounds(b, default) = isnothing(b) ? fill(default, length(p)) : _parameters(b; bounds=true)
    lo, hi = bounds(lower, -Inf), bounds(upper, Inf)
    size(lo) == size(hi) == size(p) || throw(DimensionMismatch("bounds must match parameters"))
    all(lo .<= p) && all(p .<= hi) || throw(ArgumentError("initial point outside bounds"))
    # Without advice the start gives the size of a parameter. It can be zero
    # or far too small, so allow wider probes up to one unit or the box.
    sizes = isnothing(typical) ? abs.(p) : _parameters(typical)
    size(sizes) == size(p) || throw(DimensionMismatch("typical sizes must match parameters"))
    isnothing(typical) || all(>(0), sizes) || throw(ArgumentError("typical sizes must be positive"))
    reach = isnothing(typical) ? min.(1.0, hi .- lo) : sizes
    _opt_integer(starts) && 1 <= starts <= typemax(Int) ÷ sizeof(Int) ||
        throw(ArgumentError("starts must be a positive integer with a representable result length"))
    _opt_integer(seed) && seed >= 0 || throw(ArgumentError("seed must be a nonnegative integer"))
    starts == 1 || all(isfinite, hi - lo) ||
        throw(ArgumentError("multistart requires finite intervals for all parameters"))
    _opt_integer(maxiter) && 0 <= maxiter <= typemax(Int) ||
        throw(ArgumentError("maxiter must be a nonnegative integer in range for Int"))
    _opt_integer(max_bytes) && max_bytes > 0 ||
        throw(ArgumentError("max_bytes must be a positive integer"))
    _opt_real(atol) && _opt_real(rtol) && 0 <= atol < 1 && 0 <= rtol < 1 ||
        throw(ArgumentError("atol and rtol must be real numbers in [0,1)"))
    residual(q) = _objective_residuals(build_model(q), ds; objective, horizon,
                                        limit, weighting, start)
    m = build_model(p)
    k0 = _first_scored(m, ds; objective, horizon, limit, weighting, start)
    weights = _score_weights(ds, k0, length(m.equations), weighting)
    # Size of each output, about zero and about its mean, in residual units.
    outputs = [[Float64.(view(d.y,k,k0:length(d))) for d in ds] for k in eachindex(m.equations)]
    size_of(ys) = norm(w*norm(y) for (y,w) in zip(ys,weights))
    level = size_of.(outputs)
    spread = map(outputs) do ys
        centre = sum(sum,ys)/sum(length,ys)
        size_of([y .- centre for y in ys])
    end
    rng = MersenneTwister(seed)
    radii = [fill(Inf, length(p)) for _ in 1:Int(starts)]
    runs = map(1:Int(starts)) do i
        q = i == 1 ? p : lo .+ (hi .- lo) .* rand(rng, length(p))
        _local_lsq(residual, q, lo, hi, Int(maxiter), atol, rtol, max_bytes;
                   level, spread, sizes, reach, radii=radii[i])
    end
    best = argmin([r.loss for r in runs])
    if starts > 1 && length(level) > 1
        ends = [residual(r.parameters) for r in runs]
        best = foldl((i,j) -> all(isfinite,ends[j]) && !(_loss_gain(ends[j],ends[i],level) <= 0) ? j : i,
                     eachindex(runs))
    end
    winner = runs[best]
    identifiability, warnings = _local_rank(residual, winner.parameters, lo, hi, radii[best];
                                            level, sizes, reach, floors=atol .* spread)
    merge(winner, (; model=build_model(winner.parameters), identifiability, warnings, runs, best,
                    seed, objective, horizon, limit, weighting, start))
end

"""
    fitmap(spec::ParametricMap, trials, initial; objective=:prediction,
           lower=nothing, upper=nothing, typical=nothing, starts=1, seed=0,
           maxiter=30, kwargs...)

Estimate the parameters of a supplied scalar equation by damped nonlinear
least squares. The initial parameter vector is always tried first. Additional
starts use independent uniform coordinates inside finite bounds and a local
seeded generator. The smallest final training loss wins, even if unconverged.
With several outputs, differences within the rounding of a large one do not count.
Inspect `.converged`, `.reason`, `.warnings` and `.runs` before using `.model`
or `.parameters`. The warning `:unidentified` means that the record does not
determine the parameters listed in `.identifiability.unidentified`, to first
order at the returned point. `:rank_ambiguous` means that this could not be
decided. `:unresolved_output` means that a larger coupled output hides where the
outputs in `.identifiability.unresolved_outputs` have their minimum. Rescale the
outputs then. `.identifiability` also holds the rank, condition, singular values and
cutoff of the unit-column Jacobian (`singular_values`), its `column_norms` and the weakest direction.
It says nothing about other solutions elsewhere or about statistical precision.

Returns the fields `initial`, `parameters`, `loss`, `converged`, `reason`,
`trace`, `model`, `identifiability`, `warnings`, `runs`, `best`, `seed`,
`objective`, `horizon`, `limit`, `weighting` and `start`. `runs` holds one local
fit per start and `best` is the index of the winner, whose `initial` point,
`loss` and iteration `trace` are repeated at the top level. A step of the trace has the `trial_loss` that it reached, whether it
was `accepted`, and its `damping`.

The keywords `horizon`, `limit`, `weighting` and `start` belong to the objective.
Uses the objectives and scoring options of [`model_loss`](@ref).
Supply ordered numeric vectors, tuples or ranges for parameters and bounds.
Use finite initial values. Bounds may include explicit infinities for one start.
Use positive integers for `starts` and `max_bytes`, nonnegative integers for
`maxiter` and `seed`, and real tolerances `atol` and `rtol` in `[0,1)`.
Boolean flags are invalid for numeric controls.
Derivatives are finite differences with a step of `6e-6` times the larger of
`abs(p)` and the parameter's typical size. Pass `typical`, one positive number
per parameter in its own unit, when the start does not show that size. The
default is `abs.(initial)`. The step also widens if the effect of a parameter is
close to the rounding of the output. At zero, or if no output responds, it grows
within the box until one does. A law that fails there only limits the step.
At nonzero residual, a one-sided slope that would exclude a free coordinate
at a bound is checked at up to five smaller distances. Unresolved directions
return `:invalid_jacobian`. Choose units that resolve the response.
The solver stops with `:gradient`, `:step` or `:loss` if the projected
gradient, the last step or the last decrease is small and every output has
settled. An output has settled if an undamped Gauss-Newton step promises to
lower its squared residual by at most `rtol` of its value, or if its residual
is at most `atol` times the variation of the measured output. A step is small
if each free parameter moves by at most `atol + rtol * abs(p)` in its own
units. When a free coordinate lands on a bound, the next iteration checks the
projected gradient first. A nearly undamped step that fails also ends with
`:loss` if it promised less than `100 * rtol` or the rounding of the loss.
If the search comes to rest with the residual of an output above 1000 times its
signal, it ends with `:diverged` and `converged=false`.
At apparent stationarity, strongly curved two-sided probes can hide a
narrow response. Up to five smaller pairs check the slope. An unresolved
check returns `:invalid_jacobian` and keeps the accepted parameters.
"""
function fitmap(spec::ParametricMap, trials, initial; objective=:prediction, kwargs...)
    ds = _records(trials)
    Report(:fitmap, _optimize_model(p -> _map_model(spec, ds, p), ds, initial; objective, kwargs...))
end

"""
    refine(model, trials; objective=:simulation, kwargs...)

Re-estimate the existing deterministic support with the fit's coefficients
as the initial point. Bounds and returned parameters follow equation order,
then each equation's stored coefficient order. The original model is unchanged.
Uses the same controls and result format as [`fitmap`](@ref): keywords
`horizon`, `limit`, `weighting`, `start`, `lower`, `upper`, `typical`, `starts`,
`seed`, `maxiter`, `atol`, `rtol` and `max_bytes`, and the fields `initial`,
`parameters`, `loss`, `converged`, `reason`, `trace`, `model`, `identifiability`,
`warnings`, `runs`, `best`, `seed`, `objective`, `horizon`, `limit`, `weighting`
and `start`. For a bound parametric map, use `fitmap` to change the map's
internal parameters.

The default free run suits noise in the sensor. With noise inside the process
and feedback it moves a correct least-squares fit to a biased one and still
converges. Use `objective=:prediction` there. The manual's section on physical
equations compares the objectives.

Evidence: **synthetic evidence**. One simulated loop, 40 records, from
`examples/training_objectives.jl`.
"""
function refine(m::Model, trials; objective=:simulation, kwargs...)
    ds = _records(trials)
    any(eq -> any(_noise, eq.terms), m.equations) &&
        throw(ArgumentError("refine requires a deterministic support"))
    cs = [eq.coefficients for eq in m.equations]
    edges = cumsum([0; length.(cs)])
    rebuild(p) = with_parameters(m, [p[edges[i]+1:edges[i+1]] for i in eachindex(cs)], Float64)
    Report(:refine, _optimize_model(rebuild, ds, vcat(cs...); objective, kwargs...))
end
