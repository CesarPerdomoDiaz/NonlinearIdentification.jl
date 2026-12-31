# Column scaling preserves both spaces. No floating-point normal equations or n-by-n projector.
function _iv_space(A,rtol,scales=maximum(abs,A;dims=1); screen=false)
    scales[iszero.(scales)] .= 1
    B = Matrix{Float64}(A) ./ scales
    F = screen ? _svd(B) : _refined_svd(B)
    rotation = screen && _weak_direction(A,F.S) ? F.Vt : nothing
    r = count(>(rtol*first(F.S)),F.S)
    (;basis=F.U[:,1:r],rank=r,scaled=B,scales=vec(scales),rotation,spectrum=F.S)
end

# For the ordinary path use LAPACK. Near a numerical decision replay the
# original rows, since refining a rounded QR factor cannot restore lost rank.
_iv_svd(A::Matrix{Float64}) = _refined_svd(A)

# Julia's standard library has no BigFloat SVD. One-sided cyclic Jacobi
# needs only column rotations on the small replay factors. The stopping
# test is relative to each pair of column norms. Never square the condition
# number by solving normal equations.
function _iv_svd(A::Matrix{BigFloat})
    m,n = size(A)
    if m < n
        f = _iv_svd(Matrix(A'))
        return (U=f.V, S=f.S, V=f.U)
    end
    B = copy(A)
    V = Matrix{BigFloat}(I,n,n)
    tol = 16*max(m,n)*eps(BigFloat)
    floor = tol*maximum(abs,B)
    for _ in 1:64
        changed = false
        for j in 2:n, i in 1:j-1
            a,b = view(B,:,i),view(B,:,j)
            aa,bb = dot(a,a),dot(b,b)
            min(aa,bb) <= floor^2 && continue
            ab = dot(a,b)
            abs(ab) <= tol*sqrt(aa*bb) && continue
            t = (bb-aa)/(2ab)
            tangent = copysign(one(t),t)/(abs(t)+hypot(one(t),t))
            c = inv(sqrt(1+tangent^2))
            s = c*tangent
            for M in (B,V), k in axes(M,1)
                x,y = M[k,i],M[k,j]
                M[k,i],M[k,j] = c*x-s*y,s*x+c*y
            end
            changed = true
        end
        if !changed
            S = [norm(v) for v in eachcol(B)]
            order = sortperm(S;rev=true)
            for i in eachindex(S)
                iszero(S[i]) || (view(B,:,i) ./= S[i])
            end
            return (U=B[:,order], S=S[order], V=V[:,order])
        end
    end
    throw(EstimationError(:unidentified,"IV singular directions did not converge"))
end

# Append an observation to the common triangular factor of [X Z].
# The response is projected separately below in the same instrument basis.
function _iv_append!(R,row)
    for j in axes(R,1)
        iszero(row[j]) && continue
        r = hypot(R[j,j],row[j])
        c,s = R[j,j]/r,row[j]/r
        R[j,j] = r
        for k in j+1:size(R,2)
            a,b = R[j,k],row[k]
            R[j,k],row[k] = c*a+s*b,c*b-s*a
        end
    end
    nothing
end

# Iterate over the very same weighted data for a dense or a blocked fit.
# A replay needs the rows, not their ordinary triangular factor. Clearing
# consumed rows prevents unrelated overflow in the shared block driver.
function _iv_rows!(visit,A,source,n)
    if n == size(A,1)
        for i in 1:n
            visit(parent(A),i)
        end
    else
        _replay_block!(A,source) do data,i
            visit(data,i)
            fill!(view(data,i,:),zero(eltype(data)))
        end
    end
end

# Last resort for cancellation *between* first-stage coordinates. When
# Z has full column rank, the exact IV equations are
#   Z'Z λ + Z'X β = Z'y,    (Z'X)' λ = 0.
# Solve them over the original binary rationals only. With dropped
# instruments, require a certificate before returning the result.
function _iv_exact(A,source,n,p,R,r,cross)
    q = size(cross,1)
    if p == q
        return cross[:,1:p] \ cross[:,end]
    end
    idx = qr(Float64.(R[:,p+1:end]),ColumnNorm()).p[1:r]
    G = zeros(Rational{BigInt},r,q)
    norms = zeros(Rational{BigInt},q)
    z = similar(norms)
    _iv_rows!(A,source,n) do data,i
        for j in 1:q
            z[j] = Rational{BigInt}(data[i,p+j])
            norms[j] += z[j]^2
        end
        for j in 1:q, h in 1:r
            G[h,j] += z[idx[h]]*z[j]
        end
    end
    K = G[:,idx]
    H = cross[idx,1:p]
    M = [K H; H' zeros(Rational{BigInt},p,p)]
    solution = M \ [cross[idx,end];zeros(Rational{BigInt},p)]
    b = solution[r+1:end]
    # Zero moments for all instruments also vanish on any retained
    # subspace. Otherwise a subset must span Z exactly. Never undo a
    # deliberate SVD truncation by solving a different IV problem.
    if r < q && cross[:,1:p]*b != cross[:,end]
        weights = K \ G
        all(j -> dot(view(weights,:,j),view(G,:,j)) == norms[j],1:q) ||
            throw(EstimationError(:unidentified,"unresolved IV cancellation after instrument truncation"))
    end
    b
end

# Record the original weighted observations in a small QR factor and
# their cross products Z' * [X y]. Accumulate the latter as exact binary
# rationals. A sequence such as 1e200 + 1 - 1e200 defeats even a fixed
# extended precision. No floating-point Gram matrix is formed.
function _iv_replay(A,source,p,n)
    k = size(A,2)
    # A square factor also for fewer rows. A column that depends on earlier ones has a zero pivot
    # and leaves its row to a later one.
    R = zeros(BigFloat,k,k)
    peaks = zeros(Float64,k+1)
    row = Vector{BigFloat}(undef,k)
    values = Vector{Rational{BigInt}}(undef,k+1)
    cross = zeros(Rational{BigInt},k-p,p+1)
    _iv_rows!(A,source,n) do data,i
        for j in 1:k+1
            v = data[i,j]
            peaks[j] = max(peaks[j],abs(v))
            values[j] = Rational{BigInt}(v)
            j <= k && (row[j] = BigFloat(v))
        end
        for j in 1:p+1, h in 1:k-p
            cross[h,j] += values[p+h] * values[j>p ? k+1 : j]
        end
        _iv_append!(R,row)
    end
    peaks[iszero.(peaks)] .= 1
    R ./= transpose(peaks[1:k])
    moments = BigFloat.(cross) ./ peaks[p+1:k] ./ transpose([peaks[1:p];peaks[end]])
    R,moments,peaks,cross
end

# A close decision on the ordinary path requests a more accurate replay.
# This width never serves as a rejection threshold.
function _iv_close(S,tol,width)
    hi = first(S)
    iszero(hi) || last(S) <= width*hi || any(v -> abs(v-tol*hi) <= width*hi,S)
end

# Recover v * peak * 2^e / scale. Two 53-bit significands can be
# multiplied exactly in an integer. Round the quotient once, including
# subnormals, independently of the caller's BigFloat settings.
_iv_integer(a) = Int64(ldexp(significand(Float64(a)),52))
function _iv_restore(v::Float64,peak,scale,e)
    (iszero(v) || iszero(peak)) && return 0.0
    num = BigInt(_iv_integer(v)) * _iv_integer(peak)
    shift = exponent(v) + exponent(peak) - exponent(scale) + e - 52
    _inference_round(num,BigInt(_iv_integer(scale)),shift)
end
_iv_restore(v::BigFloat,peak,scale,e) = Float64(ldexp(v*peak/scale,e))

# The ordinary and replay paths both use this final stage. D and rhs
# are in identical first-stage coordinates. Undo a blocked right rotation
# before restoring the original physical column scales.
function _iv_finish(D,rhs,C,doubt,scales,peak,exponent_y,rotation,tol,min_strength,
                    width,resolution,amplification;exact=nothing)
    angles = _iv_svd(C).S
    margin = width*amplification
    if !iszero(width) && (last(angles) <= margin || abs(last(angles)-tol) <= margin ||
            abs(last(angles)-min_strength) <= margin)
        return nothing
    end
    cosines = clamp.(Float64.(angles),0.,1.)
    strength = last(cosines)
    limit = max(tol,resolution*amplification)
    strength > limit && strength >= min_strength ||
        throw(EstimationError(:weak_instruments,"minimum canonical cosine is $strength" *
            (strength <= limit < strength+doubt.angle ? ", within rounding from the limit $(Float64(limit))" : _open_instruments(doubt))))
    projected = _iv_svd(D)
    !iszero(width) && _iv_close(projected.S,tol,width) && return nothing
    p = length(projected.S)
    floor = max(tol,resolution)*first(projected.S)
    last(projected.S) > floor || throw(EstimationError(:unidentified,"rank deficient projected design" *
        (last(projected.S)+doubt.move > floor ? ", within rounding from the limit" : _open_instruments(doubt))))
    clear = strength > limit+doubt.angle && (strength-doubt.angle)*doubt.weakest > floor
    low = clear ? p : min(p-1,count(>(floor+doubt.move),projected.S))
    rank_range = min(low,first(doubt.x.range),first(doubt.z.range)):p
    target = projected.U' * rhs
    !iszero(width) && !iszero(peak) && norm(target) <= margin && return nothing
    b = projected.V * (target ./ projected.S)
    isnothing(rotation) || (b = rotation' * b)
    if !iszero(width) && !iszero(peak)
        # A zero term alongside well-resolved terms is common. Recheck
        # an individual coefficient only if restoring units magnifies
        # roundoff or risks losing it to underflow. Compare exponents
        # rather than forming an extreme physical scale ratio.
        close = margin*norm(rhs)/last(projected.S)
        ty = exponent(peak) + exponent_y
        any(i -> abs(b[i]) <= close && abs(ty-exponent(scales[i])) >= -exponent(width),
            eachindex(b)) && return nothing
    end
    # A resolved projection can still have a coefficient indistinguishable
    # from zero in scaled coordinates. Large physical units amplify this.
    if !isnothing(exact) && !all(iszero,rhs) &&
            minimum(abs,b)*last(projected.S) <= resolution*amplification*norm(rhs)
        b = try
            exact()
        catch err
            err isa SingularException || rethrow()
            throw(EstimationError(:unidentified,"unresolved exact IV equations"))
        end
        coeffs = Float64.(b)
    else
        coeffs = [_iv_restore(b[i],peak,scales[i],exponent_y) for i in eachindex(b)]
    end
    all(isfinite,coeffs) || throw(EstimationError(:overflow,"nonfinite IV coefficients"))
    any(i -> !iszero(b[i]) && iszero(coeffs[i]),eachindex(b)) &&
        throw(EstimationError(:underflow,"IV coefficient below working precision, rescale channels"))
    (;coeffs,cosines,strength,rank=doubt.z.rank,condition=Float64(first(projected.S)/last(projected.S)),
      rank_range,instrument_rank_range=doubt.z.range)
end

# The later decisions are made for one rank of the instruments, and rounding can allow another.
_open_instruments(doubt) = length(doubt.z.range) == 1 ? "" :
    ", and rounding allows the rank of the instruments to be $(first(doubt.z.range)) to $(last(doubt.z.range))"

# All moves of columns that are scaled by their peaks. `s` are the singular values, whose norm is that of all columns.
_peak_moves(::Nothing,peaks,js,s) = 0.0
function _peak_moves(rounding,peaks,js,s)
    r = rounding[js]
    norms = [_rounding_norm(r,j) for j in r.columns]
    norm(_shares(norms,peaks))+maximum(r.share[r.columns])*norm(s)
end

# Decide the ranks of the regressors and the instruments from their singular values, on
# columns scaled by their peaks, with the rule of `fit`. Then bound what rounding of the
# data can do later. It turns the space of X or Z by at most its size over the smallest
# singular value kept, for Z less the first one dropped, and a cosine by both angles.
# The projected design X*w has at least the length cosine*norm(X*w), and none of its
# singular values changes by more than `move`.
function _iv_doubt(sx,sz,xpeaks,zpeaks,n,cutoff,data,weighting)
    p = length(xpeaks)
    (;spacing,rounding,unlike) = data
    # The product with a record weight rounds Float64 records a second time.
    again = weighting === :records ? eps()/2 : 0.0
    lost(peaks,s) = _underflow_doubt(peaks,_stored_floor(Float64,n))+again*norm(s)
    level_x,level_z = _peak_moves(rounding,xpeaks,1:p,sx),_peak_moves(rounding,zpeaks,p+1:p+length(zpeaks),sz)
    x = _rank_decision(sx,p,spacing;rtol=cutoff,extra=lost(xpeaks,sx),level=level_x)
    z = _rank_decision(sz,length(zpeaks),spacing;rtol=cutoff,extra=lost(zpeaks,sz),level=level_z)
    if x.rank < p || z.rank < p
        name,d = x.rank < p ? ("regressors",x) : ("instruments",z)
        throw(EstimationError(:unidentified,"the rank of the $name is $(d.rank) and must be " *
            (d === x ? "$p" : "at least $p") * (unlike ? " at the precision of the coarsest signal" : "") * (length(d.range) == 1 ? "" :
            ", but rounding allows $(first(d.range)) to $(last(d.range))")))
    end
    size_x = spacing/2*norm(sx)+lost(xpeaks,sx)+level_x
    size_z = spacing/2*norm(sz)+lost(zpeaks,sz)+level_z
    turn = size_z/(sz[z.rank]-(z.rank < length(sz) ? sz[z.rank+1] : 0))
    # In extended precision a part of 1e-38 would decide a tie, which means nothing in a first-order bound.
    (;x,z,angle=Float64(size_x/last(sx)+turn),move=Float64(size_x+turn*first(sx)),weakest=last(sx)-size_x)
end

function _iv_precise(A,source,p,n,tol,min_strength,data)
    _check_extended_precision()
    R,H,peaks,cross = _iv_replay(A,source,p,n)
    x,z = _iv_svd(R[:,1:p]),_iv_svd(R[:,p+1:end])
    # Even rtol=0 cannot certify directions below replay precision.
    resolution = 32*max(n,length(peaks))*eps(BigFloat)
    cutoff = max(tol,resolution)
    doubt = _iv_doubt(x.S,z.S,peaks[1:p],peaks[p+1:end-1],n,cutoff,data,source.weighting)
    r = doubt.z.rank
    # H = Z' * [X y]. With Qz = Z * Vz / Sz, recover Qz' * [X y]
    # without subtracting nearly equal rounded projection coordinates.
    joined = (view(z.V,:,1:r)' * H) ./ z.S[1:r]
    D = joined[:,1:p]
    C = (D*x.V) ./ transpose(x.S)
    # Forming C from the small cross products involves both inverse
    # singular spectra. Include both in the replay resolution check.
    amp = (first(x.S)/last(x.S)) * (first(z.S)/z.S[r])
    exact = () -> _iv_exact(A,source,n,p,R,r,cross)
    _iv_finish(D,joined[:,end],C,doubt,peaks,peaks[end],0,nothing,tol,min_strength,
               0.,resolution,amp;exact)
end

function _iv_fast(x,z,y,ey,n,tol,min_strength,width,data,weighting)
    # A rotated block replay has no stored spectrum. Its factor is small.
    sx = hasproperty(x,:spectrum) ? x.spectrum : svdvals(x.scaled)
    sz = hasproperty(z,:spectrum) ? z.spectrum : svdvals(z.scaled)
    (_iv_close(sx,tol,width) || _iv_close(sz,tol,width)) && return nothing
    doubt = _iv_doubt(sx,sz,x.scales,z.scales,n,tol,data,weighting)
    Q = z.basis
    D = Q' * x.scaled
    C = Q' * x.basis
    amp = first(sx)/last(sx) + first(sz)/sz[z.rank]
    _iv_finish(D,Q' * _unitpeak(y),C,doubt,x.scales,maximum(abs,y),ey,x.rotation,
               tol,min_strength,width,0.,amp)
end

_exogenous_form(t) = !(t.kind in (:y,:e)) && all(_exogenous_form,t.args)

# _matrix chooses its buffer precision from the records. Use the same lazy
# scalar widening as mixed records, including on every blocked replay.
struct _IVRecord{A<:AbstractMatrix{Float64}}
    y::A
    u::A
    id::String
end
_IVRecord(d::Experiment{Float32}) =
    _IVRecord(_probe_signal(Float64,d.y),_probe_signal(Float64,d.u),d.id)
Base.length(d::_IVRecord) = size(d.y,2)

# Keep the Float32 record-weight loss check without narrowing a design
# entry or re-evaluating a callback. Only the wide product enters the fit.
struct _IVRecordWeights <: _RecordWeighting end
struct _IVScale
    wide::Float64
    source::Float32
end
function _record_scales(::Type{Float64},n,::_IVRecordWeights)
    s = _IVScale(inv(sqrt(Float64(n))),inv(sqrt(Float32(n))))
    s,s
end
Base.:*(s::_IVScale,x::Float64) = s.wide*x
@inline function _lost_weight(x::Float64,s::_IVScale,z::Float64)
    _lost_weight(x,s.wide,z) && return true
    a = Float32(x)
    isfinite(a) && _lost_weight(a,s.source,a*s.source)
end

# Check dispatch without probing a possibly domain-restricted callback.
function _iv_check_basis(t)
    if t.kind === :basis && !applicable(t.f,ntuple(_ -> 0.0,length(t.args))...)
        throw(ArgumentError("fitiv basis $(t.key) must accept Float64 inputs (arity $(length(t.args)))"))
    end
    foreach(_iv_check_basis,t.args)
end

"""
    fitiv(spec::NARX, trials; instruments, contemporaneous_instruments=Int[],
          min_strength=0, rtol=nothing,
          weighting=:rows, blockrows=0, max_bytes=512*1024^2)

Fit a fixed, single-output equation by two-stage least squares. Supply
`instruments` as a vector of lagged input terms, usually functions of an
independently excited reference channel. To use a reference assigned at the
current tick, list its channel in `contemporaneous_instruments` explicitly.
The structural equation has separate lag-zero permissions. Include a
constant when appropriate.
The user must justify zero correlation with the structural disturbance. In
particular, feedback commands and measured outputs are generally endogenous.

Returns the fields `model`, `strength`, `canonical_cosines`, `instrument_rank`,
`rank_range`, `instrument_rank_range`, `warnings`, `regressors`, `instruments`,
`warmup`, `nrows`, `projected_condition`, `rtol`, `weighting` and
`instrument_terms`. `regressors` and `instruments` are column
counts, `instrument_rank` is the numerical rank of the instruments,
`instrument_terms` lists them and `nrows` counts the rows after `warmup`.
The `model` uses the ordinary prediction, simulation and storage API.
Both stages use the same rows, common warm-up and weights. Regressors and
instruments use Float64 inputs before evaluating products and callbacks,
matching the returned model. Custom functions must accept Float64 arguments
and be deterministic and side-effect free. For a sensor with a specific
rounding rule, implement that rule explicitly in the function.

`canonical_cosines` are singular values of the cross-product of orthonormal
bases for instruments and regressors. `strength` is the smallest cosine,
including any intercept.
It diagnoses sample alignment only. High alignment cannot prove exogeneity
or adequate instrument strength in the population. `min_strength` is an
optional inclusive threshold. The cosine must also strictly exceed
`rtol`, which defaults to the larger dictionary size times the source
precision epsilon, that of the coarsest record. With Float32 records, `weighting=:records` also checks for
subnormal weighting loss on the Float32 projection of each term and
response. That check does not change the Float64 design.
Numerical ranks use a strict cutoff of `rtol` times
the largest singular value. `projected_condition` refers to the projected
regressors scaled by their original weighted column peaks.

`rank_range` bounds the rank that the projected regressors could have if the recorded
numbers were rounded differently, and `instrument_rank_range` that of the instruments.
Neither sees what a function loses in its own arithmetic, see [`basis`](@ref).
If either holds more than one rank, `warnings` contains `:rank_ambiguous`. Do not
interpret the coefficients then. `:ill_conditioned` means that `projected_condition`
exceeds the reciprocal square root of the source precision epsilon. The equation of
`model` carries the same warnings.

Close numerical decisions can trigger a slower higher-precision replay
from the original weighted observations. Replay needs at least 128 bits
of `BigFloat` precision and round-to-nearest. Even with `rtol=0`, directions
unresolved by that replay are rejected. With `blockrows`, custom terms
may be evaluated again. `max_bytes` bounds the Float64 design buffer
including the response. Factorization and replay require additional workspace.
Rank failure raises [`EstimationError`](@ref). No standard errors or
automatic choice of instruments are supplied.
"""
function fitiv(spec::NARX,trials; instruments, contemporaneous_instruments=Int[],
               min_strength::Real=0, rtol=nothing,
               weighting=:rows, blockrows=0, max_bytes=512*1024^2)
    records = _records(trials)
    d = first(records)
    length(d.ynames)==1 || throw(ArgumentError("fitiv requires one output"))
    0 <= min_strength <= 1 || throw(ArgumentError("invalid minimum strength"))
    xs,wx = _resolve(spec,d)
    terms = only(xs)
    isempty(terms) && throw(ArgumentError("empty regressor dictionary"))
    instruments isa AbstractVector && !isempty(instruments) &&
        all(t -> t isa Term && _exogenous_form(t),instruments) ||
        throw(ArgumentError("instruments must be input terms or constants"))
    zs,wz = _resolve(NARX(instruments;contemporaneous=contemporaneous_instruments),d)
    zterms = only(zs)
    w = max(wx,wz)
    p,q = length(terms),length(zterms)
    q >= p || throw(ArgumentError("need at least as many instruments as regressors"))
    ts = [terms;zterms]
    foreach(_iv_check_basis,ts)
    T = mapreduce(r -> eltype(r.y),promote_type,records)
    ds = T === Float32 ? map(_IVRecord,records) : records
    mode = T === Float32 && weighting === :records ? _IVRecordWeights() : weighting
    ranges = blockrows isa Integer && blockrows > 0 ? fill((Inf,-Inf),p+q) : nothing
    powers = zeros(Int,p+q+1)
    A,y = _matrix(ts,ds,w,1;weighting=mode,blockrows,max_bytes,ranges,powers)
    # The coarsest signal decides what the data resolve, for all directions.
    spacings = _term_spacings(ts,records)
    spacing = _design_spacing(T,spacings)
    data = (;spacing,unlike=!isempty(_grades(T,spacings)),rounding=_record_rounding(ts,records,w,weighting;stored=false))
    tol = isnothing(rtol) ? max(p,q)*T(spacing) : Float64(rtol)
    0 <= tol < 1 || throw(ArgumentError("rtol must be in [0,1)"))
    n = sum(length(r)-w for r in ds)
    n >= p || throw(EstimationError(:unidentified,"fewer observations than regressors"))
    source = (;ts,ds,w,output=1,weighting=mode,errors=nothing,powers)
    compressed = blockrows > 0 && _compressed(A,ds,w)
    if compressed
        x,z = _blocked_iv!(A,source,p,ranges,tol)
    else
        x = _iv_space(view(A,:,1:p),tol)
        z = _iv_space(view(A,:,p+1:p+q),tol)
    end
    # Keep the source-precision replay window even though the buffer is
    # wider. Near-orthogonal Float32 signals still get the precise pass.
    steps = compressed ? cld(n,blockrows) : 0
    width = max(sqrt(Float64(eps(T))),8*steps*Float64(eps(T)))
    result = _iv_fast(x,z,y,powers[end],n,tol,min_strength,width,data,mode)
    isnothing(result) && (result = _iv_precise(A,source,p,n,tol,min_strength,data))
    physical = NARX(terms;warmup=w,contemporaneous=spec.contemporaneous)
    model = _specified(physical,d,result.coeffs,Float64)
    warnings = Symbol[]
    max(length(result.rank_range),length(result.instrument_rank_range)) > 1 && push!(warnings,:rank_ambiguous)
    p > 1 && result.condition > inv(sqrt(spacing)) && push!(warnings,:ill_conditioned)
    append!(only(model.equations).warnings,warnings)
    Report(:fitiv, (; model, strength=result.strength, canonical_cosines=result.cosines, instrument_rank=result.rank,
       rank_range=result.rank_range, instrument_rank_range=result.instrument_rank_range, warnings,
       regressors=p, instruments=q, warmup=w, nrows=n,
       projected_condition=result.condition, rtol=tol,
       weighting, instrument_terms=_snapshot(zterms)))
end
