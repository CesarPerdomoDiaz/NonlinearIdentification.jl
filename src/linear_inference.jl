# Fixed, full-rank least squares. The two public estimators share a single
# factorization path and one rank check.

# Float64 is the working format for both routines. In particular a finite
# BigFloat converted to zero is different from an observed zero.
function _inference_operand(x, a)
    if !(eltype(x) <: Union{Float16,Float32,Float64})
        for (u,v) in zip(x,a)
            isfinite(u) || throw(ArgumentError("nonfinite data"))
            isfinite(v) || throw(EstimationError(:overflow,"operand exceeds Float64 range"))
            !iszero(u) && iszero(v) &&
                throw(EstimationError(:underflow,"operand below Float64 range"))
        end
    end
    all(isfinite,a) || throw(ArgumentError("nonfinite data"))
    _ls_operand(a)
end

# Check the original sign as well as the Float64 cutoff. A request
# smaller than Float64 can represent must not become an explicit rtol=0.
function _inference_tolerance(tol)
    tol isa Real && !(tol isa Bool) && 0 <= tol < 1 ||
        throw(ArgumentError("invalid rank tolerance"))
    t = Float64(tol)
    t < 1 && (t > 0 || iszero(tol)) ||
        throw(ArgumentError("rank tolerance outside Float64 range"))
    t
end

# Bring the columns to similar lengths with exact binary shifts. Without them
# rounding in the long columns hides what a short one contributes, so that the
# units of the data would limit the result.
function _inference_design(X)
    A,ex = _inference_operand(X,Matrix{Float64}(X))
    lengths = norm.(eachcol(A))
    any(iszero,lengths) && throw(ArgumentError("rank-deficient design, column $(findfirst(iszero,lengths)) is zero"))
    shifts = _column_shifts(lengths)
    isnothing(shifts) && return A,fill(ex,length(lengths))
    ldexp.(A,shifts'),ex .- shifts
end

function _inference_basis(X,A,tol,rebuild)
    F = isnothing(rebuild) ? _refined_svd(A) : _refinement(rebuild)
    # Judge the rank on columns of unit length, as `fit` does.
    values = _graded_values(F.basis .* F.values' ./ norm.(eachcol(A)))
    ratio = last(values)/first(values)
    ratio > tol || _inference_refuse(X,ratio,tol)
    # Write A⁺ = R Q' with Q orthonormal. Avoid floating normal equations.
    Q = F.U
    R = F.V * Diagonal(1 ./ F.S)
    weak = !isnothing(rebuild) || _weak_direction(A,F.S)
    if weak
        # Rounding V can mix a weak direction into a well determined
        # coefficient. Rebuild A*V with compensation *before* dividing
        # by s. If (A*V)/S = Q*T, then A*(V/S/T) = Q.
        B = _rotate_design!(Q,A,F.Vt)
        B ./= transpose(F.S)
        all(isfinite,B) || throw(EstimationError(:unsupported,"unresolved design direction"))
        G = qr!(B)
        T = UpperTriangular(G.R)
        any(iszero,diag(T)) && throw(EstimationError(:unsupported,"unresolved design direction"))
        R = R/T
        Q = Matrix(G.Q)
        # With rtol=0, even an exact alias can leave a tiny nonzero
        # singular value. A rank-deficient A*R must be at least one unit
        # from Q in operator norm. Check the stronger Frobenius bound
        # with a factor-of-two safety margin and reuse the QR workspace.
        _rotate_design!(B,A,transpose(R))
        B .-= Q
        norm(B) < 0.5 || throw(EstimationError(:unsupported,
            "cannot resolve independent design directions, reparameterize the equation"))
    end
    all(isfinite,R) || throw(EstimationError(:overflow,"nonfinite least-squares inverse"))
    # The unrefined left singular space can leak at a scale proportional
    # to the condition number. The compensated rotation and QR above
    # rebuild that space for weak directions. This is a verification
    # trigger, never a rank decision or a rule for setting entries to zero.
    # Check cancellations beyond half the working digits as well. A
    # Householder vector can have O(eps) absolute error in a small entry
    # even in a one-column design, depending on row order.
    n,p = size(A)
    u = eps(Float64)
    resolution = max(sqrt(u),u*(n + (weak ? 0.0 : p*(first(F.S)/last(F.S)))))
    Q,R,resolution,weak ? nothing : F
end

# Keep one exponent per coefficient. A common shift of the rows can
# erase an otherwise representable variance when units differ.
function _inference_rows!(B)
    peaks = vec(maximum(abs,B;dims=2))
    all(isfinite,peaks) || throw(EstimationError(:overflow,"nonfinite covariance factor"))
    powers = [iszero(x) ? 0 : exponent(x) for x in peaks]
    B .= ldexp.(B,-powers)
    powers
end

# Resolve ambiguous small problems using the *stored Float64* observations.
# A common binary exponent per column keeps the integer problem short even
# after a large change of units. Bounds below are on work, not physical rank.
function _inference_integer_column!(out,x,bits_allowed)
    low,high = typemax(Int),typemin(Int)
    for a in x
        iszero(a) && continue
        top = exponent(a)
        bits = Int64(ldexp(significand(a),52))
        low = min(low,top-52+trailing_zeros(bits))
        high = max(high,top)
    end
    if low == typemax(Int)
        fill!(out,zero(BigInt))
        return 0
    end
    high-low < bits_allowed || throw(EstimationError(:unsupported,
        "unresolved inference exceeds the exact column bit budget"))
    for i in eachindex(out,x)
        a = x[i]
        # Shift the integer, since its magnitude can exceed floatmax.
        out[i] = iszero(a) ? zero(BigInt) :
            BigInt(Int64(ldexp(significand(a),52))) << (exponent(a)-52-low)
    end
    low
end

# Round 2^power times num/den (or its square root) without consulting the
# ambient BigFloat precision. A subnormal result still has spacing 2^-1074.
function _inference_round(num,den,power;root=false,interpolant=false,required=true)
    iszero(num) && return 0.0
    a = abs(num)
    e = ndigits(a;base=2)-ndigits(den;base=2)
    (a << max(0,-e)) < (den << max(0,e)) && (e -= 1)
    step = max(-1074,power+(root ? fld(e,2) : e)-52)
    shift = (power-step)*(root ? 2 : 1)
    a = a << max(0,shift)
    b = den << max(0,-shift)
    if root
        # Compare sqrt(a/b) to m+1/2 by squaring the midpoint.
        m = isqrt(div(a,b))
        cmp = 4a - (2m+1)^2*b
        (cmp > 0 || (iszero(cmp) && isodd(m))) && (m += 1)
    else
        m = div(a,b,RoundNearest)
    end
    v = ldexp(Float64(Int64(m)),step)
    isfinite(v) || throw(EstimationError(:overflow,"exact result exceeds Float64 range"))
    required && iszero(v) &&
        throw(EstimationError(:underflow,"nonzero estimate below Float64 range"))
    interpolant && m*b != a && throw(EstimationError(:unsupported,
        "exact interpolation requires coefficients not representable in Float64"))
    num < 0 ? -v : v
end

_inference_fits_budget(n,p,windows=n) = n <= 4096 && p <= 8 && windows <= 16384 ÷ (p*p)

# The diagonal can be representable while the point estimate is too coarse.
# A zero from interpolation or a saturated row has separate semantics.
_inference_coarse(c,se) = any(j -> 0 < se[j] < eps(abs(c[j])),eachindex(c))

# This cold path is reachable only after the original SVD rank and basis
# checks. No change of precision, global rounding mode or mutable cache.
@noinline function _inference_exact(X,y,counts=nothing,L=0;point=nothing)
    n,p = size(X)
    windows = n + (isnothing(counts) ? 0 : length(counts)*L)
    _inference_fits_budget(n,p,windows) ||
        throw(EstimationError(:unsupported,"unresolved inference exceeds the exact work budget"))
    # Spend spare work on wider numbers in small problems. The effective
    # dimension p*blocks bounds both determinant size and quadratic work.
    blocks = min(8,isqrt(16384 ÷ windows)) ÷ p
    bits_allowed = 256*blocks
    A,b = Matrix{Float64}(X),Vector{Float64}(y)
    Z,v = Matrix{BigInt}(undef,n,p),Vector{BigInt}(undef,n)
    ey = _inference_integer_column!(v,b,bits_allowed)
    shifts = [ey-_inference_integer_column!(view(Z,:,j),view(A,:,j),bits_allowed) for j in 1:p]

    # Integer Gram matrix, rational inverse H/D. Check the identity exactly.
    G = Z'*Z
    K = try
        inv(Rational{BigInt}.(G))
    catch err
        err isa SingularException || rethrow()
        throw(EstimationError(:unsupported,"singular exact design"))
    end
    D = foldl(lcm,denominator.(K))
    H = map(x -> numerator(x)*div(D,denominator(x)),K)
    G*H == D*I || throw(EstimationError(:unsupported,"unverified exact inverse"))
    Q = H*Z'
    c = Q*v
    e = D*v-Z*c
    perfect = all(iszero,e)
    coefficients = [_inference_round(c[j],D,shifts[j];interpolant=perfect) for j in 1:p]
    isnothing(point) || (coefficients = point)

    if isnothing(counts)
        sse = dot(e,e)
        variance_den = (n-p)*D^2
        sigma = _inference_round(sse,variance_den,ey;root=true)
        C,den = sse*H,variance_den*D
    else
        # Influence (i,t) = 2^shifts[i] Q[i,t] e[t] / D^2.
        Q .*= transpose(e)
        C = _bartlett_covariance(Q,counts,L;normalize=false)
        den = (L+1)*D^4
    end
    covariance = Matrix{Float64}(undef,p,p)
    stderr = Vector{Float64}(undef,p)
    for j in 1:p
        for i in 1:j
            value = _inference_round(C[i,j],den,shifts[i]+shifts[j];required=i==j)
            covariance[i,j] = covariance[j,i] = value
        end
        stderr[j] = _inference_round(C[j,j],den,shifts[j];root=true)
        # Compare in the integer problem's units, without rounding away
        # the very discrepancy under test. Also verify a shared point
        # retained during a covariance-only retry.
        if stderr[j] > 0 && (!isnothing(point) || stderr[j] < eps(abs(coefficients[j])))
            value = Rational{BigInt}(coefficients[j]) * (big(2)//1)^(-shifts[j])
            error = abs(value - c[j]//D)
            if error^2 * den > C[j,j]
                # Distinguish unavoidable output rounding from a bad solve.
                # Preserve the covariance when it resolves a finer scale.
                nearest = _inference_round(c[j],D,shifts[j])
                optimal = Rational{BigInt}(nearest) * (big(2)//1)^(-shifts[j])
                error <= abs(optimal - c[j]//D) || throw(EstimationError(:unsupported,
                    "coefficient $j loses more than one standard error during fitting"))
                @warn "Float64 rounding exceeds one standard error for coefficient $j. Recenter the response or recode the contrast."
            end
        end
    end
    isnothing(counts) ? (;coefficients,stderr,covariance,dof=n-p,sigma) :
                        (;coefficients,stderr,covariance)
end

# Fast sufficient test for interpolation, including large simple designs.
# Check every product on normalized significands so a low product cannot
# vanish through underflow. FastTwoSum then verifies every addition. If
# either operation rounded, only the bounded exact solve may certify a fit.
function _inference_interpolates(A,b,c)
    for i in eachindex(b)
        s = 0.0
        for j in eachindex(c)
            x,y = A[i,j],c[j]
            (iszero(x) || iszero(y)) && continue
            z = x*y
            isfinite(z) && !iszero(z) || return false
            m = ldexp(z,-exponent(x)-exponent(y))
            iszero(fma(significand(x),significand(y),-m)) || return false
            hi,lo = abs(s) >= abs(z) ? (s,z) : (z,s)
            s = hi+lo
            isfinite(s) && s-hi == lo || return false
        end
        s == b[i] || return false
    end
    true
end

# An unrelated run can dominate the residual norm. Leakage from its
# projection can swamp a tightly determined contrast even for cond(A) ≈ 1.
# Inspect the same HC0 scores in both fits, independently of the bandwidth.
# For an inverse row z = Q * R[i,:], ||z .* r|| >= min(abs.(r)) * ||R[i,:]||.
# The cheap screen avoids materializing scores for ordinary OLS.
function _inference_small_score(Q,R,r,limit)
    minimum(abs,r) > 2limit && return false
    Z = R*Q'
    for i in axes(Z,1)
        row = view(Z,i,:)
        row .*= r
        norm(row) <= limit*norm(view(R,i,:)) && return true
    end
    false
end

function _inference_fit(X,y,tol;rebuild=nothing)
    A,ex = _inference_design(X)
    b,ey = _inference_operand(y,Vector{Float64}(y))
    Q,R,resolution,unrefined = _inference_basis(X,A,tol,rebuild)
    c = R*(Q'*b)
    all(isfinite,c) || throw(EstimationError(:overflow,"nonfinite least-squares coefficients"))
    r = _ls_residual!(similar(b),A,b,c)
    corrected = c + R*(Q'*r)
    all(isfinite,corrected) || throw(EstimationError(:overflow,"nonfinite least-squares coefficients"))
    corrected == c || _ls_residual!(r,A,b,corrected)

    # Rounding the physical coefficients can leave large in-span errors.
    # Remove them in data space. A second pass reduces residual leakage
    # when the first projection removes nearly everything.
    r,er = _ls_operand(r)
    raw = norm(r)
    r .-= Q*(Q'*r)
    r .-= Q*(Q'*r)
    # The low parts in a compensated dot product still have to be
    # summed. Check residuals at the scale of that second rounding,
    # even if projection alone failed to reveal the cancellation.
    projected = norm(r)
    if projected <= resolution*raw || ldexp(projected,er) <= (size(A,2)*eps(Float64))^2*norm(b)
        # The correction suggests which coefficients might be exactly
        # zero. Never accept that hypothesis from their magnitude alone.
        candidate = iszero(raw) ? corrected :
            map((x,z) -> abs(z) <= abs(z-x) ? 0.0 : z,c,corrected)
        _inference_interpolates(A,b,candidate) || return nothing
        corrected = candidate
        fill!(r,0.0)
        projected = 0.0
    end
    coefficients = _ls_restore.(corrected,ey .- ex)
    all(isfinite,coefficients) || throw(EstimationError(:overflow,"nonfinite least-squares coefficients"))
    if any(!=(ey),ex) && all(iszero,r) &&
       any(i -> ldexp(coefficients[i],ex[i]-ey) != corrected[i],eachindex(corrected))
        throw(EstimationError(:unsupported,"interpolating coefficients lose precision in physical units"))
    end
    powers = _inference_rows!(R) .+ (ey+er .- ex)
    n,p = size(A)
    if projected > 0 && _inference_fits_budget(n,p) &&
       _inference_small_score(Q,R,r,resolution*projected) &&
       !(p == 1 && count(!iszero,A) == 1)
        return nothing
    end
    (;coefficients,Q,R,r,powers,response=ey+er,resolution,unrefined)
end

# Take square roots before restoring units, so a rounded subnormal
# variance does not set the relative precision of its standard error.
function _inference_finish(C,powers,positive)
    stderr = ldexp.(sqrt.(diag(C)),powers)
    for j in eachindex(powers), i in 1:j
        x = ldexp(C[i,j],powers[i]+powers[j])
        isfinite(x) || throw(EstimationError(:overflow,"nonfinite covariance, rescale channels"))
        if i == j && positive[i] && iszero(x)
            throw(EstimationError(:underflow,"variance below Float64 range, rescale channels"))
        end
        C[i,j] = C[j,i] = x
    end
    all(isfinite,stderr) || throw(EstimationError(:overflow,"nonfinite standard error"))
    (;stderr,covariance=C)
end

# Rounding in these calculations grows with the rows, in Float64. Storing the
# regressors in a coarser type rounds each entry in proportion to its size. On
# columns of unit length that moves a singular value by at most
# sqrt(p)*eps(T)/2, whatever the units and the number of rows.
_coarsest(X::AbstractMatrix{T}) where T = isconcretetype(T) ? T :
    any(x -> x isa Float16,X) ? Float16 : any(x -> x isa Float32,X) ? Float32 : T
function _inference_threshold(X)
    n,p = size(X)
    T = _coarsest(X)
    calculation = max(n,p)*eps(Float64)
    T <: Union{Float16,Float32} && T !== Union{} ? max(calculation,p*Float64(eps(T))) : calculation
end
# Records can be coarser than the design that they give, see `_Origin`. Among signals of unlike precision the
# coarsest one decides only if the design has lost a rank to it.
function _inference_threshold(X,terms,ds)
    p,spacings = size(X,2),_term_spacings(terms,ds)
    limit = _design_spacing(Float64,spacings)
    grades = _grades(Float64,spacings)
    if !isempty(grades)
        lengths = [iszero(v) ? 1.0 : v for v in norm.(eachcol(X))]
        F = _refined_svd(X,_svd(X ./ transpose(lengths)),lengths)
        _rank_decision(F.basis,F.values,ones(p),limit;grades).rank == p && (limit = _finest_spacing(Float64,spacings))
    end
    max(_inference_threshold(X),p*limit)
end

# `round` alone prints some tiny numbers as 8.599999999999999e-32.
function _two_digits(x)
    x = Float64(round(x;sigdigits=2))
    (1e-300 < abs(x) < 1e-3 || 1e3 < abs(x) < Inf) || return string(x)
    e = floor(Int,log10(abs(x)))
    m = round(x/exp10(e);digits=1)
    abs(m) < 10 ? string(m,"e",e) : string(m/10,"e",e+1)
end
function _inference_refuse(X,ratio,tol)
    T,digits = _coarsest(X),_two_digits
    coarse = T <: Union{Float16,Float32} && T !== Union{} && tol == size(X,2)*Float64(eps(T))
    throw(ArgumentError("rank-deficient design: on columns of unit length the smallest singular value is " *
        "$(digits(ratio)) of the largest, and the limit is $(digits(tol))" *
        (coarse ? " for data stored in $T. Import the data in Float64, " : ". ") *
        (coarse ? "remove" : "Remove") * " a nearly dependent term, or set a smaller rtol to accept the stored values as exact"))
end

"""
    ols_uncertainty(spec::NARX, trials; output=1, rtol=nothing, max_bytes=512*1024^2)
    ols_uncertainty(X, y; rtol=nothing)

Classical conditional standard errors for a fixed, full-rank, unpenalized
linear regression with exogenous regressors and independent, equal-variance
disturbances. Returns the fields `coefficients`, `stderr`, `covariance`, `dof`
and `sigma`, the estimated standard deviation of a disturbance.
With a specification the result has the fields `coefficients`, `stderr`,
`covariance`, `dof`, `sigma`, `terms`, `names`, `nrows`, `warmup` and `output`, like
[`hac_uncertainty`](@ref).
There is no `horizon` here, because overlapping multi-step targets have
dependent disturbances. Use [`hac_uncertainty`](@ref) for those.
The design and response are converted to Float64. For the rank check every
column is divided by its length, so units do not matter. The smallest singular
value must then exceed `rtol` times the largest. The default is
`n*eps(Float64)` for `n` rows. For `p` columns stored in Float32 or Float16 it
is at least `p*eps(T)`, where `T` is the coarsest type of any entry. With a
specification the coarsest record counts, also after [`standardize`](@ref). `rtol` must
be zero or remain strictly between zero and one in Float64.
No adjustment for structure search, ridge, autocorrelation or feedback.

The residual targets the least-squares projection. Evaluating a rounded
coefficient vector in nearly dependent coordinates can give very different
predictions. Small ambiguous problems can use a bounded exact check of
the stored Float64 values. Unresolved cancellation and unrepresentable
diagonal variances raise [`EstimationError`](@ref). See also [`hac_uncertainty`](@ref).

At the same rank tolerance both routines use the same coefficient estimate.
A large residual in a different group can obscure a precise contrast even
in a well-conditioned design. For small problems, either routine can
request exact verification when a coefficient's HC0 score is poorly resolved.
A positive standard error below one Float64 spacing at the estimate also
requires verification. If the reported coefficient would miss the exact
fit of the stored data by more than that standard error, the routine
warns if even the nearest Float64 incurs this error. The covariance
still describes the fitted equation before output rounding. A larger
avoidable error fails verification. Center the response or recode the
contrast before fitting. These checks
cannot recover information lost on input or guarantee relative accuracy
for every near-zero coefficient.
"""
ols_uncertainty(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}; rtol=nothing) =
    Report(:ols_uncertainty, _ols_uncertainty(X, y; rtol))
function _ols_uncertainty(X, y; rtol=nothing)
    n,p = size(X)
    n == length(y) || throw(DimensionMismatch("one observation required per design row"))
    0 < p < n || throw(ArgumentError("need a nonempty design and positive residual degrees of freedom"))
    f = _inference_fit(X,y,isnothing(rtol) ? _inference_threshold(X) : _inference_tolerance(rtol))
    isnothing(f) && return _inference_exact(X,y)
    dof = n-p
    sig = norm(f.r)/sqrt(dof)
    sigma = ldexp(sig,f.response)
    isfinite(sigma) || throw(EstimationError(:overflow,"nonfinite residual scale"))
    !iszero(sig) && iszero(sigma) &&
        throw(EstimationError(:underflow,"residual scale below Float64 range"))
    k = iszero(sig) ? 0 : exponent(sig)
    B = f.R .* ldexp(sig,-k)
    u = _inference_finish(B*B',f.powers .+ k,fill(!iszero(sig),p))
    _inference_coarse(f.coefficients,u.stderr) &&
        return _inference_exact(X,y;point=f.coefficients)
    (;f.coefficients,u.stderr,u.covariance,dof,sigma)
end
function ols_uncertainty(spec::NARX,trials;output=1,rtol=nothing,max_bytes=512*1024^2)
    ds = _records(trials)
    names = first(ds).ynames
    output isa Integer && !(output isa Bool) && 1 <= output <= length(names) ||
        throw(ArgumentError("invalid output channel"))
    D = designmatrix(spec,ds;output,max_bytes)
    u = _ols_uncertainty(D.X,D.y;rtol=isnothing(rtol) ? _inference_threshold(D.X,D.terms,ds) : rtol)
    Report(:ols_uncertainty, (;u...,D.terms,names=_term_names(D.terms,first(ds)),nrows=size(D.X,1),D.warmup,output=names[output]))
end

# Track the low part of each update. An early large observation can
# otherwise erase all smaller scores still inside the moving window.
@inline function _window_add!(a,lo,i,x)
    old = a[i]
    s = old+x
    if eltype(a) === Float64
        v = s-old
        lo[i] += (old-(s-v)) + (x-v)
    end
    a[i] = s
end

# Each within-record pair at distance j occurs L+1-j times in the
# zero-padded moving sums. Reset the accumulator at every record boundary.
function _bartlett_covariance(influence,counts,L;normalize=true)
    L == 0 && return influence*influence'
    p = size(influence,1)
    T = eltype(influence)
    C = zeros(T,p,p)
    low = zeros(T,p,p)
    acc,tail,row = zeros(T,p),zeros(T,p),zeros(T,p)
    offset = 0
    for count in counts
        fill!(acc,zero(T))
        fill!(tail,zero(T))
        # A window wider than a record contains the entire record at
        # L+2-count successive positions. Visit that window only once.
        span = min(count,L+1)
        for t in 1:(count+span-1)
            for i in 1:p
                t <= count && _window_add!(acc,tail,i,influence[i,offset+t])
                t > span && _window_add!(acc,tail,i,-influence[i,offset+t-span])
                row[i] = T === Float64 ? acc[i]+tail[i] : acc[i]
            end
            copies = t == count ? L+2-span : 1
            for j in 1:p, i in 1:j
                product = row[i]*row[j]
                term = normalize ? product*(copies/(L+1)) :
                       (copies == 1 ? product : copies*product)
                _window_add!(C,low,i+(j-1)*p,term)
            end
        end
        offset += count
    end
    T === Float64 && (C .+= low)
    C
end

function _inference_hac(X,y,tol,counts,L;rebuild=nothing,point=nothing)
    n,p = size(X)
    f = _inference_fit(X,y,tol;rebuild)
    isnothing(f) && return _inference_exact(X,y,counts,L;point)
    coefficients = isnothing(point) ? f.coefficients : point
    # Column t is proportional to (X'X)^-1 x_t e_t. Remember nonzero
    # products even if they round to zero before the second row scaling.
    influence = f.R*f.Q'
    positive = falses(p)
    for t in 1:n, i in 1:p
        positive[i] |= !iszero(influence[i,t]) && !iszero(f.r[t])
        influence[i,t] *= f.r[t]
    end
    # A saturated row can yield an exact zero. Resolve the whole
    # covariance together if any row is below numerical resolution.
    residual = norm(f.r)
    leakage = isnothing(f.unrefined) ? 0.0 :
              sqrt(eps(Float64))*(first(f.unrefined.S)/last(f.unrefined.S))
    retry = false
    for i in 1:p
        score = norm(view(influence,i,:))
        rownorm = norm(view(f.R,i,:))
        if residual > 0 && score <= f.resolution*residual*rownorm
            # With one nonzero entry in a one-column design, the only
            # row carrying information fits exactly for every response.
            # This structural certificate costs one scan even on long records.
            if p == 1 && count(!iszero,X) == 1
                return (;coefficients,stderr=zeros(1),covariance=zeros(1,1))
            end
            # A rebuild may reveal a smaller score. Verify the common
            # estimate against its error bar before returning it.
            return _inference_exact(X,y,counts,L;point=coefficients)
        end
        # A small score can magnify O(eps*cond(X)) leakage from a
        # numerically full-rank SVD. Rebuild the left space once when
        # that term risks half the working digits. This changes neither
        # the singular values used for rank nor the exact-check budget.
        retry |= residual > 0 && score <= leakage*residual*rownorm
    end
    if retry
        # Refine the score projection only. The reported point estimate
        # is still the same fit as in ols_uncertainty at this rank tolerance.
        return _inference_hac(X,y,tol,counts,L;rebuild=f.unrefined,point=coefficients)
    end
    powers = f.powers + _inference_rows!(influence)
    C = _bartlett_covariance(influence,counts,L)
    u = _inference_finish(C,powers,positive)
    _inference_coarse(coefficients,u.stderr) &&
        return _inference_exact(X,y,counts,L;point=coefficients)
    (;coefficients,u.stderr,u.covariance)
end

"""
    hac_uncertainty(spec::NARX, trials; lags, output=1, horizon=nothing,
                    rtol=nothing, max_bytes=512*1024^2)

Bartlett (Newey–West) covariance for a **fixed**, full-rank, unpenalized
least-squares equation. Returns the fields `coefficients`, `stderr`,
`covariance`, `terms`, `names`, `lags`, `nrows`, `dof`, `warmup`, `output` and
`horizon`. `terms` gives the regressor of each coefficient and `dof` is
`nrows` minus their number. Pass a direct horizon to use its shifted terms.
`lags` is the maximum within-trial score lag, in samples. No pair straddles
a trial boundary. At zero lags this is HC0, with no degrees-of-freedom
correction. The calculation uses Float64. The rank check and the meaning of
`rtol` are those of [`ols_uncertainty`](@ref).
Explicit relative tolerances must be zero or remain strictly between zero
and one in Float64. A small score in a moderately ill-conditioned design
can trigger one compensated reconstruction using the same SVD and rank.

Requires exogenous moment conditions and weakly dependent scores within
independent trials. Repeated visits sharing a disturbance violate that
independence, and so do the fragments that [`split_gaps`](@ref) makes of one run: pairs across a gap are left out, and with
many short fragments the standard errors come out wrong, whatever `lags` is: too small if neighbouring scores have the same sign. A row of unit leverage contributes a zero residual to HC0.
No adjustment for model selection, feedback bias or weak instruments.
Vary the bandwidth and check sensitivity. Small ambiguous problems can
use a bounded exact check of the stored Float64 values. Unresolved
cancellation, unresolved scores and unrepresentable diagonal variances
raise [`EstimationError`](@ref).

Point estimates follow [`ols_uncertainty`](@ref), including its checks for
small contrasts and Float64 spacing. Exact verification requires at most
4096 rows, 8 columns and `(nrows + lags * ntrials) * ncols^2 <= 16384`,
with a further bit budget per column. A required check outside these limits
raises [`EstimationError`](@ref). A zero standard error from a saturated row
does not certify the number of accurate digits in its coefficient.
"""
function hac_uncertainty(spec::NARX,trials;lags,output=1,
                         horizon=nothing,rtol=nothing,max_bytes=512*1024^2)
    ds = _records(trials)
    d = first(ds)
    output isa Integer && !(output isa Bool) && 1 <= output <= length(d.ynames) ||
        throw(ArgumentError("invalid output channel"))
    max_bytes isa Real && !(max_bytes isa Bool) && max_bytes > 0 ||
        throw(ArgumentError("invalid design byte limit"))
    tol = isnothing(rtol) ? nothing : _inference_tolerance(rtol)
    s = isnothing(horizon) ? spec : _direct_spec(spec,d,_direct_horizon(horizon))
    lists,w = _resolve(s,d)
    terms = lists[output]
    counts = length.(ds) .- w
    lags isa Integer && !(lags isa Bool) && 0 <= lags < maximum(counts) ||
        throw(ArgumentError("invalid score lag" * _orientation_hint(ds)))
    L = Int(lags)
    X,y = _matrix(terms,ds,w,output;max_bytes)
    n,p = size(X)
    0 < p < n || throw(ArgumentError("need positive residual degrees of freedom"))
    isnothing(tol) && (tol = _inference_threshold(X,terms,ds))
    0 <= tol < 1 || throw(ArgumentError("invalid rank tolerance"))
    u = _inference_hac(X,y,tol,counts,L)
    Report(:hac_uncertainty, (;u.coefficients,u.stderr,u.covariance,terms=_snapshot(terms),names=_term_names(terms,d),
      lags=L,nrows=n,dof=n-p,warmup=w,output=d.ynames[output],horizon))
end
