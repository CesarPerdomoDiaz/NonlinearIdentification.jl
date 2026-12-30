module LocalModels

import ..NonlinearIdentification as NI
export equilibrium_ss

function _point(v, n, label)
    v isa AbstractVector && length(v) == n ||
        throw(DimensionMismatch("$label requires $n entries in model channel order"))
    all(x -> x isa Real && !(x isa Bool), v) || throw(ArgumentError("non-real $label"))
    a = collect(Float64, v)
    all(isfinite, a) || throw(ArgumentError("nonfinite $label"))
    a
end

# NI's product constructors flatten powers and products. Reject anything
# outside that representation before doing arithmetic or calling any basis.
_factors(t) = t.kind === :mul ? t.args : (t,)

function _lags(m, ny, nu)
    p = q = 0
    for (i, eq) in pairs(m.equations)
        length(eq.terms) == length(eq.coefficients) ||
            throw(DimensionMismatch("coefficient count in equation $i"))
        all(isfinite, eq.coefficients) || throw(ArgumentError("nonfinite coefficient"))
        eq.rank in (-1, length(eq.terms)) && !(eq.stop in (:rank_deficient, :numerical_failure)) ||
            throw(ArgumentError("unreliable fit in equation $i, check rank and termination"))
        for t in eq.terms
            t.kind === :mul && length(t.args) < 2 && throw(ArgumentError("invalid product"))
            for a in _factors(t)
                if a.kind === :y
                    1 <= a.channel <= ny && a.lag > 0 || throw(ArgumentError("invalid Y"))
                    p = max(p, a.lag)
                elseif a.kind === :u
                    1 <= a.channel <= nu && a.lag >= 0 || throw(ArgumentError("invalid U"))
                    a.lag > 0 || a.channel in m.contemporaneous ||
                        throw(ArgumentError("missing U(0) permission for channel $(a.channel)"))
                    q = max(q, a.lag)
                elseif a.kind !== :one || !isempty(a.args)
                    throw(ArgumentError("expected polynomial Y/U terms, got $(a.kind) in equation $i"))
                end
            end
        end
    end
    max(p,q) <= m.warmup || throw(ArgumentError("warmup shorter than retained lags"))
    p, q
end

_value(a, y, u) = a.kind === :y ? y[a.channel] : a.kind === :u ? u[a.channel] : 1.0

# Differentiate the stored polynomial, not a sequence of rounded products.
# Rational arithmetic is local, with no change to global BigFloat precision.
const Exact = Rational{BigInt}
function _narrow(value)
    z = Float64(value)
    isfinite(z) && (!iszero(z) || iszero(value)) ||
        throw(ArgumentError("result outside Float64 range, rescale the model"))
    z
end

function _row!(C, D, i, eq, p, y, u)
    ny, nu = length(y), length(u)
    prefix = Exact[]
    partials = Dict{Int,Exact}()
    f = zero(Exact)
    for (t, coefficient) in zip(eq.terms, eq.coefficients)
        b = Exact(coefficient)
        factors = _factors(t)
        length(factors) <= 512 || throw(ArgumentError("polynomial degree exceeds 512"))
        resize!(prefix, length(factors))
        value = one(Exact)
        for (j,a) in pairs(factors)
            prefix[j] = value
            value *= Exact(_value(a,y,u))
        end
        f += b*value
        suffix = b
        for j in length(factors):-1:1
            a = factors[j]
            # Positive keys address C. Negative keys address feedthrough D.
            col = a.kind === :y ? (a.lag-1)*ny + a.channel :
                  a.kind !== :u ? 0 : iszero(a.lag) ? -a.channel :
                  p*ny + (a.lag-1)*nu + a.channel
            if !iszero(col)
                partials[col] = get(partials,col,zero(Exact)) + prefix[j]*suffix
            end
            j > 1 && (suffix *= Exact(_value(a,y,u)))
        end
    end
    for (j,v) in partials
        if j > 0
            C[i,j] = _narrow(v)
        else
            D[i,-j] = _narrow(v)
        end
    end
    f
end

"""
    equilibrium_ss(m; ybar, ubar, atol=0.0, rtol=sqrt(eps(Float64)),
                   max_matrix_bytes=64*1024^2)

Linearize a deterministic recursive polynomial Model about a supplied constant
operating point. Supply vectors in the model's channel order and units. Each
absolute tolerance is in output units (scalar or vector). The relative scale
per output is max(abs(f), abs(ybar)). The residual is f - ybar.

Returns Float64 deviation matrices, sample period, offsets and channel metadata.
Before sample k the state contains output deviations at lags 1:p followed by
input deviations at lags 1:q, channel order within each lag. Use
x_next = A*x + B*du and dy = C*x + D*du. The byte limit covers A,B,C,D only.
"""
function equilibrium_ss(m::NI.Model{T}; ybar, ubar, atol=0.0, rtol=sqrt(eps(Float64)),
                        max_matrix_bytes=64*1024^2) where T
    T in (Float32, Float64) || throw(ArgumentError("expected Float32 or Float64 coefficients"))
    ny, nu = length(m.ynames), length(m.unames)
    ny > 0 && length(m.equations) == length(m.yunits) == ny &&
        length(m.uunits) == length(m.availability) == nu ||
        throw(DimensionMismatch("inconsistent channel layout"))
    isfinite(m.Ts) && m.Ts > 0 || throw(ArgumentError("expected positive finite Ts"))
    y = _point(ybar, ny, "ybar")
    u = _point(ubar, nu, "ubar")
    at = _point(atol isa Real ? fill(atol,ny) : atol, ny, "atol")
    all(>=(0), at) && rtol isa Real && !(rtol isa Bool) && 0 <= rtol < 1 ||
        throw(ArgumentError("expected atol >= 0 and 0 <= rtol < 1"))
    p,q = _lags(m,ny,nu)
    # A single large sparse lag must not trigger unchecked dense allocation.
    n = big(p)*ny + big(q)*nu
    bytes = sizeof(Float64)*(n+ny)*(n+nu)
    max_matrix_bytes isa Integer && 0 <= max_matrix_bytes <= typemax(Int) &&
        bytes <= max_matrix_bytes || throw(ArgumentError("dense matrices require $bytes bytes"))
    nx = Int(n)
    C, D = zeros(ny,nx), zeros(ny,nu)
    residual = zeros(ny)
    for (i,eq) in pairs(m.equations)
        exact = _row!(C,D,i,eq,p,y,u)
        f = _narrow(exact)
        residual[i] = _narrow(exact - Exact(y[i]))
        tol = at[i] + Float64(rtol)*max(abs(f),abs(y[i]))
        isfinite(tol) && isfinite(residual[i]) && abs(residual[i]) <= tol ||
            throw(ArgumentError("$(m.ynames[i]) equilibrium residual $(residual[i]) exceeds $tol"))
    end
    all(isfinite,C) && all(isfinite,D) || throw(ArgumentError("nonfinite Jacobian"))

    A, B = zeros(nx,nx), zeros(nx,nu)
    if p > 0
        A[1:ny,:] = C
        B[1:ny,:] = D
    end
    for j in ny+1:p*ny
        A[j,j-ny] = 1
    end
    offset = p*ny
    if q > 0
        for j in 1:nu
            B[offset+j,j] = 1
        end
    end
    for j in nu+1:q*nu
        A[offset+j,offset+j-nu] = 1
    end
    (; A,B,C,D,Ts=m.Ts, ybar=y, ubar=u, residual, p,q,
       ynames=copy(m.ynames), unames=copy(m.unames), yunits=copy(m.yunits),
       uunits=copy(m.uunits), availability=copy(m.availability),
       ranks=[eq.rank for eq in m.equations])
end

equilibrium_ss(::NI.DirectModel; kwargs...) =
    throw(ArgumentError("direct horizon equations do not define recursive dynamics"))

end
