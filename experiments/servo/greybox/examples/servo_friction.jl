# Position-only identification of one unknown force in a known servo.
# No generator, future measurements, assessment seeds or solver dependencies.
module ServoFriction
using LinearAlgebra, NonlinearIdentification

const H = 0.02                  # s
const M = 1.0                   # kg
const K = 8.0                   # N/m
const A = H/(2M)
const SAT = 7.5                 # measured applied force limit, N
const LIMIT = 1.5               # position simulation guard, m
const P = 7                     # observed positions and forces through the origin
const SMOOTH = .045             # m/s
const KNOTS = (.045,.115,.22,.38,.66,1.05,1.55,2.35)
const ROUNDING = .020
const METHODS = (:viscous,:dry,:weakening,:table,:signed)

function bounds(kind)
    kind === :viscous && return ([.0],[3.])
    kind === :dry && return (zeros(3),[2.,1.5,.5])
    kind === :weakening && return ([0.,0.,0.,0.,.08],[2.,1.5,.5,1.2,.65])
    kind in (:table,:signed) || throw(ArgumentError("unknown damper"))
    (fill(kind === :table ? 0. : -2.4,length(KNOTS)),fill(2.4,length(KNOTS)))
end

# Explicit starts. Each fitmap call uses just its fixed first point.
function starts(kind)
    kind === :viscous && return ([.8],)
    kind === :dry && return ([.45,.35,.08],[.15,.60,.15])
    kind === :weakening && return ([.45,.25,.06,.36,.18],[.15,.38,.12,.25,.42])
    kind in (:table,:signed) || throw(ArgumentError("unknown damper"))
    ([.35tanh(v/SMOOTH)+.4v for v in KNOTS],
     [(.32+.36exp(-(v/.22)^2))*tanh(v/SMOOTH)+.23v+.08v*v for v in KNOTS])
end

struct Law{N}
    kind::Symbol
    p::NTuple{N,Float64}
    function Law(kind,p)
        lo,hi = bounds(kind)
        length(p)==length(lo) && all(lo .<= collect(p) .<= hi) ||
            throw(ArgumentError("invalid parameter vector"))
        new{length(lo)}(kind,Tuple(Float64.(p)))
    end
end

function smooth_force(kind,p,v)
    kind === :viscous && return (p[1]*v,p[1])
    kind in (:table,:signed) && return tabulated(p,v)
    g = tanh(v/SMOOTH)
    shoulder = kind === :weakening ? p[4]*exp(-(v/p[5])^2) : 0.
    slope = kind === :weakening ? -2v*shoulder/p[5]^2 : 0.
    value = p[1]*v + p[3]*abs(v)*v + (p[2]+shoulder)*g
    deriv = p[1] + 2p[3]*abs(v) + (p[2]+shoulder)*(1-g*g)/SMOOTH + slope*g
    value,deriv
end

# Symmetric local averaging of a piecewise-linear force. This rounds each
# corner over +/- .020 m/s, leaves the origin linear and preserves the
# force sign when the support heights are nonnegative. Values above the
# final roundover are constant. The returned derivative is continuous.
function tabulated(p,v)
    x = abs(v)
    left = prev = 0.
    for i in eachindex(KNOTS)
        right = KNOTS[i]
        slope = (p[i]-prev)/(right-left)
        if x < right-ROUNDING
            return sign(v)*(prev+slope*(x-left)),slope
        elseif x <= right+ROUNDING
            after = i==length(KNOTS) ? 0. : (p[i+1]-p[i])/(KNOTS[i+1]-right)
            delta = x-right
            z = (delta+ROUNDING)/(2ROUNDING)
            value = p[i]+slope*delta+(after-slope)*ROUNDING*z^2
            return sign(v)*value,slope+(after-slope)*z
        end
        left,prev = right,p[i]
    end
    sign(v)*p[end],0.
end

function force(law::Law,v)
    isfinite(v) || throw(ArgumentError("nonfinite speed"))
    first(smooth_force(law.kind,law.p,v))
end

function solve_speed(kind,p,rhs)
    isfinite(rhs) || throw(DomainError(rhs,"nonfinite midpoint drive"))
    kind === :viscous && return rhs/(1+A*p[1])
    # Allow negative friction up to 2.4 N in the signed comparator.
    # The derivative of v+A*D(v) is positive throughout the declared box.
    s = abs(rhs)
    lo,hi,v = 0.,s+(kind === :signed ? A*2.4 : 0.),s
    for _ in 1:55
        d,deriv = smooth_force(kind,p,v)
        err = v+A*d-s
        abs(err) <= 16eps(Float64)*max(1.,s) && return sign(rhs)*v
        err > 0 ? (hi=v) : (lo=v)
        proposal = v-err/(1+A*deriv)
        v = lo<proposal<hi ? proposal : (lo+hi)/2
    end
    throw(DomainError(rhs,"implicit force solve failed"))
end

# The averaged adjacent held forces both matter in a position recurrence.
function step(kind,p,q,previous,u,prior)
    rhs = (q-previous)/H + A*((u+prior)/2-K*q)
    previous + 2H*solve_speed(kind,p,rhs)
end
advance(law::Law,q,previous,u,prior) = step(law.kind,law.p,q,previous,u,prior)
energy(a,b) = .5M*((b-a)/H)^2 + .5K*a*b

function specification(kind)
    kind in METHODS || throw(ArgumentError("unknown damper"))
    parametric(p,q,previous,u,prior) = step(kind,p,q,previous,u,prior)
    ParametricMap(Symbol("servo_",kind),parametric,[Y(1),Y(2),U(1),U(2)];warmup=P)
end

# Two adjacent measured positions are the discrete state. Retain the full
# prefix for auditing and the same forecast origin for every method.
struct Origin
    y::NTuple{P,Float64}
    u::NTuple{P,Float64}
    function Origin(y,u)
        length(y)==length(u)==P || throw(DimensionMismatch("origin requires exactly seven samples"))
        all(z->isfinite(z) && abs(z)<=LIMIT,y) && all(z->isfinite(z) && abs(z)<=SAT,u) ||
            throw(ArgumentError("invalid measured prefix"))
        new(Tuple(Float64.(y)),Tuple(Float64.(u)))
    end
end

struct Controller
    kp::Float64
    kd::Float64
    function Controller(kp,kd)
        all(v->isfinite(v) && 0<=v<=100,(kp,kd)) || throw(ArgumentError("invalid controller gains"))
        new(kp,kd)
    end
end
command(c::Controller,r,y,last) = clamp(c.kp*(r-y)-c.kd*(y-last)/H,-SAT,SAT)

# The last output lacks a corresponding observed force. Pad that unused
# scalar only at the package boundary. All scored forces are measured.
function training_record(id,y,u)
    length(y)>P && length(u)==length(y)-1 || throw(DimensionMismatch("need N positions and N-1 forces"))
    all(v->isfinite(v) && abs(v)<=LIMIT,y) && all(v->isfinite(v) && abs(v)<=SAT,u) ||
        throw(ArgumentError("training signal out of range"))
    q = collect(Float64,y)
    Experiment(q,vcat(collect(Float64,u),0.),H;id=string(id),ynames=:position,
               unames=:force,yunits="m",uunits="N",availability=:measured)
end

function rollout(law::Law,origin::Origin,n,policy)
    n>0 || throw(ArgumentError("no forecast targets"))
    old,q = origin.y[end-1:end]
    last_sensor = origin.y[end]          # controller memory at the issue time
    prior,u = origin.u[end-1:end]
    positions,forces = fill(NaN,n),fill(NaN,n)
    for j in 1:n
        nxt = advance(law,q,old,u,prior)
        if !isfinite(nxt) || abs(nxt)>LIMIT
            return (;status=:diverged,first_bad=j,positions,forces)
        end
        positions[j],forces[j] = nxt,u
        if j<n
            prior,u = u,policy(j,nxt,last_sensor)
            last_sensor = nxt
        end
        old,q = q,nxt
    end
    (;status=:ok,first_bad=0,positions,forces)
end

"""Issue H future positions with H-1 planned references. The force at the origin is measured."""
function forecast(law::Law,origin::Origin,c::Controller,reference::AbstractVector)
    all(isfinite,reference) || throw(ArgumentError("nonfinite reference"))
    rollout(law,origin,length(reference)+1,(j,y,last)->command(c,reference[j],y,last))
end

"""Offline free response to measured forces. These future inputs are unavailable at issuance."""
function replay(law::Law,origin::Origin,forces::AbstractVector)
    all(v->isfinite(v) && abs(v)<=SAT,forces) || throw(ArgumentError("invalid recorded force"))
    rollout(law,origin,length(forces)+1,(j,y,last)->forces[j])
end

# Local sensitivity of the entire free-response objective in box coordinates.
# A small singular value flags poor information, even if the optimizer stopped.
function sensitivity(kind,ds,p)
    spec = specification(kind)
    lo,hi = bounds(kind)
    residual(v) = map_residuals(spec,ds,v;objective=:simulation,weighting=:records,limit=LIMIT)
    J = Matrix{Float64}(undef,sum(length(d)-P for d in ds),length(p))
    for j in eachindex(p)
        delta = cbrt(eps(Float64))*(hi[j]-lo[j])
        a,b = collect(p),collect(p)
        a[j],b[j] = max(lo[j],p[j]-delta),min(hi[j],p[j]+delta)
        J[:,j] = (residual(b)-residual(a))*((hi[j]-lo[j])/(b[j]-a[j]))
    end
    all(isfinite,J) || throw(ArgumentError("nonfinite sensitivity"))
    sv = svdvals(J)
    r = count(>(maximum(size(J))*eps(Float64)*sv[1]),sv)
    ratio = r<length(p) ? 0. : sv[end]/sv[1]
    active = [min(abs(p[j]-lo[j]),abs(hi[j]-p[j])) <= 1e-6*(hi[j]-lo[j])
              for j in eachindex(p)]
    (;sv,rank=r,ratio,active)
end

function fitlaw(kind,ds)
    isempty(ds) && throw(ArgumentError("no training runs"))
    all(d->d.Ts==H && size(d.y,1)==size(d.u,1)==1 && length(d)>P,ds) ||
        throw(ArgumentError("expected position and force on the fixed clock"))
    lo,hi = bounds(kind)
    spec = specification(kind)
    runs = [fitmap(spec,ds,x;lower=lo,upper=hi,objective=:simulation,weighting=:records,
                   starts=1,maxiter=70,atol=1e-10,rtol=1e-8,limit=LIMIT) for x in starts(kind)]
    eligible = findall(r->r.converged && isfinite(r.loss),runs)
    if isempty(eligible)
        return (;kind,status=:no_convergence,law=nothing,runs,best=0,info=nothing)
    end
    best = eligible[argmin([runs[k].loss for k in eligible])]
    p = runs[best].parameters
    info = sensitivity(kind,ds,p)
    status = info.rank==length(p) ? :ok : :singular
    law = status === :ok ? Law(kind,p) : nothing
    (;kind,status,law,runs,best,info)
end

# Explicit separation of trained coefficients from the training records.
function train(records)
    ds = [training_record(t.id,t.y,t.u) for t in records]
    [fitlaw(kind,ds) for kind in METHODS]
end
end
