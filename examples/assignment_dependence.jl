# Prospective exogeneity stress. See docs/assignment_dependence.md.
# Direct execution checks an invented fixture and has no assessment flag.
if !isdefined(@__MODULE__, :SensorBoundary)
    include("sensor_boundary.jl")
end

module AssignmentDependence
using LinearAlgebra
import ..SensorBoundary as SB
const B,W,P = SB.B,SB.W,SB.P
const ARMS = (:clean,:negative,:positive)
const METHODS = (:S,:Q,:D,:D2,:L2,:H2)
const MOMENTS = (:S,:D,:L,:H)
const CONTRASTS = ((2,1),(4,3),(4,5),(4,6))
const N = 256
const STARTS = [b+h+1 for b in 0:1500:4500 for h in vcat(60:12:288,300:15:1485)]
# Keep the entire dwell orbit even where the first two origins are unscored.
const ROWS = findall(B.ORIGINS) do i
    t = mod(i-1,1500)
    mod(t,t<300 ? 12 : 15)==5
end

function innovations(base,noise,arm)
    arm in ARMS || throw(ArgumentError("unknown dependence arm"))
    length(base)==length(noise)==6000 && all(isfinite,base) && all(isfinite,noise) ||
        throw(ArgumentError("expected four finite raw windows"))
    shock = copy(noise)
    arm===:clean && return shock
    for i in STARTS
        # The second draw is unused by the hold. Using the held vector
        # instead would tie every comparison and leave no intervention.
        a,b = abs(base[i]),abs(base[i+1])
        a==b && continue
        negative = (a>b)==(arm===:negative)
        shock[i+6] = negative ? -abs(noise[i+6]) : abs(noise[i+6])
    end
    shock
end

function design(base,beta)
    r = SB.held(base)
    Z = W.projections(r,true,.75,beta)
    lengths = [norm(z) for z in eachcol(Z)]
    all(d -> isfinite(d) && d>0,lengths) || error("invalid assignment norm")
    X = zeros(length(ROWS),20)
    for (j,p) in enumerate(B.SHIFTS), (k,row) in enumerate(ROWS)
        i = B.ORIGINS[row]
        t = mod1(i,1500)
        X[k,j] = r[i-t+p[t]] / (t<=300 ? 1. : .1)
    end
    size(X)==(392,20) && all(isfinite,X) || error("invalid held assignment")
    (;r,Z,lengths,X,squared=X.^2 .- 1)
end

# Constant K = 1/.0612 for the stationary cell. Square AFTER pooling.
function scores(plan,E,clean)
    size(E)==(5664,2) && all(isfinite,E) || error("invalid structural residual")
    candidates = clean ? E : view(E,:,1:1)
    s = -(plan.Z' * candidates) ./ (sqrt(.0612) .* plan.lengths)
    u = E[ROWS,1] ./ .4
    L = -(plan.X' * u) ./ length(u)
    D = -(plan.squared' * u) ./ length(u)
    H = -(plan.squared' * (u.^2 .- .3825)) ./ length(u)
    truth = hcat(s[:,1],s[:,1].^2,D,D.^2,L.^2,H.^2)
    values = clean ? hcat(truth,s[:,2],s[:,2].^2) : truth
    (;values,moments=(s[1,1],D[1],L[1],H[1]))
end

# Rebuild shocks on the innovation clock and rotate only the 20 raw
# dwell starts per block. This path uses neither ROWS nor B.SHIFTS.
function scalar(base,noise,arm,beta,shock)
    clean = arm===:clean
    other = copy(noise)
    for i in eachindex(other)
        t = mod(i-1,1500)
        if !clean && t>=60 && mod(t,t<300 ? 12 : 15)==6
            cmp = sign(abs(base[i-6])-abs(base[i-5]))
            if cmp!=0
                other[i] = (arm===:positive ? cmp : -cmp)*abs(noise[i])
            end
        end
    end
    other==shock || error("misaligned sensor intervention")
    v,u = SB.scalar_record(base,other,false)
    ref = zeros(20,clean ? 8 : 6)
    moved = copy(base)
    for j in 0:19
        m = alt = q = l = d = h = 0.
        n = 0
        for b in 0:1500:4500
            for block in 0:4
                step = block==0 ? 12 : 15
                ix = b+max(61,300*block+1):step:b+300*(block+1)
                moved[ix] = circshift(base[ix],j)
            end
            f = a = x = 0.
            for t in 0:1499
                i = b+t+1
                width = t<300 ? 12 : 15
                r = moved[t<60 ? i : i-mod(t,width)]
                f += .25*(clamp(r,-1.,1.)-f)
                a += .25*(clamp(r-.55*x,-1.,1.)-a)
                x = .65*x+a*(.7+.08*a)
                83<=t<=1498 || continue
                z = beta[1]+beta[2]*f^2+beta[3]*a^2
                e = v[i+1]-.65*v[i]
                q += z^2/.0612
                m -= z*e/.0612
                clean && (alt -= z*(e-.2*u[i]^2)/.0612)
                if mod(t,width)==5
                    level = t<300 ? r : 10*r
                    l -= level*(e/.4)
                    d -= (level^2-1)*(e/.4)
                    h -= (level^2-1)*((e/.4)^2-.3825)
                    n += 1
                end
            end
        end
        n==392 && isfinite(q) && q>0 || error("invalid scalar design")
        ref[j+1,1:6] .= (m/sqrt(q),m^2/q,d/n,(d/n)^2,(l/n)^2,(h/n)^2)
        clean && (ref[j+1,7:8] .= (alt/sqrt(q),alt^2/q))
    end
    ref
end

function audit(values,ref)
    size(values)==size(ref) && size(ref) in ((20,6),(20,8)) && all(isfinite,ref) ||
        error("incomplete dependence audit")
    diff = abs.(values-ref)
    all(diff .<= 1e-8 .* (1 .+ abs.(ref))) || error("dependence score mismatch")
    hits = B.FA.ranks(values) .== 1
    for (k,s) in enumerate(eachcol(ref))
        hits[k]==(s[1]>maximum(view(s,2:20))) || error("dependence decision mismatch")
    end
    maximum(diff)
end

function panel(base,noise,beta; verify=false)
    plan = design(base,beta)
    hits,shifted = falses(6,3),falses(2)
    moments = zeros(4,3)
    checked = 0
    discrepancy = 0.
    for (i,arm) in enumerate(ARMS)
        shock = innovations(base,noise,arm)
        # B.record verifies the structural identity on every scored row.
        data = B.record(plan.r,shock,:reference,true,.75)
        if arm===:clean
            departure = .2 .* abs2.(data.u[B.ORIGINS])
            maximum(abs,data.E[:,1]-departure-data.E[:,2]) < 1e-12 ||
                error("incorrect clean alternative")
        end
        result = scores(plan,data.E,arm===:clean)
        decisions = B.FA.ranks(result.values) .== 1
        hits[:,i] .= decisions[1:6]
        arm===:clean && (shifted .= decisions[7:8])
        moments[:,i] .= result.moments
        if verify
            ref = scalar(base,noise,arm,beta,shock)
            discrepancy = max(discrepancy,audit(result.values,ref))
            checked += length(decisions)
        end
    end
    verify && checked!=20 && error("incomplete first panel")
    (;hits,shifted,moments,audit=(scores=20*checked,decisions=checked,max_error=discrepancy))
end

function rate(bits,gate)
    n = length(bits)
    count_yes = count(bits)
    p = count_yes/n
    pass = gate===:null ? .02<=p<=.08 : gate===:power ? p>=.8 : nothing
    (;count=count_yes,rate=p,interval=P.wilson(count_yes,n),pass)
end

function moment(values,method,arm)
    n = length(values)
    mean = sum(values)/n
    se = norm(values .- mean)/sqrt(n*(n-1))
    λ = arm===:negative ? -1 : arm===:positive ? 1 : 0
    target = method===:S ? nothing : method===:D ? -.6*λ*sqrt(2/pi)*(2/pi) : 0.
    flag = isnothing(target) ? nothing : abs(mean-target)>4se
    (;method,mean,se,target,flag)
end

function summarize(hits,shifted,moments)
    size(hits)==(N,6,3) && size(shifted)==(N,2) && size(moments)==(N,4,3) &&
        all(isfinite,moments) || error("incomplete dependence report")
    truth = map(eachindex(ARMS)) do i
        arm = ARMS[i]
        gate = arm===:clean ? :null : :descriptive
        rates = [(;method,rate(hits[:,k,i],gate)...) for (k,method) in enumerate(METHODS)]
        means = [moment(moments[:,k,i],m,arm) for (k,m) in enumerate(MOMENTS)]
        contrasts = [(;pair=(METHODS[a],METHODS[b]),P.contrast(hits[:,a,i],hits[:,b,i])...)
                     for (a,b) in CONTRASTS]
        (;arm,rates,means,contrasts)
    end
    changes = [(;arm=ARMS[i],method,P.contrast(hits[:,k,i],hits[:,k,1])...)
               for i in 2:3 for (k,method) in enumerate(METHODS)]
    power = [(;method=METHODS[k],rate(shifted[:,k],:power)...) for k in 1:2]
    (;truth,changes,power,shifted_Q_minus_S=P.contrast(shifted[:,2],shifted[:,1]))
end

# An explicit call after the registration only. There
# is no automatic draw, pilot selection, seed extension or outcome filter.
function study(state::Ref{UInt64})
    state[]==UInt64(20270211) || throw(ArgumentError("expected the registered fresh state"))
    beta = SB.calibrate()[2]
    hits,shifted,moments = falses(N,6,3),falses(N,2),zeros(N,4,3)
    first_audit = nothing
    for i in 1:N
        base,noise = B.sample(state)
        result = panel(base,noise,beta;verify=i==1)
        hits[i,:,:] .= result.hits
        shifted[i,:] .= result.shifted
        moments[i,:,:] .= result.moments
        i==1 && (first_audit=result.audit)
    end
    (;panels=N,beta,first_audit,summarize(hits,shifted,moments)...)
end

function fixture()
    base = [sin(.19*i)*(mod1(i,1500)<=300 ? 1. : .1) for i in 1:6000]
    noise = [.4*cos(.23*i) for i in 1:6000]
    result = panel(base,noise,(.002,.004,.19);verify=true)
    result.audit
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    isempty(ARGS) || error("this example accepts no flags and runs an invented fixture only")
    println(AssignmentDependence.fixture())
end
