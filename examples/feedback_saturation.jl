# Synthetic fixed-vector diagnostics conditional on a randomized assignment.
if !isdefined(@__MODULE__, :FeedbackLatency)
    include("feedback_latency.jl")
end

module FeedbackSaturation
using LinearAlgebra, NonlinearIdentification
import ..FeedbackAssignment as FA
import ..FeedbackLatency as FL

# Thin QR gives both projected energies, with the assigned square first.
function energies(x,e,s)
    w = 1. ./ s
    A = hcat(x .* w,w)
    all(isfinite,A) && all(isfinite,e) || throw(ArgumentError("nonfinite data"))
    F = qr!(A)
    R = F.R
    abs(R[1,1]) > 0 && abs(R[2,2]) > 1e-10*norm(R[:,2]) ||
        throw(ArgumentError("unexcited or constant assignment"))
    c = F.Q'*(e .* w)
    abs2(c[1]),abs2(c[1])+abs2(c[2])
end

function standard(v)
    # Accumulate in rotation-independent order, with tied orbits set to zero.
    a = sort(v)
    a[1] == a[end] && return zeros(length(a))
    mu = sum(a)/length(a)
    sd = norm(a .- mu)/sqrt(length(a))
    (v .- mu) ./ sd
end

function aggregate(values)
    size(values) == (20,2) && all(isfinite,values) ||
        throw(ArgumentError("expected two complete finite orbits"))
    a,b = values[:,1],values[:,2]
    hcat(a,b,max.(a,b),a+b,max.(standard(a),standard(b)))
end

function assigned(r,j,lag)
    length(r)==1500 && lag in FL.DELAYS || throw(ArgumentError("invalid record or lag"))
    z = vcat(r[1:60],FL.shifted(r[61:end],j))
    clipped = clamp.(z,-1.,1.)
    filtered = similar(clipped,Float64)
    state = 0.
    for i in eachindex(z)
        state = .75*state+.25*clipped[i]
        filtered[i] = state
    end
    t = 84-lag:1499-lag
    hcat(z[t].^2,clipped[t].^2,clamp.(z[t],-.5,.5).^2,filtered[t].^2)
end

function orbit(r,lag,E,mode)
    mode in (:clip,:aggregate,:memory) || throw(ArgumentError("unknown design"))
    size(E,1)==1416 || throw(ArgumentError("misaligned residuals"))
    sigma = [FL.scales(e) for e in eachcol(E)]
    out = zeros(20,mode===:clip ? 6 : mode===:aggregate ? 5 : 4,size(E,2))
    for j in 0:19
        X = assigned(r,j,lag)
        for k in axes(E,2)
            if mode === :clip
                for l in 1:3
                    out[j+1,2l-1:2l,k] .= energies(X[:,l],E[:,k],sigma[k])
                end
            else
                for l in 2:(mode===:aggregate ? 3 : 4)
                    out[j+1,l-1,k] = first(energies(X[:,l],E[:,k],sigma[k]))
                end
            end
        end
    end
    for k in axes(E,2)
        if mode === :aggregate
            out[:,:,k] = aggregate(out[:,1:2,k])
        elseif mode === :memory
            out[:,4,k] = aggregate(out[:,[1,3],k])[:,5]
        end
    end
    out
end

function residuals(d)
    m = designmatrix(FL.STRUCTURE,d)
    e = m.y-m.X*FA.TRUTH
    hcat(e,e-.2*m.X[:,3])
end

function evaluate(data,mode)
    lag = FL.pilot(data.logged[1:60],data.command[1:60])
    E = residuals(data.d)
    if mode === :memory
        # Negative control only. Keep the requested action out of the instruments.
        wrong = Experiment(vec(data.d.y),data.command,data.d.Ts)
        E = hcat(E,residuals(wrong))
    end
    values = orbit(data.logged,lag,E,mode)
    lag,reduce(hcat,[FA.ranks(scores) for scores in eachslice(values;dims=3)])
end

function study(mode,seed;panels=32,scale=1.,schedule=:both,pole=0.)
    rng = Ref(UInt64(seed))
    map(1:panels) do i
        data = FA.trial(rng;scale,schedule,pole)
        lag,ranks = evaluate(data,mode)
        vcat(lag,vec(ranks))
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    FeedbackSaturation.BLAS.set_num_threads(1)
    for schedule in (:both,:reference), pole in (0.,.75)
        rows = FeedbackSaturation.study(:memory,20270122;panels=512,schedule,pole)
        counts = vec(sum(reduce(hcat,rows)[2:end,:].==1;dims=2))
        println((schedule,pole)," ",reshape(counts,4,4)')
    end
end
