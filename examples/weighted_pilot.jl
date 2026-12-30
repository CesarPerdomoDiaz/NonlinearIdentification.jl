# Synthetic calibration and directional assignment test. See docs/weighted_pilot.md.
if !isdefined(@__MODULE__, :FeedbackPilot)
    include("feedback_pilot.jl")
end

module WeightedPilot
using LinearAlgebra
import ..FeedbackPilot as P
const B = P.B

function weights(schedule)
    schedule in (:both,:reference) || throw(ArgumentError("unknown noise schedule"))
    sd(t) = schedule === :both && mod1(t,1500)>300 ? .04 : .4
    [inv(sd(t+1)^2 + (.65sd(t))^2 - 2*.65*.8*sd(t)*sd(t+1)) for t in B.ORIGINS]
end

# Rebuild nominal states even for unscored observations.
function design!(X,r,reset,pole,perm)
    row = 0
    f = u = x = 0.
    for b in 0:1500:4500
        reset && (f=u=x=0.)
        for t in 1:1500
            a = r[b+perm[t]]
            f = pole*f+(1-pole)*clamp(a,-1.,1.)
            u = pole*u+(1-pole)*clamp(a-.55*x,-1.,1.)
            x = .65*x+.7*u+.08*u^2
            if 84<=t<=1499
                row += 1
                X[row,1] = 1.
                X[row,2] = f^2
                X[row,3] = u^2
            end
        end
    end
    X
end

const POLES = (.75,.98)
function calibrate()
    G = [zeros(3,3) for c in 1:8, a in 1:2]
    h = [zeros(3) for c in 1:8, a in 1:2]
    X = zeros(length(B.ORIGINS),3)
    P.panels!(20270130,128) do _,c,r,reset,fast,slow
        w = weights(P.CELLS[c][2])
        for (a,data) in enumerate((fast,slow))
            design!(X,r,reset,POLES[a],B.SHIFTS[1])
            G[c,a] .+= X'*(w.*X)
            h[c,a] .+= X'*(w.*(.2 .* data.u[B.ORIGINS].^2))
        end
    end
    map(G,h) do g,v
        rank(g)==3 || error("rank-deficient development design")
        Tuple(cholesky(Symmetric(g)) \ v)
    end
end

function projections(r,reset,pole,beta)
    Z = zeros(length(B.ORIGINS),20)
    X = zeros(length(B.ORIGINS),3)
    for (j,perm) in enumerate(B.SHIFTS)
        design!(X,r,reset,pole,perm)
        mul!(view(Z,:,j),X,collect(beta))
    end
    Z
end

function evaluate(Z,w,data)
    z = view(Z,:,1)
    d = .2 .* data.u[B.ORIGINS].^2
    @assert maximum(abs,data.E[:,1] .- d .- data.E[:,2]) < 1e-12
    E = hcat(data.E,data.E[:,1] .- .2 .* z)
    norm2 = (Z.^2)'*w
    all(x -> isfinite(x) && x>0,norm2) || error("invalid projection norm")
    scores = -(Z'*(w.*E)) ./ sqrt.(norm2)
    all(isfinite,scores) || error("invalid projection score")
    hits = [s[1] > maximum(view(s,2:20)) for s in eachcol(scores)]
    (;hits,scores,energy=(norm2[1],dot(w,d.^2),dot(w,z.*d)))
end

function study()
    beta = calibrate()
    decisions = falses(512,3,3,8)
    energy = zeros(3,3,8)
    P.panels!(20270131,512) do i,c,r,reset,fast,slow
        w = weights(P.CELLS[c][2])
        F = projections(r,reset,.75,beta[c,1])
        S = projections(r,reset,.98,beta[c,2])
        for (a,(Z,data)) in enumerate(((F,fast),(S,slow),(F,slow)))
            result = evaluate(Z,w,data)
            decisions[i,:,a,c] .= result.hits
            energy[:,a,c] .+= result.energy
        end
    end
    cosine = energy[3,:,:] ./ sqrt.(energy[1,:,:].*energy[2,:,:])
    counts = dropdims(sum(decisions;dims=1);dims=1)
    paired = [P.contrast(decisions[:,2,a,c],decisions[:,2,a,c+1]) for a in 1:3,c in 1:2:7]
    (;beta,counts,cosine,paired,intervals=P.wilson.(counts,512),
      null_pass=map(h -> .02<=h/512<=.08,counts[1,1:2,:]),
      power_pass=counts[2,1:2,:] ./ 512 .>= .8)
end

# Numerical reproduction of the frozen simulation, including low power.
function validate(result=study())
    expected = [23 222 41  28 35 28   23 25 41
                28 182 43  32 39 34   28 28 43
                15 486 85  28 120 37  15 35 85
                25 467 85  35 74 38   25 32 85]
    for c in 1:8
        @assert vec(result.counts[:,:,c]) == expected[cld(c,2),:]
    end
    @assert all(result.null_pass) && !any(result.power_pass[2,:])
    @assert all(d -> d.discordant==0,result.paired)
    true
end

function report(result)
    println("cell arm null detection invalid cosine intervals coefficients")
    for c in 1:8,a in 1:3
        println(c," ",("F","S","M")[a]," ",join(result.counts[:,a,c]," "),
                " ",result.cosine[a,c]," ",result.intervals[:,a,c]," ",result.beta[c,a==2 ? 2 : 1])
    end
    println("F, S, M by pair ",result.paired)
    println("F, S null ",result.null_pass," detection ",result.power_pass)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    result = WeightedPilot.study()
    WeightedPilot.report(result)
    WeightedPilot.validate(result)
end
