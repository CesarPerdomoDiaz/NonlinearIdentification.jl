# Synthetic paired-power study. The design is frozen in docs/feedback_pilot.md.
if !isdefined(@__MODULE__, :FeedbackBudget)
    include("feedback_budget.jl")
end

module FeedbackPilot
import ..FeedbackBudget as B

const CELLS = [(mode,schedule,reset) for (mode,schedule) in B.CELLS for reset in (true,false)]
const CONTRASTS = ((5,4),(7,5),(5,6),(7,8),(7,4))

# Common random numbers within a panel. Only the two phases use distinct seeds.
function panels!(visit,seed,n)
    state = Ref(UInt64(seed))
    for i in 1:n
        base,noise = B.sample(state)
        held = reduce(vcat,[B.DC.held(base[w],:step) for w in B.WINDOWS])
        for (c,(mode,schedule,reset)) in enumerate(CELLS)
            r = mode===:iid ? base : held
            fast = B.record(r,noise,schedule,reset,.75)
            slow = B.record(r,noise,schedule,reset,.98)
            visit(i,c,r,reset,fast,slow)
        end
    end
end

function calibrate()
    fastsum,slowsum = zeros(8),zeros(8)
    panels!(20270128,128) do _,c,_,_,fast,slow
        fastsum[c] += fast.effect
        slowsum[c] += slow.effect
    end
    all(>(0),slowsum) || error("unexcited slow pilot")
    Tuple(sqrt.(fastsum ./ slowsum))
end

function rescaled(data,m)
    isfinite(m) && m>0 || throw(ArgumentError("invalid pilot multiplier"))
    E = copy(data.E)
    E[:,2] = E[:,1] - (.2*m) .* data.u[B.ORIGINS].^2
    sigma = copy(data.sigma)
    for j in 1:4
        rows = (j-1)*1416+1:j*1416
        sigma[rows,2] = B.FL.scales(view(E,rows,2))
    end
    (;E,sigma,lag=data.lag)
end

# Independent calculation from latent sensor noise and applied input.
# No design matrix, permutation array or package scaling and projection calls.
function scalar(r,data,reset,pole,m)
    values = zeros(20,3)
    residual = zeros(6000)
    weights = zeros(6000)
    for (col,shift) in enumerate((0.,.2,.2*m))
        for b in 0:1500:4500
            for i in b+84:b+1499
                residual[i] = data.e[i+1]-.65*data.e[i]-shift*data.u[i]^2
            end
            full = sum(abs2,view(residual,b+84:b+1499))/1416
            for j in 0:4
                rows = b+max(84,300*j):b+300*(j+1)-1
                localms = sum(abs2,view(residual,rows))/length(rows)
                weights[rows] .= iszero(full) ? 1. : inv(max(localms,1e-4*full))
            end
        end
        for j in 0:19
            state = moment = energy = 0.
            for i in 1:6000
                t = mod1(i,1500)
                reset && t==1 && (state=0.)
                block = t<=300 ? 240 : 300
                offset = t<=300 ? t-61 : mod(t-1,300)
                src = t<=60 ? i : i-offset+mod(offset-j*div(block,20),block)
                state += (1-pole)*(clamp(r[src],-1.,1.)-state)
                if 84 <= t+data.lag <= 1499
                    k = i+data.lag
                    moment += state^2*weights[k]*residual[k]
                    energy += state^4*weights[k]
                end
            end
            energy>0 || error("zero instrument norm")
            values[j+1,col] = moment^2/energy
        end
    end
    values
end

function audit_scores(values,reference)
    size(values)==size(reference) || throw(DimensionMismatch("incomplete audit"))
    difference = abs.(values-reference)
    @assert all(difference .<= 1e-9 .+ 1e-10 .* abs.(reference))
    for k in axes(values,2)
        @assert (B.FA.ranks(values)[k]==1) == (reference[1,k]>maximum(reference[2:end,k]))
    end
    maximum(difference)
end

function compare(r,reset,fast,slow,m;audit=false)
    rescale = rescaled(slow,m)
    f = B.scores(r,fast,reset,.75)
    s = B.scores(r,slow,reset,.98)
    w = B.scores(r,slow,reset,.75)
    sstar = B.scores(r,rescale,reset,.98)
    wstar = B.scores(r,rescale,reset,.75)
    @assert s[:,1]==sstar[:,1] && w[:,1]==wstar[:,1]
    err = 0.
    if audit
        err = max(audit_scores(f,scalar(r,fast,reset,.75,1.)[:,1:2]),
                  audit_scores(hcat(s,sstar[:,2]),scalar(r,slow,reset,.98,m)),
                  audit_scores(hcat(w,wstar[:,2]),scalar(r,slow,reset,.75,m)))
    end
    values = hcat(f[:,1],s[:,1],w[:,1],f[:,2],s[:,2],w[:,2],sstar[:,2],wstar[:,2])
    B.FA.ranks(values) .== 1,err
end

function wilson(hits,n)
    0<=hits<=n && n>0 || throw(ArgumentError("invalid count"))
    z = 1.959963984540054
    center = hits+z^2/2
    radius = z*sqrt(hits*(1-hits/n)+z^2/4)
    ((center-radius)/(n+z^2),(center+radius)/(n+z^2))
end

function contrast(a,b)
    (;discordant=count(a .!= b),B.DC.paired(a,b)...)
end

function study()
    m = calibrate()
    decisions = falses(512,8,8)
    sizes = zeros(2,8)
    discrepancy = zeros(8)
    panels!(20270129,512) do i,c,r,reset,fast,slow
        hits,err = compare(r,reset,fast,slow,m[c];audit=i==1)
        decisions[i,:,c] .= hits
        sizes[:,c] .+= (fast.effect,slow.effect)
        discrepancy[c] = max(discrepancy[c],err)
    end
    counts = dropdims(sum(decisions;dims=1);dims=1)
    rms = sqrt.(sizes ./ (512*length(B.ORIGINS)))
    matched = rms[2,:] .* m
    ratio = matched ./ rms[1,:]
    paired = [contrast(decisions[:,a,c],decisions[:,b,c]) for (a,b) in CONTRASTS,c in 1:8]
    (;m,rms=vcat(rms,permutedims(matched)),ratio,balanced=abs.(ratio .- 1) .<= .05,
      discrepancy,counts,intervals=wilson.(counts,512),paired,
      null_pass=map(x -> .02<=x/512<=.08,counts[1:2,:]),power_pass=counts[4:5,:]./512 .>= .8)
end

function report(result)
    println("Rows: null F, S, M then detection F, S, M, S*, M*")
    println("Changes: S−F, S*−S, S−M, S*−M*, S*−F")
    for (c,cell) in enumerate(CELLS)
        println(cell," pilot ",result.m[c]," RMS ",result.rms[:,c]," ratio ",result.ratio[c],
                " balanced ",result.balanced[c]," max score error ",result.discrepancy[c])
        println("counts ",result.counts[:,c]," Wilson ",result.intervals[:,c])
        println("contrasts ",result.paired[:,c])
        println("F/S null pass ",result.null_pass[:,c]," detection pass ",result.power_pass[:,c])
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    FeedbackPilot.report(FeedbackPilot.study())
end
