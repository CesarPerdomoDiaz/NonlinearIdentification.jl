# Synthetic inference after a 60-sample pilot. No filtering across records.
if !isdefined(@__MODULE__, :FeedbackAssignment)
    include("feedback_assignment.jl")
end

module FeedbackLatency
using NonlinearIdentification, LinearAlgebra
import ..FeedbackAssignment as FA
const DELAYS = 0:3:21
const STRUCTURE = NARX([Y(1),U(1),U(1)^2];warmup=84)
const BLOCKS = (1:216,217:516,517:816,817:1116,1117:1416)

function pilot(r,u)
    length(r)==length(u)==60 && all(isfinite,r) && all(isfinite,u) ||
        throw(ArgumentError("supply only the first 60 assignments and commands"))
    center(v) = v .- sum(v)/length(v)
    y = center(u[22:60])
    scores = map(DELAYS) do lag
        z = center(r[22-lag:60-lag])
        denom = norm(y)*norm(z)
        isfinite(denom) && denom > 0 || throw(ArgumentError("unexcited pilot"))
        abs(dot(z,y))/denom
    end
    DELAYS[argmax(scores)]
end

function scales(e)
    length(e)==1416 && all(isfinite,e) || throw(ArgumentError("invalid suffix residual"))
    rms = norm(e)/sqrt(length(e))
    iszero(rms) && return ones(length(e))
    s = zeros(length(e))
    for block in BLOCKS
        s[block] .= max(norm(view(e,block))/sqrt(length(block)),.01*rms)
    end
    all(x -> isfinite(x) && x>0,s) || throw(ArgumentError("invalid RMS scale"))
    s
end

function shifted(r,j)
    length(r)==1440 || throw(ArgumentError("expected suffix assignments only"))
    vcat(circshift(r[1:240],12*j),FA.rotate(r[241:end],j,300))
end

function instruments(r,lag)
    lag in DELAYS && length(r)==1440 || throw(ArgumentError("invalid lag or record"))
    i = 24-lag:1439-lag
    z = r[i]
    hcat(z,r[i .- 1],r[i .- 2],z.^2,ones(length(i)))
end

# Recompute the instrument columns, holding the candidate's residual and
# its block scales fixed. The resulting scores are not quadratic in parameters.
function orbit(r,E,lag)
    size(E,1)==1416 || throw(ArgumentError("misaligned targets"))
    sigma = [scales(e) for e in eachcol(E)]
    values = zeros(20,size(E,2))
    for j in 0:19
        Z = instruments(shifted(r,j),lag)
        for k in axes(E,2)
            s = sigma[k]
            values[j+1,k] = only(FA.projected(Z ./ s,reshape(E[:,k] ./ s,:,1)))
        end
    end
    values
end

function aligned(d)
    length(d)==1500 || throw(ArgumentError("one 1500-sample record required"))
    lag = pilot(d.u[2,1:60],d.u[1,1:60])
    m = designmatrix(STRUCTURE,d)
    e = m.y-m.X*FA.TRUTH
    (;lag,r=d.u[2,61:end],E=hcat(e,e-.1*m.X[:,2]))
end

function compare(d,actual)
    actual in (0,12) || throw(ArgumentError("only the two prespecified delays"))
    lag,r,E = aligned(d)
    direct,delayed = orbit(r,E,0),orbit(r,E,12)
    chosen = lag==0 ? direct : lag==12 ? delayed : orbit(r,E,lag)
    oracle = actual==0 ? direct : delayed
    adaptive = max.(direct,delayed)
    # Candidate-major order, then pilot, actual and per-shift maximum.
    vcat(lag,vec(hcat(FA.ranks(chosen),FA.ranks(oracle),FA.ranks(adaptive))'))
end

function study(seed;panels=32,pilot_delay=0,suffix_delay=pilot_delay,
               scale=1.,schedule=:both)
    rng = Ref(UInt64(seed))
    output = zeros(Int,panels,7)
    for i in 1:panels
        data = FA.trial(rng;pilot_delay,suffix_delay,scale,schedule)
        output[i,:] .= compare(data.d,suffix_delay)
    end
    output
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackLatency.BLAS.set_num_threads(1)
    for (a,b) in ((0,0),(12,12),(12,0),(0,12))
        ranks = FeedbackLatency.study(20270119;panels=512,pilot_delay=a,suffix_delay=b)
        println((a,b)," ",vec(sum(ranks[:,2:end] .== 1;dims=1)))
    end
end
