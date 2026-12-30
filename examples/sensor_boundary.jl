# Independent replay of docs/sensor_boundary.md. Default: deterministic fixture.
# julia --startup-file=no --project=. -O1 examples/sensor_boundary.jl --replay
if !isdefined(@__MODULE__, :WeightedPilot)
    include("weighted_pilot.jl")
end

module SensorBoundary
using LinearAlgebra
import ..WeightedPilot as W
import ..FeedbackPilot as P
const B = W.B
const CELLS = (5,7)
const ARMS = (:K,:R,:B,:C,:BC)
const PAIRS = ((3,2),(4,2),(5,2),(5,1))
const PILOT = 20270130
const N = 256

held(base) = reduce(vcat,[B.DC.held(base[w],:step) for w in B.WINDOWS])

# Each cell has its own pooled projection. Regenerate only the two fast,
# reset, held fits needed here. Compress [sqrt(w) X, sqrt(w) d] by QR
# after each panel, retaining all four columns, without normal equations.
function calibrate()
    state = Ref(UInt64(PILOT))
    factors = [zeros(4,4) for _ in CELLS]
    roots = [sqrt.(W.weights(P.CELLS[c][2])) for c in CELLS]
    X = zeros(length(B.ORIGINS),3)
    for _ in 1:128
        base,noise = B.sample(state)
        r = held(base)
        W.design!(X,r,true,.75,B.SHIFTS[1])
        for (i,c) in enumerate(CELLS)
            data = B.record(r,noise,P.CELLS[c][2],true,.75)
            d = .2 .* abs2.(data.u[B.ORIGINS])
            factors[i] = qr!(vcat(factors[i],roots[i] .* hcat(X,d))).R
        end
    end
    map(factors) do R
        A = R[1:3,1:3]
        rank(A)==3 || error("rank-deficient boundary pilot")
        Tuple(UpperTriangular(A) \ R[1:3,4])
    end
end

# The compact rows are origins 83:1498 (zero based). Row 217 is the
# 299 -> 300 transition. Excluding it changes the divisor from 300 to 299,
# but never the full-window floor, score mask or response.
function weights(e,known)
    length(e)==length(known)==5664 || throw(DimensionMismatch("incomplete transitions"))
    all(isfinite,e) || throw(ArgumentError("nonfinite residual"))
    w = ones(5664,5)
    w[:,1] .= known
    for b in 0:1416:4248
        window = view(e,b+1:b+1416)
        all(iszero,window) && continue
        floor = 1e-4 * sum(abs2,window)/1416
        isfinite(floor) && floor>0 || error("invalid variance floor")
        precision(rows) = inv(max(floor,sum(abs2,view(window,rows))/length(rows)))
        for block in B.FL.BLOCKS
            w[b .+ block,2:5] .= precision(block)
        end
        w[b+217,3] = w[b+217,5] = w[b+216,2]
        w[b+218:b+516,4:5] .= precision(218:516)
    end
    all(v -> isfinite(v) && v>0,w) || error("invalid boundary weight")
    w
end

# Preweight both vectors, then project onto the unit-length instrument.
# Only the assignment changes across columns of Z. Do not square the score.
function scores(Z,E,known)
    size(Z)==(5664,20) && size(E)==(5664,2) || throw(DimensionMismatch("misaligned panel"))
    out = zeros(20,5,2)
    x = zeros(5664)
    for (k,e) in enumerate(eachcol(E))
        for (a,w) in enumerate(eachcol(weights(e,known)))
            root = sqrt.(w)
            response = root .* e
            for (j,z) in enumerate(eachcol(Z))
                x .= root .* z
                d = norm(x)
                isfinite(d) && d>0 || error("invalid assignment norm")
                out[j,a,k] = -dot(x,response)/d
            end
        end
    end
    all(isfinite,out) || error("nonfinite signed score")
    out
end

function decisions(values)
    size(values)==(20,5,2) && all(isfinite,values) || error("incomplete score audit")
    [values[1,a,k] > maximum(view(values,2:20,a,k)) for a in 1:5,k in 1:2]
end

# Independent first-panel reconstruction. Work on the 6000-sample clock,
# regenerating the applied input from the unheld base and innovations.
# Noise already has SD .4, including at the first sample of every reset.
function scalar_record(base,noise,changing)
    v,u = zeros(6000),zeros(6000)
    for b in 0:1500:4500
        x = act = ar = 0.
        for t in 0:1499
            i = b+t+1
            ar = t==0 ? noise[i] : .8*ar+.6*noise[i]
            v[i] = changing && t>=300 ? .1*ar : ar
            first = t<60 ? i : i-mod(t,t<300 ? 12 : 15)
            cmd = clamp(base[first]-.55*(x+v[i]),-1.,1.)
            act += .25*(cmd-act)
            u[i] = act
            x = .65*x + act*(.7+.08*act)
        end
    end
    v,u
end

function scalar_weights(v,u,changing,shift)
    e = zeros(6000)
    w = zeros(6000,5)
    for b in 0:1500:4500
        for i in b+84:b+1499
            e[i] = v[i+1]-.65*v[i]-shift*u[i]^2
        end
        function ms(lo,hi)
            s = 0.
            for t in lo:hi
                s += e[b+t+1]^2
            end
            s/(hi-lo+1)
        end
        floor = .0001*ms(83,1498)
        precision(lo,hi) = iszero(floor) ? 1. : inv(max(floor,ms(lo,hi)))
        for t in 83:1498
            i = b+t+1
            s = changing && t>=300 ? .04 : .4
            f = changing && t>=299 ? .04 : .4
            # Next innovation and inherited AR state are independent.
            w[i,1] = inv((.6*f)^2+(.8*f-.65*s)^2)
            block = div(t+1,300)
            raw = precision(max(83,300*block-1),300*block+298)
            w[i,2] = raw
            w[i,3] = t==299 ? precision(83,298) : raw
            w[i,4] = 300<=t<=598 ? precision(300,598) : raw
            w[i,5] = t==299 ? w[i,3] : w[i,4]
        end
    end
    e,w
end

# Rotate the 20 dwell units directly in each suffix block. Rebuild both
# assignment-only states from zero, including the unscored prefix.
function scalar(base,noise,changing,beta)
    v,u = scalar_record(base,noise,changing)
    out = zeros(20,5,2)
    for (k,shift) in enumerate((0.,.2))
        e,w = scalar_weights(v,u,changing,shift)
        for j in 0:19
            moment,energy = zeros(5),zeros(5)
            for b in 0:1500:4500
                x = act = filt = 0.
                for t in 0:1499
                    start = t<300 ? 60 : t-mod(t,300)
                    width = t<300 ? 12 : 15
                    src = t<60 ? t : start+width*mod(div(t-start,width)-j,20)
                    r = base[b+src+1]
                    filt += .25*(clamp(r,-1.,1.)-filt)
                    act += .25*(clamp(r-.55*x,-1.,1.)-act)
                    x = .65*x+act*(.7+.08*act)
                    83<=t<=1498 || continue
                    z = beta[1]+beta[2]*filt^2+beta[3]*act^2
                    i = b+t+1
                    for a in 1:5
                        moment[a] -= w[i,a]*e[i]*z
                        energy[a] += w[i,a]*z^2
                    end
                end
            end
            all(q -> isfinite(q) && q>0,energy) || error("invalid scalar norm")
            out[j+1,:,k] .= moment ./ sqrt.(energy)
        end
    end
    out
end

function audit(values,reference)
    hits = decisions(values)
    size(reference)==size(values) && all(isfinite,reference) || error("invalid reference")
    diff = abs.(values-reference)
    all(diff .<= 1e-8 .* (1 .+ abs.(reference))) || error("scalar score mismatch")
    for a in 1:5,k in 1:2
        unique_max = count(>=(reference[1,a,k]),view(reference,:,a,k))==1
        hits[a,k]==unique_max || error("scalar decision mismatch")
    end
    (;scores=length(diff),decisions=length(hits),max_error=maximum(diff))
end

function panel(base,noise,beta)
    length(base)==length(noise)==6000 || throw(DimensionMismatch("incomplete panel"))
    r = held(base)
    map(eachindex(CELLS)) do i
        schedule = P.CELLS[CELLS[i]][2]
        data = B.record(r,noise,schedule,true,.75)
        # B.record already verifies the true residual against the latent noise.
        departure = .2 .* abs2.(data.u[B.ORIGINS])
        maximum(abs,data.E[:,1]-departure-data.E[:,2]) < 1e-12 ||
            error("misaligned quadratic departure")
        Z = W.projections(r,true,.75,beta[i])
        scores(Z,data.E,W.weights(schedule))
    end
end

function summarize(hits)
    n = size(hits,1)
    n>=2 && size(hits)==(n,5,2) || throw(DimensionMismatch("need paired decisions"))
    counts = [count(view(hits,:,a,k)) for a in 1:5,k in 1:2]
    contrasts = [P.contrast(hits[:,a,2],hits[:,b,2]) for (a,b) in PAIRS]
    (;arms=ARMS,counts,rates=counts ./ n,intervals=P.wilson.(counts,n),
     null_pass=map(h -> .02<=h/n<=.08,counts[:,1]),power_pass=counts[:,2] ./ n .>= .8,
     pairs=[(ARMS[a],ARMS[b]) for (a,b) in PAIRS],contrasts)
end

function paired(draw,beta,n)
    hits = falses(n,5,2,2)
    checks = NamedTuple[]
    for i in 1:n
        base,noise = draw()
        values = panel(base,noise,beta)
        for (j,c) in enumerate(CELLS)
            if i==1
                ref = scalar(base,noise,c==5,beta[j])
                push!(checks,audit(values[j],ref))
            end
            hits[i,:,:,j] .= decisions(values[j])
        end
    end
    [(;cell=c,audit=checks[j],summarize(view(hits,:,:,:,j))...) for (j,c) in enumerate(CELLS)]
end

# Exercise both scoring paths on the first two development draws only.
function development()
    beta = calibrate()
    state = Ref(UInt64(PILOT))
    rows = paired(() -> B.sample(state),beta,2)
    (;beta,audits=[row.audit for row in rows])
end

# Rows 5,7. Columns null K R B C BC, detection K R B C BC, then discordances
# B-R C-R BC-R BC-K. Check that each implied 2-by-2 table is feasible.
function check_table(expected::AbstractMatrix{<:Integer})
    size(expected)==(2,14) && all(h -> 0<=h<=N,expected) ||
        throw(ArgumentError("need the complete registered reference table"))
    for r in eachrow(expected), (j,(a,b)) in enumerate(PAIRS)
        x,y,d = Int(r[5+a]),Int(r[5+b]),Int(r[10+j])
        abs(x-y)<=d<=min(x+y,2N-x-y) && iseven(x+y-d) ||
            throw(ArgumentError("impossible paired detection counts"))
    end
    expected
end

function compare(rows,expected)
    length(rows)==2 || error("incomplete boundary replay")
    for (i,c) in enumerate(CELLS)
        row = rows[i]
        row.cell==c || error("unexpected cell order")
        observed = vcat(vec(row.counts),[p.discordant for p in row.contrasts])
        observed==expected[i,:] || error("boundary replay mismatch in cell $c, got $observed")
    end
    rows
end

# First Node assessment at 269c419, seed 20270202. Independently reproduced
# in Julia before inspecting the reference. Column order as in check_table.
const EXPECTED = [
    19 20 19 20 18  249 141 248 145 249  109 4 110 0
    17 18 17 18 17  241 241 241 241 241    0 0   0 0
]

function replay(expected=EXPECTED)
    check_table(expected)
    beta = calibrate()
    state = Ref(UInt64(20270202))
    compare(paired(() -> B.sample(state),beta,N),expected)
end

function fixture()
    e = zeros(5664)
    e[217] = 2.
    w = weights(e,W.weights(:both))
    @assert w[217,1] ≈ inv(.05256)
    @assert w[217,2] ≈ 75. && w[217,4]==w[217,2]
    @assert w[217,3] ≈ 3540000. && w[217,5]==w[217,3]
    @assert w[218,2]==w[218,3] && w[218,4]==w[218,5]==w[217,3]
    @assert all(==(1.),w[1417:end,2:5])
    true
end

function main(args)
    if isempty(args)
        fixture()
        println("Boundary fixture passed")
    elseif args==["--replay"]
        for row in replay()
            println(row)
        end
    else
        throw(ArgumentError("expected no arguments or --replay"))
    end
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    SensorBoundary.main(ARGS)
end
