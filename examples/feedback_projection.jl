# Inversion at 5% for the specific 20 assignments in feedback_assignment.jl.
if !isdefined(@__MODULE__, :FeedbackAssignment)
    include("feedback_assignment.jl")
end

module FeedbackProjection
using LinearAlgebra
import ..FeedbackAssignment as FA

const Interval = Tuple{Float64,Float64}
const TOL = 1e-11
whole(ambiguous=false) = (pieces=[(-Inf,Inf)], ambiguous=ambiguous)

# Solve c + 2db + ab² <= 0. Preserve unbounded components and ties.
function scalar_set(M)
    c,d,a = M[1,1],M[1,2],M[2,2]
    disc = d*d-a*c
    if !isfinite(disc) || abs(a) <= TOL || abs(disc) <= TOL*max(d*d,abs(a*c),TOL)
        return whole(true)
    end
    if disc < 0
        return a < 0 ? whole() : (pieces=Interval[],ambiguous=false)
    end
    q = -d-copysign(sqrt(disc),d)
    lo,hi = minmax(q/a,c/q)
    isfinite(lo) && isfinite(hi) || return whole(true)
    pieces = a > 0 ? [(lo,hi)] : [(-Inf,lo),(hi,Inf)]
    (;pieces,ambiguous=false)
end

function combine(parts)
    result = Interval[]
    for (lo,hi) in sort(parts)
        if isempty(result) || lo > last(result)[2]
            push!(result,(lo,hi))
        else
            result[end] = (result[end][1],max(hi,result[end][2]))
        end
    end
    result
end

# Ordered coordinates [1,b,a,c]. Eliminate both nuisance coefficients
# separately for each alternative. Only the known slice uses true values.
function component(M,known)
    if known
        H = [1. 0.; 0. 1.; .65 0.; .08 0.]
        return scalar_set(H'*M*H)
    end
    D = Symmetric(M[3:4,3:4])
    λ = eigmin(D)
    λ < -TOL && return whole()
    λ <= TOL && return whole(true)
    B = M[1:2,3:4]
    S = M[1:2,1:2]-B*(D \ B')
    norm(S-S') <= 1e-9 || return whole(true)
    scalar_set(S)
end

function confidence_set(grams;known=false)
    size(grams) == (4,4,20) && all(isfinite,grams) ||
        throw(ArgumentError("need all 20 finite projected matrices"))
    scale = max(1.,maximum(abs,grams))
    parts = Interval[]
    ambiguous = false
    for j in 2:20
        s = component((grams[:,:,1]-grams[:,:,j])/scale,known)
        !s.ambiguous && s.pieces == [(-Inf,Inf)] && return whole()
        ambiguous |= s.ambiguous
        append!(parts,s.pieces)
    end
    ambiguous ? whole(true) : (pieces=combine(parts),ambiguous=false)
end

function checkrank(s,n)
    length(s)==5 && last(s)>max(n,5)*eps(Float64)*first(s) ||
        throw(ArgumentError("rank deficient assignment"))
end

function dense(data)
    m = FA.aligned(data)
    W = hcat(m.y,-m.X[:,2],-m.X[:,1],-m.X[:,3])
    G = zeros(4,4,20)
    for j in 1:20
        Z = FA.instruments(FA.rotate(data.logged,j-1,300))
        F = svd(Z;full=false)
        checkrank(F.S,size(Z,1))
        P = F.U'*W
        G[:,:,j] = P'*P
    end
    G
end

mutable struct BlockQR
    factors::Array{Float64,3}
    lags::Matrix{Float64}
    rows::Int
    pending::Union{Nothing,Float64}
    closed::Bool
end
BlockQR() = BlockQR(zeros(9,9,20),zeros(2,20),0,nothing,false)

# A nonfinal block closes when the next output arrives. Accept 301
# outputs in that case, with one shared value across successive blocks.
function ingest!(state::BlockQR,r,u,y;final=false)
    !state.closed && length(r)==length(u)==300 && length(y)==(final ? 300 : 301) ||
        throw(ArgumentError("need one complete open block and aligned outputs"))
    all(isfinite,r) && all(isfinite,u) && all(isfinite,y) ||
        throw(ArgumentError("nonfinite block"))
    isnothing(state.pending) || state.pending == y[1] ||
        throw(ArgumentError("output overlap does not match"))
    t = (state.rows == 0 ? 3 : 1):(final ? 299 : 300)
    W = hcat(y[t .+ 1],-u[t],-y[t],-(u[t].^2))
    factors,lags = similar(state.factors),similar(state.lags)
    for j in 1:20
        z = circshift(r,15*(j-1))
        h = vcat(state.lags[:,j],z)
        Z = hcat(z[t],h[t .+ 1],h[t],z[t].^2,ones(length(t)))
        R = qr(vcat(state.factors[:,:,j],hcat(Z,W))).R
        all(isfinite,R) || throw(ArgumentError("nonfinite QR factor"))
        factors[:,:,j] = R
        lags[:,j] = z[299:300]
    end
    state.factors,state.lags = factors,lags
    state.rows += length(t)
    state.pending = final ? nothing : Float64(y[end])
    state.closed = final
    state
end

function moments(state::BlockQR)
    state.closed || throw(ArgumentError("record is still open"))
    G = zeros(4,4,20)
    for j in 1:20
        checkrank(svdvals(state.factors[1:5,1:5,j]),state.rows)
        P = state.factors[1:5,6:9,j]
        G[:,:,j] = P'*P
    end
    G
end

function replay(data)
    n = length(data.logged)
    n > 0 && n%300 == 0 || throw(ArgumentError("partial blocks are unsupported"))
    state = BlockQR()
    for stop in 300:300:n
        t = stop-299:stop
        ingest!(state,data.logged[t],data.d.u[1,t],data.d.y[1,stop-299:min(n,stop+1)];
                final=stop==n)
    end
    @assert state.rows == n-3
    moments(state)
end

function test_ranks(G)
    [begin
        h = [1.,b,.65,.08]
        scores = [dot(h,M*h) for M in eachslice(G;dims=3)]
        count(>=(first(scores)),scores)
    end for b in (.7,.8)]
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackProjection.BLAS.set_num_threads(1)
    for (scale,schedule) in ((1.,:constant),(.01,:constant),(1.,:both))
        data = FeedbackAssignment.trial(Ref(UInt64(20270109));scale,schedule)
        G = FeedbackProjection.replay(data)
        println((;scale,schedule,result=FeedbackProjection.confidence_set(G)))
    end
end
