# Full-panel complements to the short feedback_assignment_test.jl.
# invocations without --replay never draw a panel.
using Test
include(joinpath(@__DIR__,"..","examples","actuator_replay.jl"))

module ReferenceReplay
import ..FeedbackAssignment as F
import ..ActuatorReplay as A
using LinearAlgebra

function timing(data)
    m = F.aligned(data)
    # Only logged instruments move. The final reference entry never
    # supplies an instrument, so no additional innovation is needed.
    logs = (data.logged, data.logged+2data.e, data.logged+2circshift(data.e,-1))
    vec([only(F.projected(F.whiten(F.instruments(r);rho),
                          F.whiten(m.E[:,1:1];rho))) > F.CRITICAL
         for rho in (.7,.8,.9), r in logs])
end

function randomization(data)
    m = F.aligned(data)
    global_rank = F.ranks(F.orbit(data.logged,m.E,1500))
    oracle = F.projected(F.whiten(m.Z),F.whiten(m.E)) .> F.CRITICAL
    vcat(global_rank.==1,oracle)
end

function summarize(io, label, hits, expected, pairs; extra=())
    size(hits) == (length(expected),512) || error("incomplete replay")
    counts = vec(sum(hits;dims=2))
    counts==expected || error("$label counts $counts differ from $expected")
    changes = [A.contrast(hits[i,:],hits[j,:]) for (i,j) in pairs]
    println(io,join((label,counts...,first.(changes)...,last.(changes)...,extra...),","))
end

function replay(io)
    # Model coefficient error medians from unwhitened LS and two-stage LS.
    middle(v) = sum(sort(v)[256:257])/2
    for (i,(scale,limit,contamination)) in enumerate(((1,4,0),(1,1,0),(.01,4,0),(.01,1,0),(1,1,2)))
        rng = Ref(UInt64(20270105))
        z = [F.sensor_checks(F.trial(rng;scale,limit,contamination)) for _ in 1:512]
        expected = i<=2 ? [23,512,77,512] : i<=4 ? [23,24,77,94] : [26,512,512,512]
        summarize(io,"oracle$i",reduce(hcat,[v.reject for v in z]),expected,();
                  extra=(middle([v.ls for v in z]),middle([v.iv for v in z])))
    end
    rng = Ref(UInt64(20270106))
    matrix = reduce(hcat,[timing(F.trial(rng)) for _ in 1:512])
    summarize(io,"timing",matrix,[17,34,145,433,43,496,512,512,512],[(j,2) for j in 1:9])
    for (i,(scale,contamination)) in enumerate(((1,0),(.01,0),(1,2)))
        rng = Ref(UInt64(20270107))
        hits = reduce(hcat,[randomization(F.trial(rng;scale,contamination)) for _ in 1:512])
        expected = ([20,512,25,512],[20,25,25,29],[510,512,30,512])[i]
        summarize(io,"random$i",hits,expected,((1,3),(2,4)))
    end
    for (i,schedule) in enumerate((:constant,:reference,:both))
        hits = F.study(20270108;panels=512,schedule) .== 1
        expected = ([28,512,26,512],[27,478,23,491],[185,511,21,490])[i]
        summarize(io,"block$i",permutedims(hits),expected,((3,1),(4,2)))
    end
end
end

@testset "Reference replay" begin
    R = ReferenceReplay
    @test R.F.ranks(ones(20,2)) == [20,20]
    @test_throws ErrorException R.summarize(IOBuffer(),"incomplete",falses(2,32),[0,0],())
    @test_throws ErrorException R.summarize(IOBuffer(),"mismatch",falses(2,512),[0,1],())
    if ARGS==["--replay"]
        R.BLAS.set_num_threads(1)
        logdir = joinpath(@__DIR__,"..","outputs","closed_loop")
        mkpath(logdir)
        open(R.replay,joinpath(logdir,"reference_native.csv"),"w")
        println("Verified 53 fixed-vector reference counts")
    elseif !isempty(ARGS)
        error("only --replay is supported")
    end
end
