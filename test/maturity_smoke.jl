# julia --startup-file=no --project=. test/maturity_smoke.jl
# Offline synthetic checks only. The full scientific replay is separate.
using NonlinearIdentification, Test, LinearAlgebra, Random
BLAS.set_num_threads(1)

@testset "Five-track offline checks" verbose=true begin
    @info "1/5 · Closed-loop projections and paired scores"
    include("weighted_pilot.jl")
    include(joinpath(@__DIR__,"..","examples","weighted_ablation.jl"))
    @testset "Signed and squared moments" begin
        # Unequal candidate scales make it possible to detect reused weights.
        Z = [Float64(i+j) for i in 1:3, j in 1:20]
        d = (;E=[1. 0.; -1. 1.; 2. -3.],sigma=[1. 2.; 2. 4.; 4. 1.])
        w = [3.,2.,1.]
        scores = WeightedAblation.scores(Z,d,w)
        @test size(scores)==(20,8)
        for k in 1:2, a in 1:2, j in 1:20
            col = 4*(k-1)+2*a-1
            q = a==1 ? w : 1 ./ d.sigma[:,k].^2
            val = -sum(q.*Z[:,j].*d.E[:,k])/sqrt(sum(q.*Z[:,j].^2))
            @test scores[j,col] ≈ val atol=1e-12
            @test scores[j,col+1] ≈ val^2 atol=1e-12
        end
        @test_throws ErrorException WeightedAblation.scores(zeros(size(Z)),d,w)
    end
    @info "2/5 · Physical alignment fixtures"
    include("physical_alignment.jl")
    @info "3/5 · Grouped calibration and incomplete visits"
    include("shared_outage.jl")
    @info "4/5 · Held-out groups and portable models"
    include("direct_workflow.jl")
    include("provenance_roundtrip.jl")
    @info "5/5 · Online prefixes and numerical checks"
    include("online_profile.jl")
    include(joinpath(@__DIR__,"..","examples","paced_online.jl"))
    @test_throws ArgumentError PacedOnline.trace(zeros(128),zeros(128),32)
    @test_throws ArgumentError PacedOnline.trace(zeros(256),zeros(256),2)
end
