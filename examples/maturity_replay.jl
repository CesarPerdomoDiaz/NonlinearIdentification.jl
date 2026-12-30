# Offline, explicit five-track validation. See docs/two_heater.md for input hashes.
# julia --startup-file=no --project=. examples/maturity_replay.jl fit.txt assess.txt
using NonlinearIdentification, LinearAlgebra, Test
length(ARGS) in (2,4) || error("pass pinned TCLab files and optionally Silverbox and NMC directories")
BLAS.set_num_threads(1)
include("two_heater.jl")
include("physical_transfer.jl")
include("online_benchmark.jl")
include("feedback_budget.jl")
include("feedback_pilot.jl")
include("cluster_check.jl")
include("shared_outage.jl")
include("informative_outage.jl")
include("weighted_pilot.jl")
include("weighted_ablation.jl")

@testset "Five-track replay" begin
    # All panels and physical assessments in this replay are spent.
    @info "Closed loop · dwell and fixed-budget controls"
    @test DwellControl.validate()
    @test FeedbackBudget.validate()
    @test FeedbackBudget.validate_slow()
    @info "Closed loop · original pilot"
    pilot = FeedbackPilot.study()
    @test all(pilot.balanced)
    @test maximum(pilot.discrepancy) < 1e-9
    @test all(pilot.null_pass)
    # Reproduce the negative result at the original coefficient shift.
    @test !any(pilot.power_pass)
    @test pilot.counts == [30 30 13 13 24 24 26 26;
                           30 30 29 28 25 25 21 22;
                           30 30 13 13 24 24 26 26;
                           52 52 124 124 205 205 375 375;
                           29 29 28 27 54 55 35 38;
                           30 30 13 13 28 28 30 30;
                           101 101 64 63 359 359 335 337;
                           37 37 26 26 123 123 114 114]
    @info "Closed loop · weighted pilot"
    @test WeightedPilot.validate()
    @info "Closed loop · paired direction and weight ablation"
    @test count(WeightedAblation.replay().power_pass) == 12
    @info "Physical transfer · thermal replay"
    check_heater(ARGS[1:2])
    include(joinpath(@__DIR__,"..","test","physical_alignment.jl"))
    if length(ARGS)==4
        @info "Physical transfer · Silverbox and NMC"
        physical = PhysicalTransfer.check(ARGS[3:4])
        @test size(physical.silverbox)==(5,8)
        @test size(physical.nmc)==(5,12)
    else
        @info "Skipping Silverbox and NMC. Supply both directories for full physical replay."
    end
    @info "Uncertainty · complete selection and calibration"
    r = CalibrationReplay.replay()
    @test r.hits == [1837,56,1342]
    println(r)
    @info "Uncertainty · repeated visits"
    clusters = ClusterCheck.replay()
    @test clusters.hits == [912,896,657]
    println(clusters)
    @info "Uncertainty · shared outages"
    outage = SharedOutage.replay()
    @test [a.hits for a in outage.results] == [345,869,831,873]
    println(outage)
    @info "Uncertainty · informative visit loss"
    @test InformativeOutage.replay().linear == 439
    @info "Workflow · group isolation and model round trip"
    include(joinpath(@__DIR__,"..","test","direct_workflow.jl"))
    include(joinpath(@__DIR__,"..","test","provenance_roundtrip.jl"))
    include(joinpath(@__DIR__,"..","test","cadence.jl"))
    @info "Online · allocation and timing fixtures"
    include(joinpath(@__DIR__,"..","test","online_profile.jl"))
    for block in (1,32)
        @info "Online · 262144-sample replay" block
        result = OnlineBenchmark.bench(262144,block)
        @test result.rows == 262139
        println(result)
    end
end
