include(joinpath(@__DIR__,"..","examples","feedback_pilot.jl"))

@testset "Independent pilot for slow actuator sensitivity" begin
    P = FeedbackPilot
    B = FeedbackBudget
    @test_throws ArgumentError P.wilson(3,2)
    @test P.wilson(256,512)[1] ≈ 1-P.wilson(256,512)[2]
    @test round.(100 .* P.wilson(67,512);digits=2) == (10.44,16.28)
    @test P.contrast([true,false],[false,false]) == (discordant=1,change=.5,se=.5)
    @test_throws AssertionError P.audit_scores(zeros(20,1),ones(20,1))
    @test_throws DimensionMismatch P.audit_scores(zeros(20,1),zeros(20,2))
    # A change in the unique maximum is a failure even inside score tolerance.
    near = zeros(20,1)
    near[1] = 1e-12
    @test_throws AssertionError P.audit_scores(near,zeros(20,1))
    # Use test-only draws. Both records have a nontrivial actuator history.
    base,noise = B.sample(Ref(UInt64(110128)))
    held = reduce(vcat,[DwellControl.held(base[w],:step) for w in B.WINDOWS])
    for (mode,schedule,reset) in P.CELLS
        r = mode===:iid ? base : held
        fast = B.record(r,noise,schedule,reset,.75)
        slow = B.record(r,noise,schedule,reset,.98)
        original = copy(slow.E)
        @test_throws ArgumentError P.rescaled(slow,NaN)
        @test_throws ArgumentError P.rescaled(slow,0.)
        raised = P.rescaled(slow,4.)
        @test raised.E[:,1] == original[:,1]
        @test raised.sigma[:,1] == slow.sigma[:,1]
        @test raised.E[:,2] ≈ original[:,1] - .8*slow.u[B.ORIGINS].^2
        @test raised.sigma[:,2] != slow.sigma[:,2]
        @test slow.E == original
        hits,err = P.compare(r,reset,fast,slow,4.;audit=true)
        @test length(hits)==8
        @test err < 1e-7
        control,_ = P.compare(r,reset,fast,slow,1.)
        @test hits[1:6] == control[1:6]
        @test control[5:6] == control[7:8]
    end
end
