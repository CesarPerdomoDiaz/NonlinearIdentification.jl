using Test, NonlinearIdentification
include(joinpath(@__DIR__, "..", "examples", "online_profile.jl"))

@testset "Online timing counters and allocation replay" begin
    lim = OnlineProfile.LIMIT
    fixture = [(lim,0),(lim+1,0),(lim+1,1),(2lim+1,lim),(lim÷2,lim)]
    s = OnlineProfile.summarize(fixture,[10,20,30,40,50])
    @test s.events == 5
    @test s.over_no_gc == 1
    @test s.over_with_gc == 2
    @test s.residual_over == 2
    @test s.p99 == s.worst == 2lim+1
    @test s.residual_p99 == s.residual_worst == lim+1
    @test s.gc_events == 3
    @test s.clipped == 1
    @test s.gc_ns == 2lim+1
    @test s.bytes_per_call == 30
    for block in (1,32)
        r = OnlineProfile.measure(512,block)
        @test r.forecast_error <= 1e-9
        @test r.coefficient_error <= 1e-9
        k = r.kernels
        @test k.delivery.events == 384÷block
        @test k.fit.events == k.forecast.events == k.snapshot.events == 12
        @test k.snapshot.bytes_per_call ≈ k.fit.bytes_per_call + k.forecast.bytes_per_call
        @test k.snapshot.gc_ns == k.fit.gc_ns + k.forecast.gc_ns
        for d in k
            @test 0 <= d.residual_over <= d.over_with_gc+d.over_no_gc <= d.events
            @test 0 <= d.clipped <= d.gc_events <= d.events
            @test 0 <= d.residual_worst <= d.worst
            @test 0 <= d.residual_p99 <= d.p99
            @test d.bytes_per_call >= 0
        end
    end
    @test_throws ArgumentError OnlineProfile.measure(511,1)
    @test_throws ArgumentError OnlineProfile.measure(512,0)
end

@testset "Detached online fits through delayed gain reversal" begin
    # Keep every snapshot alive while later deliveries reuse both QR buffers.
    # Check every origin before and after the gain change with an independent
    # dense fit on its actual delivery prefix.
    y,u = OnlineBenchmark.signals(512)
    for block in (1,32)
        state = OnlineQR(DelayedOnline.SPEC,Experiment([0.],[0.],1.);horizon=3)
        snapshots = DirectModel[]
        for t in eachindex(y)
            t % block == 0 && OnlineBenchmark.deliver!(state,y,u,t,block)
            t >= 144 && t % 32 == 16 && push!(snapshots,fit(state))
        end
        for (j,m) in enumerate(snapshots)
            t = 144+32*(j-1)
            b = OnlineBenchmark.reference(y,u,(t÷block)*block)
            @test only(m.model.equations).coefficients ≈ b atol=1e-11 rtol=0
            prediction = b[1] + b[2]*u[t] + b[3]*u[t-1] + b[4]*u[t-2]^2
            @test OnlineProfile.project(m,u,t) ≈ prediction atol=1e-11 rtol=0
        end
        # A caller editing a snapshot must not alter another snapshot or
        # the live estimate, including metadata and nested product terms.
        saved = deepcopy(state.factors)
        m = fit(state).model
        eq = only(m.equations)
        fill!(eq.coefficients,NaN)
        empty!(last(eq.terms).args)
        empty!(eq.selected)
        empty!(m.ynames)
        empty!(m.availability)
        @test state.factors == saved
        @test length(last(only(state.spec.terms)).args) == 2
        @test length(last(only(first(snapshots).model.equations).terms).args) == 2
        fresh = fit(state).model
        @test length(fresh.ynames) == length(fresh.availability) == 1
        @test only(fresh.equations).selected == collect(1:4)
        @test only(fresh.equations).coefficients ≈ OnlineBenchmark.reference(y,u,512) atol=1e-11 rtol=0
    end
end
