include(joinpath(@__DIR__,"..","examples","dwell_control.jl"))

@testset "Conditional dwell and independent effect-size calibration" begin
    D = DwellControl
    @test_throws ArgumentError D.held(ones(1499),:step)
    @test_throws ArgumentError D.held(ones(1500),:unknown)
    @test_throws ArgumentError D.study(:both;panels=1)
    @test !any(D.rejected(ones(20,4,2)))  # ties never reject
    @test D.multiplier(:both) ≈ 6.93483 atol=6e-6
    @test D.multiplier(:reference) ≈ 6.31186 atol=6e-6

    base = FeedbackAssignment.trial(Ref(UInt64(20270125));schedule=:both,pole=.75)
    @test_throws ArgumentError D.replay(base,:step,1.)
    iid = D.replay(base,:iid,.75)
    @test iid.d.y ≈ base.d.y
    @test iid.d.u[1,1:1499] ≈ base.d.u[1,1:1499]
    @test_throws ArgumentError D.scores(iid,NaN)
    step = D.held(base.logged,:step)
    @test step[61:72] == fill(base.logged[61],12)
    @test step[301:315] == fill(base.logged[301],15)
    for mode in D.MODES
        data = D.replay(base,mode,.75)
        @test data.r[1:60] == base.logged[1:60]
        @test data.command[1:60] ≈ base.command[1:60]
        for j in 0:19
            rotated = vcat(base.logged[1:60],FeedbackLatency.shifted(base.logged[61:end],j))
            @test D.held(rotated,mode)[61:end] == FeedbackLatency.shifted(data.r[61:end],j)
        end
        values = D.scores(data,6.)
        # A uniformly chosen orbit member has exactly 1/20 rejection
        # probability for this fixture with unique maxima.
        @test sum(D.rejected(circshift(values,(j,0,0))) for j in 0:19) == ones(Int,3,4)
        # Compare thin QR scores against scalar weighted projections
        # formed directly from the known null innovations.
        lag = FeedbackLatency.pilot(data.r[1:60],data.command[1:60])
        err = data.e[85:end]-.65*data.e[84:end-1]
        w = FeedbackLatency.scales(err) .^ (-2)
        for j in (0,7,19)
            z = FeedbackSaturation.assigned(data.r,j,lag)
            for k in 1:3
                x = z[:,k+1]
                @test values[j+1,k,1] ≈ dot(x,w.*err)^2/dot(x,w.*x) atol=1e-10
            end
        end
    end
    if Sys.islinux() && VERSION >= v"1.11"
        @test D.validate()
    end
end
