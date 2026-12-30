if !isdefined(@__MODULE__, :WeightedPilot)
    include(joinpath(@__DIR__,"..","examples","weighted_pilot.jl"))
end

@testset "Frozen assignment projection" begin
    W = WeightedPilot
    B = W.B
    w = W.weights(:both)
    @test_throws ArgumentError W.weights(:unknown)
    @test w[1] ≈ inv(.4^2*(1+.65^2-2*.65*.8))
    @test w[217] ≈ inv(.04^2+(.65*.4)^2 - 2*.65*.8*.04*.4)
    @test w[218] ≈ 100*w[1]
    r,noise = B.sample(Ref(UInt64(110129)))
    for reset in (true,false), pole in W.POLES
        X = W.design!(zeros(length(B.ORIGINS),3),r,reset,pole,B.SHIFTS[1])
        free = B.record(r,zeros(6000),:both,reset,pole)
        @test X[:,3] ≈ free.u[B.ORIGINS].^2
        @test X[:,2] ≈ B.instrument!(zeros(6000),r,B.SHIFTS[1],reset,pole)[B.ORIGINS]
        Z = W.projections(r,reset,pole,(.001,.02,.17))
        d = B.record(r,noise,:both,reset,pole)
        result = W.evaluate(Z,w,d)
        @test !any(W.evaluate(ones(size(Z)),w,d).hits)
        @test_throws ErrorException W.evaluate(zeros(size(Z)),w,d)
        for j in (1,5,20)
            t = B.ORIGINS
            noise_resid = d.e[t.+1] .- .65 .* d.e[t]
            for (k,resid) in enumerate((noise_resid, noise_resid .- .2 .* d.u[t].^2,
                                        noise_resid .- .2 .* Z[:,1]))
                @test result.scores[j,k] ≈ -sum(Z[:,j].*w.*resid)/sqrt(sum(Z[:,j].^2 .* w)) atol=1e-10
            end
        end
    end
end
