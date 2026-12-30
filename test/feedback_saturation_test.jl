include(joinpath(@__DIR__,"..","examples","feedback_saturation.jl"))

@testset "Saturation and actuator history" begin
    F = FeedbackAssignment
    S = FeedbackSaturation
    @test_throws ArgumentError F.trial(Ref(UInt64(1));pole=1.)
    @test_throws ArgumentError S.energies(ones(8),ones(8),ones(8))
    @test_throws ArgumentError S.aggregate(ones(19,2))
    @test_throws ArgumentError S.aggregate(fill(NaN,20,2))
    @test F.ranks(S.aggregate(fill(.1,20,2))) == fill(20,5)
    data = F.trial(Ref(UInt64(20270122));schedule=:both,pole=.75)
    @test data.d.u[1,2:1499] ≈ .75*data.d.u[1,1:1498]+.25*data.command[2:1499]
    @test S.residuals(data.d)[:,1] ≈ data.e[85:end]-.65*data.e[84:end-1] atol=1e-12
    zero = F.trial(Ref(UInt64(20270122));schedule=:both)
    _,ranks = S.evaluate(zero,:memory)
    @test ranks[:,1:2] == ranks[:,3:4]
    # Impulses persist through both pilot and assignment-block boundaries.
    r = zeros(1500)
    r[60] = r[300] = 2.
    x = S.assigned(r,0,0)
    @test x[1,4] ≈ (.25*.75^24)^2 rtol=1e-12
    @test x[218,4] ≈ (.25*.75)^2 rtol=1e-12
    E = S.residuals(data.d)
    ref = S.orbit(data.logged,0,E,:memory)
    for j in 0:19
        rotated = vcat(data.logged[1:60],FeedbackLatency.shifted(data.logged[61:end],j))
        @test S.orbit(rotated,0,E,:memory) ≈ circshift(ref,(-j,0,0)) atol=1e-10
    end
    lines = readlines(joinpath(@__DIR__,"feedback_saturation.txt"))
    @test length(lines)==320
    expected = [parse.(Int,split(line)) for line in lines]
    offset = 0
    for (mode,seed) in ((:clip,20270120),(:aggregate,20270121),(:memory,20270122))
        for scale in (mode === :memory ? (1.,) : (.35,1.)), schedule in (:both,:reference)
            obs = S.study(mode,seed;scale,schedule,pole=mode === :memory ? .75 : 0.)
            for row in obs
                offset += 1
                @test row == expected[offset]
            end
        end
    end
    @test offset == length(expected)
end
