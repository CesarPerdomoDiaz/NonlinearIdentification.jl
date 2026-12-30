include(joinpath(@__DIR__,"..","examples","feedback_projection.jl"))

@testset "Projected reference sets and post-block QR" begin
    P = FeedbackProjection
    F = FeedbackAssignment
    @test P.component(diagm([1.,1.,-1.,1.]),false) == P.whole()
    @test P.component(diagm([1.,1.,0.,1.]),false) == P.whole(true)
    @test P.component(diagm([1.,-1.,1.,1.]),false).pieces == [(-Inf,-1.),(1.,Inf)]
    @test isempty(P.component(diagm(ones(4)),false).pieces)
    @test P.combine([(1.,3.),(-2.,1.),(4.,5.)]) == [(-2.,3.),(4.,5.)]
    @test P.confidence_set(zeros(4,4,20)) == P.whole(true)
    @test_throws ArgumentError P.confidence_set(zeros(4,4,19))
    @test_throws ArgumentError P.confidence_set(fill(NaN,4,4,20))
    z = zeros(300)
    s = P.BlockQR()
    @test sizeof(s.factors)+sizeof(s.lags) == 13280
    @test_throws ArgumentError P.moments(s)
    @test_throws ArgumentError P.ingest!(s,z,z,z)
    P.ingest!(s,z,z,vcat(z,1.))
    before = copy(s.factors)
    @test_throws ArgumentError P.ingest!(s,z,z,z;final=true)
    @test_throws ArgumentError P.ingest!(s,z,fill(NaN,300),ones(300);final=true)
    @test s.rows == 298 && s.pending == 1. && s.factors == before
    P.ingest!(s,z,z,ones(300);final=true)
    @test s.rows == 597
    @test_throws ArgumentError P.moments(s)
    @test_throws ArgumentError P.ingest!(s,z,z,z;final=true)

    # Ordered NumPy endpoints. Empty, infinite and separated pieces are distinct.
    expected = readlines(joinpath(@__DIR__,"feedback_sets.txt"))
    index = 0
    function agrees(a,b)
        length(a)==length(b) && all(isapprox(x,y;rtol=1e-7,atol=1e-7) for (x,y) in zip(a,b))
    end
    for (scale,schedule) in ((1.,:constant),(.01,:constant),(1.,:both))
        rng = Ref(UInt64(20270109))
        for _ in 1:32
            data = F.trial(rng;scale,schedule)
            G = P.replay(data)
            for known in (true,false)
                index += 1
                line = expected[index]
                endpoints = line == "empty" ? Float64[] : parse.(Float64,split(line))
                result = P.confidence_set(G;known)
                @test !result.ambiguous && agrees(collect(Iterators.flatten(result.pieces)),endpoints)
            end
        end
        for n in (1500,30000)
            rng = Ref(UInt64(20270110))
            for _ in 1:(n==1500 ? 32 : 1)
                data = F.trial(rng;scale,schedule,n)
                dense,stream = P.dense(data),P.replay(data)
                @test maximum(norm(stream[:,:,j]-dense[:,:,j])/max(1.,norm(dense[:,:,j])) for j in 1:20) < 1e-10
                @test P.test_ranks(stream) == P.test_ranks(dense)
                for known in (true,false)
                    a,b = P.confidence_set(dense;known),P.confidence_set(stream;known)
                    @test a.ambiguous == b.ambiguous && agrees(collect(Iterators.flatten(a.pieces)),collect(Iterators.flatten(b.pieces)))
                end
            end
        end
    end
    @test index == length(expected)
end
