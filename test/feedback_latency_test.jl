include(joinpath(@__DIR__,"..","examples","feedback_latency.jl"))

@testset "Conditional delay and residual scales" begin
    L = FeedbackLatency
    F = FeedbackAssignment
    data = F.trial(Ref(UInt64(20270119));schedule=:both,pilot_delay=12,suffix_delay=0)
    d = data.d
    fit = L.aligned(d)
    @test fit.lag == 12
    @test fit.E[:,1] ≈ data.e[85:end]-.65*data.e[84:end-1] atol=1e-12
    @test_throws ArgumentError L.pilot(ones(60),zeros(60))
    @test_throws ArgumentError L.pilot(d.u[2,:],d.u[1,:])
    @test_throws ArgumentError L.scales(fill(NaN,1416))
    @test_throws ArgumentError L.shifted(ones(1500),0)
    @test_throws ArgumentError L.orbit(zeros(1440),fit.E,0)
    @test L.scales(zeros(1416)) == ones(1416)
    @test L.scales(7*fit.E[:,1]) ≈ 7*L.scales(fit.E[:,1])
    @test L.shifted(collect(1:1440),1)[[1,240,241,540]] == [229,228,526,525]
    @test F.ranks(L.orbit(fit.r,zeros(1416,1),12)) == [20]
    masked = copy(d.u)
    masked[:,61:end] .= NaN
    @test L.pilot(masked[2,1:60],masked[1,1:60]) == fit.lag
    for lag in (0,12,21)
        spec = NARX([U(1+lag,2),U(2+lag,2),U(3+lag,2),U(1+lag,2)^2,constant()];warmup=84)
        @test designmatrix(spec,d).X == L.instruments(fit.r,lag)
    end
    scores = L.orbit(fit.r,fit.E,12)
    @test scores ≈ L.orbit(fit.r,7*fit.E,12) atol=1e-10
    for j in 0:19
        @test L.orbit(L.shifted(fit.r,j),fit.E,12) ≈ circshift(scores,(-j,0)) atol=1e-10
    end
    expected = [parse.(Int,split(line)) for line in readlines(joinpath(@__DIR__,"feedback_latency.txt"))]
    @test length(expected) == 160
    for (i,(seed,scale,schedule,a,b)) in enumerate((
        (20270116,.35,:both,0,0),(20270116,1.,:reference,0,0),
        (20270119,1.,:both,12,12),(20270119,1.,:both,12,0),(20270119,1.,:both,0,12)))
        result = L.study(seed;scale,schedule,pilot_delay=a,suffix_delay=b)
        @test result == reduce(hcat,expected[32i-31:32i])'
    end
end
