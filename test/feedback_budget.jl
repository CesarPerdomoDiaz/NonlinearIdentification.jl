include(joinpath(@__DIR__,"..","examples","feedback_budget.jl"))

@testset "Fixed acquisition budget under actuator memory" begin
    B = FeedbackBudget
    seed = UInt64(20270126)
    r,innovation = B.sample(Ref(seed))
    @test_throws ArgumentError B.study(panels=1)
    @test_throws ArgumentError B.record(r,innovation[1:end-1],:both,true)
    @test_throws ArgumentError B.record(r,innovation,:constant,false)
    @test length(B.ORIGINS)==5664
    for j in 0:19
        p = B.SHIFTS[j+1]
        @test p[1:60] == 1:60
        @test all(B.SHIFTS[k+1][p]==B.SHIFTS[mod(j+k,20)+1] for k in 0:19)
    end
    # Compare against a separately generated record per reset, or one
    # uninterrupted simulation. No command from one reset feeds the next.
    for reset in (true,false)
        data = B.record(r,innovation,:both,reset)
        rng = Ref(seed)
        for w in (reset ? B.WINDOWS : (1:6000,))
            ref = FeedbackAssignment.trial(rng;n=length(w),schedule=:both,pole=.75)
            @test data.e[w] ≈ ref.e
            @test data.y[w] ≈ vec(ref.d.y)
            @test data.u[first(w):last(w)-1] ≈ ref.d.u[1,1:end-1]
        end
        scores = B.scores(r,data,reset)
        @test_throws ArgumentError B.scores(zeros(6000),data,reset)
        for j in (0,7,19)
            p = B.SHIFTS[j+1]
            rotated = reduce(vcat,[r[w][p] for w in B.WINDOWS])
            @test B.scores(rotated,data,reset) ≈ circshift(scores,(-j,0)) atol=1e-10
            # Explicitly reconstruct the lagged assignment-only instrument.
            filtered = zeros(6000)
            for i in eachindex(rotated)
                previous = i==1 || (reset && mod1(i,1500)==1) ? 0. : filtered[i-1]
                filtered[i] = .75*previous+.25*clamp(rotated[i],-1.,1.)
            end
            z = filtered[B.ORIGINS .- data.lag].^2
            for k in 1:2
                qrscore = first(FeedbackSaturation.energies(z,data.E[:,k],data.sigma[:,k]))
                @test scores[j+1,k] ≈ qrscore atol=1e-10
            end
        end
    end
    impulse = zeros(6000)
    impulse[1500] = 2.
    @test B.instrument!(similar(r),impulse,B.SHIFTS[1],true)[1501]==0.
    @test B.instrument!(similar(r),impulse,B.SHIFTS[1],false)[1501]==(.75*.25)^2
    if Sys.islinux() && VERSION >= v"1.11"
        @test B.validate()
    end
end
