# The timing script measures the user's own model, period and budget and
# reports every miss. Short synthetic runs, no statement about this computer.
module DeviceTimingTests
using Test, NonlinearIdentification, Random, TOML
include("../examples/device_timing.jl")
const DT = DeviceTiming

function saved_model(dir;kw...)
    rng = Xoshiro(20271399)
    u,y = randn(rng,200),zeros(200)
    foreach(k -> y[k]=0.6y[k-1]+0.4u[k-1]+0.01randn(rng),2:200)
    d = Experiment(y,u,0.002;ynames="speed",unames="drive")
    path = joinpath(dir,"model.toml")
    save_model(path,fitdirect(NARX(ylags=1:3,ulags=1:3,basis=PolynomialBasis(2)),d;horizon=4,kw...))
    path
end
quiet(f) = redirect_stdout(f,devnull)
rows(out) = [parse.(Int,split(l,',')) for l in readlines(joinpath(out,"ticks.csv"))[2:end]]

@testset "Timing of one saved model against a declared budget" begin
    mktempdir() do dir
        for (i,kw) in enumerate(((;),(;preprocess=:standardize)))
            out = joinpath(dir,"run-$i")
            s = quiet(() -> DT.main([saved_model(dir;kw...),"0.002","0.001","0.4",out]))
            r = rows(out)
            @test length(r) == s["ticks"] == 200
            due,start,finish = (getindex.(r,j) for j in 2:4)
            @test due == 2_000_000 .* (1:200)              # the schedule never moves
            @test all(start .>= due) && all(finish .>= start) && issorted(finish)
            # The summary follows from the stored times.
            late = sort(finish.-due)
            @test s["latency_ns"]["worst"] == last(late)
            @test s["latency_ns"]["p99"] == late[ceil(Int,0.99*200)]
            @test s["misses"] == count(>(1_000_000),late)
            @test s["within_budget"] == (last(late) <= 1_000_000)
            stored = TOML.parsefile(joinpath(out,"summary.toml"))
            @test stored["misses"] == s["misses"]
            declared = TOML.parsefile(joinpath(out,"declared.toml"))
            @test declared["budget_s"] == 0.001 && declared["period_s"] == 0.002
            @test all(k -> haskey(declared,k),("cpu","julia","threads","blas_threads","model_sha256"))
            @test haskey(declared,"load_average") == !Sys.iswindows()
            # An earlier run is never overwritten.
            @test_throws ArgumentError quiet(() -> DT.main([joinpath(dir,"model.toml"),"0.002","0.001","0.4",out]))
        end
        # Nothing finishes within a nanosecond, so every tick is a miss.
        s = quiet(() -> DT.main([joinpath(dir,"model.toml"),"0.002","1e-9","0.1",joinpath(dir,"strict")]))
        @test s["misses"] == s["longest_streak"] == s["ticks"] == 50
        @test !s["within_budget"]
        # The shortest run that is allowed.
        @test quiet(() -> DT.main([joinpath(dir,"model.toml"),"0.002","0.001","0.04",joinpath(dir,"short")]))["ticks"] == 20
        for bad in (["0","0.001","1"],["0.002","-1","1"],["0.002","0.001","0.001"],["0.002","0.001","0.038"])
            @test_throws ArgumentError quiet(() -> DT.main([joinpath(dir,"model.toml"),bad...,joinpath(dir,"bad")]))
            @test !isdir(joinpath(dir,"bad"))
        end
    end
end
end
