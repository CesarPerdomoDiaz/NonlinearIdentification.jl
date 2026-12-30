using NonlinearIdentification, Test
include(joinpath(@__DIR__, "..", "examples", "delay_study.jl"))
include(joinpath(@__DIR__, "..", "examples", "forecast_information.jl"))
include(joinpath(@__DIR__, "..", "examples", "delay_noise.jl"))

@testset "Delay study" begin
    r = redirect_stdout(DelayStudy.study, devnull)
    @test r.cv.best == 4 && r.cv.ties == [4] && r.cv.warmup == 6
    @test [h.loss for h in r.cv.history] ≈
          [0.128969, 0.602059, 0.570195, 0.011701, 0.552652, 0.610522, 0.596496] atol=1e-6
    c = Dict(string(t) => v for (t, v) in zip(r.winner.equations[1].terms, r.winner.equations[1].coefficients))
    @test c["u1[k-3] * y1[k-1]"] ≈ 0.32 atol=1e-3
    free = filter(x -> x.evaluation === :simulation, r.rows)
    @test all(x -> x.n == free[1].n && x.first_target == 11, r.rows)
    @test free[2].rmse < 0.15free[1].rmse
    @test all(x -> abs(x) < 0.2, skipmissing(r.residuals.acf[2:4]))
    @test r.flat.ties == 1:7   # a constant command cannot even separate the linear model
end

@testset "Delay study with a noisy sensor" begin
    # Two repeats of three cases of the table in the manual.
    plain, noisy = DelayNoise.SEARCHES[1][2], DelayNoise.SEARCHES[4][2]
    for (name, case) in DelayNoise.CASES[[3, 5, 6]], seed in 301:302
        trials = DelayNoise.records(seed; case...)
        @test DelayNoise.search(trials, noisy...).delay == DelayNoise.DELAY
        haskey(case, :load) || @test DelayNoise.search(trials, plain...).delay != DelayNoise.DELAY
    end
    # A small lag of the valve or the sensor counts as delay, as the manual says.
    for (name, case) in DelayNoise.CASES[7:8]
        @test DelayNoise.search(DelayNoise.records(301; case...), noisy...).delay in 6:7
    end
end

@testset "Forecast information study" begin
    r = redirect_stdout(ForecastInformation.study, devnull)
    replay = [x.rmse for x in r.rows if x.mode === :replay]
    held = [x.rmse for x in r.rows if x.mode === :forecast]
    @test allequal(x.n for x in r.rows) && first(r.rows).n == 249
    @test replay[1] == held[1]               # no future input is needed one step ahead
    @test all(x -> 0.08 < x < 0.14, replay) && all(>(0.7), held[2:end])
    # Changing measurements after an origin cannot change its forecast.
    o = 40
    later = deepcopy(r.test)
    later.u[1, o+1:end] .+= 10
    later.y[1, o+1:end] .-= 50
    at(d, h; kw...) = predict(r.model, d; horizon=h, kw...).values[1, o+h]
    for h in 2:10
        kw = (; plan=r.plan)
        @test at(later, h; kw...) === at(r.test, h; kw...)
        @test at(later, h) != at(r.test, h)
    end
end
