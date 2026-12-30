# Explicit experimental integration checks. No external files or final cycles.
using Test, LinearAlgebra, NonlinearIdentification
include("run.jl")
const K = KiteStudy
BLAS.set_num_threads(1)

@testset "Conditional replay, no final data" begin
    es = K.development()
    ds = K.trial.(es)
    @test length(ds) == 55
    @test sum(length(d)-10 for d in ds[1:40]) == 36_971
    @test sum(length(d)-10 for d in ds[41:55]) == 12_971
    @test K.wrapped(-2pi+0.12) ≈ 0.12
    @test K.geometry(0.0,1.0,0.0,90.0,0.0) ≈ 0.0 atol=1e-12
    @test K.geometry(0.0,1.0,0.0,0.0,-90.0) ≈ pi/2
    @test_throws ErrorException K.nextcycles("missing",65:66)
    @test_throws ErrorException K.nextcycles("missing",66:87)
    for e in es
        d = K.trial(e)
        @test maximum(abs.(K.wrapped.(e.h[10] .+ 0.1 .* cumsum(d.y[1,11:end]) .- e.h[11:end]))) < 1e-10
    end
    train,dev = ds[1:40],ds[41:55]
    models, attempts = K.fitreferences(train)
    @test length(attempts) == 43
    @test all(models[name].delay==1 for name in K.REFERENCES[1:4])
    mktempdir() do out
        results = K.evaluate(models,es[41:55],out,(16.0,20.0))
        @test length(results) == 7*15*5
        @test !any(r->r.failed, results)
        @test K.checkpilot(models,train,dev,results) <= 1e-8
        K.summarize(results,out)
        K.archive(models,out)
        @test isfile(joinpath(out,"per_cycle.svg"))
        @test isfile(joinpath(out,"heading_rate.svg"))
        @test length(readlines(joinpath(out,"predictions","selected_nfir.csv"))) == 12972
        mktempdir() do fake
            @test_throws Exception K.freeze(fake,out)
        end
    end
end

include("direct.jl")
@testset "One-second forecasts on development cycles" begin
    mktempdir() do dir
        out = joinpath(dir,"direct")
        study = DirectKite.study(; output=out)
        @test study.result.chosen === :dense
        @test study.report.rank == study.report.nterms == 42
        @test study.report.nrows == 36_211
        @test length(study.rows) == 45
        for (name,expected) in zip(("law","sparse","dense"),(0.419729265,0.220602169,0.205955190))
            rows = filter(r -> r.model == name,study.rows)
            @test all(r -> r.mode === :forecast && r.status === :ok,rows)
            @test sum(r.n for r in rows) == 12_686
            @test sum(r.rmse for r in rows)/15 ≈ expected atol=1e-8
        end
        @test countlines(joinpath(out,"predictions.csv")) == 12_687
        restored = load_model(joinpath(out,"selected.toml");
                              registry=Dict(:steercurve => DirectKite.steercurve))
        @test restored isa DirectModel && restored.horizon == 10
        @test equation(restored) == equation(study.result.model)
    end
end
