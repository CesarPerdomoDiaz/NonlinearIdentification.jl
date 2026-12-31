using Test, NonlinearIdentification

@testset "Grouped refit and portable model boundary" begin
    z = repeat(collect(-2.0:2.0), 4)
    u = vcat(z, z, 2 .* z)
    y = 3 .+ 2 .* vcat(circshift(z, 1), circshift(z, 1), 2 .* circshift(z, 1))
    y[1:20] .+= 5
    y[9] = NaN
    runs = repeat(["private-A", "private-B", "private-C"]; inner = 20)
    audit = split_gaps(y, u, 0.1; runs, id = "private-log", yunits = "V", uunits = "A")
    spec = (line = NARX([constant(), U(1)]),)
    evaluate(a) = assess_direct(spec, a; holdout = "private-A", horizon = 1)
    result = evaluate(audit)
    @test result.status === :scored
    @test audit.ranges == [1:8, 10:20, 21:40, 41:60]
    @test [p.held_out for p in result.partition] == [true, true, false, false]
    @test [r.n for r in result.scores] == [7, 10]
    @test all(r -> r.unit == "V" && isapprox(r.rmse, 5.0), result.scores)
    changed = deepcopy(audit)
    changed.records[1].y .+= 10
    other = evaluate(changed)
    @test [r.rmse for r in other.scores] ≈ [15.0, 5.0]
    @test other.partition == result.partition
    mktempdir() do dir
        file = joinpath(dir, "fit.toml")
        save_model(file, result.comparison.model)
        content = read(file, String)
        @test !occursin("private-", content)
        model = load_model(file)
        @test only(model.scaling.ycenter) ≈ 3.0
        @test only(model.scaling.yscale) ≈ sqrt(20.0)
        @test abs(only(model.scaling.ucenter)) < 1.0e-12
        @test only(model.scaling.uscale) ≈ sqrt(5.0)
        @test isequal(scorecard(:line => model, audit.records[1:2]), result.scores)
        save_model(file, other.comparison.model)
        @test read(file, String) == content
    end
    for id in (missing, " ", 1.5)
        @test_throws ArgumentError split_gaps(y, u, 0.1; runs, id)
        @test_throws ArgumentError split_gaps([NaN], nothing, 1.0; id)
    end
    for id in (" rig ", :rig, "rig")
        @test only(split_gaps(z, nothing, 1.0; id).records).id == "rig[1-20]"
    end
end
