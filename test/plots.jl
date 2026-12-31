# Check the optional plotting recipe without installing a plotting package.
using NonlinearIdentification, RecipesBase, Test
@testset "Plot recipe" begin
    @test !isnothing(Base.get_extension(NonlinearIdentification, :NonlinearIdentificationRecipesBaseExt))
    d = Experiment(
        [1.0 2.0 3.0 4.0; 4.0 3.0 2.0 1.0], [1.0, 0.0, 1.0, 0.0], 0.5; id = "a",
        ynames = [:pos, :vel], yunits = ["mm", ""]
    )
    m = Model(NARX([[Y(1, 1)], [Y(1, 2)]]), d, [[1.0], [1.0]])
    p = predict(m, d; horizon = 2)
    series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), p, d)
    @test length(series) == 4
    @test [s.plotattributes[:subplot] for s in series] == [1, 1, 2, 2]
    @test series[1].plotattributes[:yguide] == "pos (mm)" && series[3].plotattributes[:yguide] == "vel"
    @test series[2].plotattributes[:label] == "2 steps ahead"
    @test series[1].args == (d.timestamps, d.y[1, :])
    @test isequal(series[4].args[2], p.values[2, :]) && isnan(series[4].args[2][2])
    path = forecast(m, Experiment(d.y[:, 1:2], d.u[:, 1:2], 0.5; id = "a", ynames = [:pos, :vel], yunits = ["mm", ""]); horizon = 2)
    @test RecipesBase.apply_recipe(Dict{Symbol, Any}(), path, d)[2].plotattributes[:label] == "forecast"
    # Without the record it is the same curve.
    alone = RecipesBase.apply_recipe(Dict{Symbol, Any}(), p)
    @test length(alone) == 2 && all(isequal(alone[j].args, series[2j].args) for j in 1:2)
    @test alone[1].plotattributes[:label] == "2 steps ahead" && alone[1].plotattributes[:yguide] == "pos (mm)"
    other = Experiment(d.y, d.u, 0.5; id = "b", ynames = [:pos, :vel], yunits = ["mm", ""])
    @test_throws ArgumentError RecipesBase.apply_recipe(Dict{Symbol, Any}(), p, other)
end

@testset "Plot a record" begin
    d = Experiment([1.0 2.0 3.0; 4.0 3.0 2.0], [1.0, 0.0, 1.0], 0.5; ynames = [:pos, :vel], yunits = ["mm", ""], unames = :valve, uunits = "V")
    series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), d)
    @test [s.plotattributes[:yguide] for s in series] == ["pos (mm)", "vel", "valve (V)"]
    @test [s.args for s in series] == [(d.timestamps, d.y[1, :]), (d.timestamps, d.y[2, :]), (d.timestamps, d.u[1, :])]
    @test [s.plotattributes[:subplot] for s in series] == 1:3 && last(series).plotattributes[:xguide] == "Time (s)"
end

include("forecast_recipe.jl")
