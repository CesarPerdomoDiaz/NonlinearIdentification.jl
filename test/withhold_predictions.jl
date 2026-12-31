module WithheldAssessmentTests
using NonlinearIdentification, Test

@testset "Withhold assessment after a retained numerical stop" begin
    function drive(id, x)
        u = Float32[1 0 0 0; 1 x 0 0]
        Experiment(Float32[0, 10, 1, 0], u, 1.0; id)
    end
    selector = FROLS(forced = [1], max_terms = 2)
    problem = (gain = (NARX([U(1, 1), U(1, 2)]), selector),)
    study(ds; kwargs...) = assess_direct(
        problem, ds; holdout = "held",
        horizon = 1, preprocess = :none, kwargs...
    )

    # Only the first training fold is problematic. The pooled fit is clean.
    ds = [drive("near", 3eps(Float32)), drive("excited", 1), drive("held", 2)]
    ordinary = study(ds)
    @test ordinary.status === :scored
    result = study(ds; numerical_stop = :withhold)
    @test result.status === :numerical_stop && isnothing(result.scores)
    @test only(result.comparison.summary).numerical_failure_folds == 1
    @test isempty(result.comparison.refit_warnings)
    @test !isnothing(result.comparison.model)
    @test_throws ArgumentError study(ds; numerical_stop = :ignore)
    @test study(ds; numerical_stop = :withhold, max_loss = 0).status === :not_selected

    # Conversely a pooled design may stop even with clean folds.
    function gain(id, g, sign)
        u = Float32[1 0 0 0; (1.0f0 + sign * 3eps(Float32)) 0 0 0]
        Experiment(Float32[0, g, 0, 0], u, 1.0; id)
    end
    pooled = [gain("left", 10, 1), gain("right", 20, -1), drive("held", 2)]
    retained = study(pooled; numerical_stop = :withhold)
    @test retained.status === :numerical_stop && isnothing(retained.scores)
    @test only(retained.comparison.summary).numerical_failure_folds == 0
    @test retained.comparison.refit_warnings == [:numerical_failure, :rank_ambiguous]
    clean = [drive("one", 1), drive("two", 2), drive("held", 3)]
    @test study(clean; numerical_stop = :withhold).status === :scored
end
end
