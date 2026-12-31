using NonlinearIdentification, Test
import StatsAPI, StatsBase

# StatsBase, Distributions, GLM and others export the same names. They must mean the same functions.
@testset "Use beside the statistics packages" begin
    both = Module()
    Core.eval(both, :(using StatsBase, NonlinearIdentification))
    for name in (:fit, :predict, :coef, :coefnames, :stderror, :vcov)
        @test Core.eval(both, name) === getfield(StatsAPI, name) === getfield(NonlinearIdentification, name)
    end
    d = Experiment([0.0, 1.0, 2.5, 1.25], [1.0, 2.0, 0.0, 1.0], 0.1)
    m = Core.eval(both, :(m = fit(NARX([Y(1), U(1)]), $d)))
    @test coef(m) ≈ [0.5, 1.0] && coefnames(m) == ["y1[k-1]", "u1[k-1]"]
    @test Core.eval(both, :(predict(m, $d))) isa Prediction
    # The other package keeps its methods.
    h = Core.eval(both, :(fit(Histogram, [1.0, 2.0, 2.5]; nbins=2)))
    @test h isa StatsBase.Histogram
    # Only `standardize` differs. StatsBase uses it for matrices, and Julia asks which one is meant.
    differ = filter(n -> getfield(StatsBase, n) !== getfield(NonlinearIdentification, n), intersect(names(StatsBase), names(NonlinearIdentification)))
    @test differ == [:standardize]
end

@testset "Coefficients by name" begin
    d = Experiment([sin.(1:30)'; cos.(1:30)'], cos.(0.7 .* (1:30)), 0.1; ynames=["speed", "load"], unames="valve")
    two = fit(NARX([[Y(1), U(1)], [Y(1,2)]]), d)
    @test_throws "2 outputs" coef(two)
    one = Experiment(sin.(1:30), cos.(0.7 .* (1:30)), 0.1; ynames="speed", unames="valve")
    direct = fitdirect(NARX([Y(1), U(1)]), one; horizon=3)
    @test coefnames(direct) == ["speed[k-3]", "valve[k-3]"] && length(coef(direct)) == 2
    u = ols_uncertainty(NARX([Y(1), U(1)]), one)
    @test coefnames(u) == ["speed[k-1]", "valve[k-1]"] && coef(u) == u.coefficients && stderror(u) == u.stderr && vcov(u) == u.covariance
    @test_throws "no standard errors" stderror(design_report(NARX([Y(1)]), one))
    @test_throws "no fitted model" predict(design_report(NARX([Y(1)]), one), one)
end
