using Test, LinearAlgebra, NonlinearIdentification
include("support/feedback.jl")

@testset "Instrumental variables under feedback" begin
    study = FeedbackStudy
    ds = [study.trial(i; n = 460 + i) for i in 1:3]
    b(m) = only(m.equations).coefficients
    for weighting in (:rows, :records)
        result = fitiv(study.SPEC, ds; instruments = study.IV, weighting)
        design = designmatrix(study.SPEC, ds; weighting)
        Z = designmatrix(NARX(study.IV; warmup = 4), ds; weighting).X
        X, y = design.X, design.y
        predicted_X = Z * (Z \ X)
        @test b(result.model) ≈ predicted_X \ y atol = 2.0e-12
        compressed = fitiv(study.SPEC, ds; instruments = study.IV, weighting, blockrows = 23)
        @test b(result.model) ≈ b(compressed.model) atol = 2.0e-12
        @test result.canonical_cosines ≈ compressed.canonical_cosines atol = 2.0e-12
        @test 0 < result.strength <= 1
        @test result.instrument_rank == 6
        @test result.nrows == length(y)
        @test all(r -> r.status === :ok, scorecard(result.model, ds))
        @test_throws EstimationError fitiv(study.SPEC, ds; instruments = study.IV, min_strength = 1.0)
    end
    clean = study.trial(4; noise = 0.0)
    @test b(fitiv(study.SPEC, clean; instruments = study.IV).model) ≈ study.TRUTH atol = 1.0e-12
    scaled = deepcopy(ds)
    for d in scaled
        d.u[2, :] .*= 1.0e-35
    end
    @test b(fitiv(study.SPEC, scaled; instruments = study.IV).model) ≈
        b(fitiv(study.SPEC, ds; instruments = study.IV).model) atol = 1.0e-11
    @test_throws EstimationError fitiv(study.SPEC, study.trial(2; amplitude = 0.0); instruments = study.IV)
    @test_throws ArgumentError fitiv(study.SPEC, ds; instruments = [U(1)])
    @test_throws ArgumentError fitiv(study.SPEC, ds; instruments = [U(1), Y(2), constant()])
    @test_throws ArgumentError fitiv(study.SPEC, ds; instruments = study.IV, max_bytes = 1)
    @test_throws ArgumentError fitiv(study.SPEC, ds; instruments = study.IV, rtol = NaN)
    r = study.study(; runs = 12)
    @test r.iv_wins >= 10 && r.median_iv < 0.4r.median_ols
end
