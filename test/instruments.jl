using Test, LinearAlgebra, NonlinearIdentification, Random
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

# The smallest F of a first stage over all combinations of the regressors (Cragg and Donald), calculated from its definition.
@testset "Weak instruments" begin
    rng = Xoshiro(5524001)
    n, q = 400, 3
    Z = randn(rng, n, q)
    Q = Matrix(qr(Z).Q)
    P = Q * Q'
    for p in 1:2, gain in (0.02, 1.0)
        X = gain .* Z[:, 1:p] .+ randn(rng, n, p)
        y = X * ones(p) + randn(rng, n)
        explained, rest = X' * P * X ./ q, X' * (I - P) * X ./ (n - q)
        F = minimum(eigvals(Symmetric(explained), Symmetric(rest)))
        d = Experiment([0.0; y], permutedims([X Z; zeros(1, p + q)]), 1.0)
        r = fitiv(NARX([U(1, j) for j in 1:p]), d; instruments = [U(1, p + j) for j in 1:q])
        @test r.first_stage_F ≈ F rtol = 1.0e-8
        @test (:weak_instruments in r.warnings) == (F < 10) == (gain < 0.1)
    end
end
