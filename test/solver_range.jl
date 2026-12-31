using NonlinearIdentification, LinearAlgebra, Random, Test

@testset "Physical rank and parameters at extreme scales" begin
    s = NARX([U(1)])
    fitone(a, b, alg) = only(fit(s, Experiment(fill(b, 9), fill(a, 9), 1.0), alg).equations)
    # A finite one-column design can have a non-representable 2-norm.
    for method in (:qr, :svd, :auto)
        alg = LeastSquares(; method)
        for (x, y) in (
                (1.0e308, 1.0), (1.0, 1.0e308), (1.0e308, 1.0e308),
                (1.0e-320, 1.0e-320), (1.0e-200, 1.0e-210),
                (2.0f38, 1.0f0), (1.0f0, 2.0f38), (1.0f-42, 1.0f-42),
            )
            T = typeof(x)
            eq = fitone(x, y, alg)
            @test (eq.rank, eq.stop, eq.condition) == (1, :fixed, 1.0)
            reference = T(BigFloat(y) / BigFloat(x))
            @test only(eq.coefficients) ≈ reference rtol = 32eps(T)
            @test only(eq.coefficients) * x ≈ y rtol = 32eps(T) atol = nextfloat(zero(T))
        end
        # Proportional columns imply a minimum-norm split in the original
        # coordinates. Per-column rescaling would break the ratio below.
        for a in (1.0e308, 1.0e-310, 1.0e-200, 1.0)
            d = Experiment(fill(a, 9), repeat([a, a / 2], 1, 9), 1.0)
            eq = only(fit(NARX([U(1), U(1, 2)]), d, alg).equations)
            @test eq.rank == 1 && eq.stop === :rank_deficient
            @test eq.coefficients ≈ [0.8, 0.4] rtol = 2.0e-13
        end
        for (a, b) in ((1.0e200, 1.0e-200), (1.0f30, 1.0f-30))
            err = try
                fitone(a, b, alg)
            catch ex
                ex
            end
            @test err isa EstimationError && err.reason === :underflow
        end
    end

    # Eight identical physical rows. The ridge penalty must be measured
    # in the original coordinates and its rows scaled with the design.
    for (a, b, λ) in (
            (1.0e-155, 2.0e-155, 8.0e-310), (1.0e155, 2.0e155, 1.0e307),
            (1.0, 1.0e308, 8.0), (1.0f-22, 2.0f-22, 8.0e-44),
        )
        T = typeof(a)
        ref = T(8BigFloat(a) * BigFloat(b) / (8BigFloat(a)^2 + BigFloat(λ)))
        for method in (:qr, :svd, :auto)
            eq = fitone(a, b, LeastSquares(; method, ridge = λ))
            @test only(eq.coefficients) ≈ ref rtol = 64eps(T)
        end
    end
    @test_throws ArgumentError LeastSquares(ridge = big"1e-500")
    @test_throws ArgumentError LeastSquares(ridge = big"1e500")
    @test_throws EstimationError fitone(1.0f0, 1.0f0, LeastSquares(ridge = 1.0e-200))
    @test_throws EstimationError fitone(1.0f0, 1.0f0, LeastSquares(ridge = 1.0e200))

    for alg in (FROLS(), FROLS(forced = [1]))
        q = fitone(1.0e308, 1.0, alg)
        @test q.selected == [1] && q.rank == 1
        @test only(q.coefficients) * 1.0e308 ≈ 1.0 rtol = 32eps()
        err = try
            fitone(1.0, 1.0e-200, alg)
        catch ex
            ex
        end
        @test err isa EstimationError && err.reason === :underflow
    end
end

@testset "Do not alter small observations or let ridge hide the intercept" begin
    s = NARX([U(0)]; contemporaneous = [1])
    for (T, h, l, ridge) in ((Float64, 1000, 600, 1.0e40), (Float32, 120, 80, 1.0e22))
        huge = ldexp(one(T), h)
        tiny = ldexp(one(T), -l)
        large = ldexp(one(T), l)
        for method in (:qr, :svd, :auto)
            # Even a shift that leaves a nonzero subnormal can round it.
            for x in (tiny, ldexp(T(3), h + (T === Float64 ? -1075 : -150)))
                d = Experiment([x, huge], [x, zero(T)], 1.0)
                err = try
                    fit(s, d, LeastSquares(; method))
                catch ex
                    ex
                end
                @test err isa EstimationError && err.reason === :underflow
            end
            d = Experiment([zero(T), huge], [large, tiny], 1.0)
            err = try
                fit(s, d, LeastSquares(; method))
            catch ex
                ex
            end
            @test err isa EstimationError && err.reason === :underflow

            # Orthogonal, equal-norm regressors. Compare against the exact
            # two-dimensional penalized optimum in physical units.
            u = repeat(T[-1, 1], 4)
            d = Experiment(T(3) .+ T(2) .* u, u, 1.0)
            for intercept in (false, true)
                alg = LeastSquares(; method, ridge, penalize_intercept = intercept)
                model = fit(NARX([constant(), U(0)]; contemporaneous = [1]), d, alg)
                e = only(model.equations)
                @test e.rank == 2 && e.stop === :ridge
                @test e.coefficients[1] ≈ (intercept ? T(24 / (8 + BigFloat(ridge))) : T(3)) rtol = 32eps(T)
                @test e.coefficients[2] ≈ T(16 / (8 + BigFloat(ridge))) rtol = 32eps(T)
            end
            d = Experiment([large], [tiny], 1.0)
            e = only(fit(s, d, LeastSquares(; method, ridge = 1.0)).equations)
            @test only(e.coefficients) ≈ one(T) rtol = 32eps(T)
        end
    end

    # A penalty on no columns must have no numerical effect.
    for ridge in (1.0e-200, 1.0e100)
        e = only(
            fit(
                NARX([constant()]), Experiment(ones(Float32, 8), 1.0),
                LeastSquares(; ridge)
            ).equations
        )
        @test only(e.coefficients) ≈ 1.0f0
    end
    # Each correlation exceeds floatmax(Float32). Only column two fits.
    x = Float32[1 1 1 0; 1 1 1 1]
    d = Experiment(fill(0.75f0 * floatmax(Float32), 4), x, 1.0)
    m = fit(NARX([U(0), U(0, 2)]; contemporaneous = [1, 2]), d, FROLS(max_terms = 1))
    @test only(m.equations).selected == [2]
    @test only(only(m.equations).path).err ≈ 1.0 rtol = 32eps(Float32)
end

@testset "Gains in very different units" begin
    # An SVD rounds the short columns by the size of the long ones, unless it is scaled first.
    for method in (:qr, :svd), blockrows in (0, 32), seed in 1:20
        rng = Xoshiro(seed)
        units, X = exp10.(range(0, -7, length = 5)), randn(rng, 100, 5)
        X[:, 2] .= X[:, 1] .+ 0.01X[:, 2]
        X .*= units'
        y = X * (randn(rng, 5) ./ units) .+ randn(rng, 100)
        d = Experiment(y, permutedims(X), 1.0)
        spec = NARX([U(0, j) for j in 1:5]; contemporaneous = 1:5)
        gains = only(fit(spec, d, LeastSquares(; method); blockrows).equations).coefficients
        reference = Float64.(qr(BigFloat.(X)) \ BigFloat.(y))
        @test gains .* units ≈ reference .* units rtol = 1.0e-11
    end
    # A gain outside the range of the precision is an error, not Inf.
    for method in (:qr, :svd)
        err = try
            fit(NARX([U(0, 1)]; contemporaneous = 1), Experiment(fill(1.0e200, 9), fill(1.0e-200, 9), 1.0), LeastSquares(; method)); nothing
        catch e
            e
        end
        @test err isa EstimationError && err.reason === :overflow
    end
end
