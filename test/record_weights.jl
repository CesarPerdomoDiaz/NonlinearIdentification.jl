using NonlinearIdentification, Test, LinearAlgebra

@testset "Record weighting at the floating-point limits" begin
    scalar = NARX([U(0)]; contemporaneous = [1])
    pair = NARX([U(0), U(0, 2)]; contemporaneous = [1, 2])
    opts = (; weighting = :records)
    solve(s, d, o = LeastSquares(); kw...) = only(fit(s, d, o; opts..., kw...).equations)
    function reason(f)
        try
            f()
            :no_error
        catch err
            err isa EstimationError || rethrow()
            err.reason
        end
    end

    # In a record of constant-magnitude signed pairs the total contribution
    # to each product is the product of the amplitudes, whatever its length.
    function gain(data, lambda)
        setprecision(BigFloat, 256) do
            xy = xx = zero(BigFloat)
            for d in data
                x, y = BigFloat(d.u[1, 1]), BigFloat(d.y[1, 1])
                xy += x * y
                xx += x * x
            end
            xy / (xx + BigFloat(lambda))
        end
    end
    function signed(T, x, y, n, id)
        v = [isodd(k) ? one(T) : -one(T) for k in 1:n]
        Experiment(T(y) * v, T(x) * v, 1.0; id)
    end

    @testset "Immediate rejection of nonfinite inputs" begin
        x = repeat([1.0, -1.0], 512)
        for value in (NaN, Inf, -Inf), bad_y in (false, true), blockrows in (0, 16)
            d = Experiment(x, x, 1.0)
            (bad_y ? d.y : d.u)[1, 514] = value
            expected = bad_y ? :overflow : :undefined_term
            @test reason(() -> solve(scalar, d; blockrows)) == expected
            @test reason(() -> designmatrix(scalar, d; opts...)) == expected
            if bad_y
                @test design_report(scalar, d; blockrows).rank == 1
            else
                @test reason(() -> design_report(scalar, d; blockrows)) == expected
            end
        end
    end

    for T in (Float32, Float64)
        m = nextfloat(zero(T))
        M = floatmax(T)
        tol = 128eps(T)
        @testset "Literal weighted values and unsupported consumers ($T)" begin
            for a in (m, T(33) * m)
                d = signed(T, a, a, 1024, "raw")
                @test reason(() -> designmatrix(scalar, d; opts...)) == :underflow
                for blockrows in (0, 16)
                    @test reason(() -> solve(scalar, d, FROLS(max_terms = 1); blockrows)) == :underflow
                    lagged = NARX([U(1)])
                    @test reason(() -> fitiv(lagged, d; instruments = [U(1)], opts..., blockrows)) == :underflow
                end
            end
            d = signed(T, 32m, 32m, 1024, "exact")
            dm = designmatrix(scalar, d; opts...)
            @test all(==(m), abs.(dm.X))
            @test all(==(m), abs.(dm.y))
            for order in ((m, M), (M, m))
                x = [fill(v, 512) for v in order]
                d = Experiment(ones(T, 1024), vcat(x...), 1.0)
                for blockrows in (0, 16)
                    @test reason(() -> solve(scalar, d; blockrows)) == :underflow
                end
            end
        end

        @testset "Scalar $T including unequal record weights and ridge" begin
            for (ds, lambda) in (
                    ([signed(T, m, m, 1024, "min")], 0.0),
                    ([signed(T, 33m, 65m, 1024, "rounded")], 0.0),
                    ([signed(T, 32m, m, 1024, "response")], 0.0),
                    ([signed(T, m, 32m, 1024, "design")], 0.0),
                    ([signed(T, 32m, 64m, 1024, "exact"), signed(T, m, -5m, 64, "late")], 0.0),
                    ([signed(T, 7m, 19m, 63, "short"), signed(T, 5m, -3m, 1001, "long")], 0.0),
                    ([signed(T, m, one(T), 1024, "tiny")], Float64(m)),
                    ([signed(T, m, M, 1024, "opposite")], 1.0),
                    ([signed(T, m, M, 81, "huge"), signed(T, 3m, -M, 529, "large")], 1.0),
                    ([signed(T, M, prevfloat(M), 1024, "high")], 0.0),
                    ([signed(T, prevfloat(M), M, 64, "high"), signed(T, M, -M / 2, 256, "other")], 0.0),
                )
                expected = T(gain(ds, lambda))
                @test !iszero(expected) && isfinite(expected)
                for method in (:auto, :qr, :svd), blockrows in (0, 16, 257)
                    q = solve(scalar, ds, LeastSquares(; method, ridge = lambda); blockrows)
                    @test q.rank == 1 && q.condition == 1
                    # A sum over some 1,000 rows, in an order that depends on the processor.
                    @test only(q.coefficients) ≈ expected rtol = 4tol atol = 0
                end
            end
        end

        @testset "A later tiny row keeps the physical ridge penalty ($T)" begin
            n = 1024
            for idx in (1, 514, n)
                x = ones(T, n)
                x[idx] = m
                d = Experiment(x, x, 1.0)
                for blockrows in (0, 16, 256), lambda in (0.0, 0.25, 1.0)
                    q = solve(scalar, d, LeastSquares(ridge = lambda); blockrows)
                    total = BigFloat(n - 1) + BigFloat(m)^2
                    reference = T(total / (total + n * BigFloat(lambda)))
                    @test only(q.coefficients) ≈ reference rtol = tol atol = 0
                end
            end
        end

        @testset "Lift after several carry updates and part of a row ($T)" begin
            n = 1024
            x = fill(32m, n)
            z = [zeros(T, 512);repeat(T[m, -m], 256)]
            d = Experiment(x .+ 2z, permutedims([x z]), 1.0)
            for blockrows in (0, 1, 16, 127, 1021)
                budget = (blockrows == 0 ? n : min(n, blockrows + 3)) * 3 * sizeof(T)
                @test_throws ArgumentError solve(pair, d; blockrows, max_bytes = budget - 1)
                q = solve(pair, d; blockrows, max_bytes = budget)
                @test q.rank == 2
                @test q.coefficients ≈ [1.0, 2.0] rtol = tol
                @test q.condition ≈ 32sqrt(2.0) rtol = tol
            end
        end

        @testset "Physical rank around a weighted dyadic cutoff ($T)" begin
            # The two records isolate the sum and difference directions.
            # Singular values are sqrt(2)*a and sqrt(2)*m. The unequal
            # sample counts cancel only for the record-weighted objective.
            tie = ldexp(m, precision(T) - 2)
            for a in (2tie, tie / 2, tie / 4)
                x = fill(a, 1024)
                z = fill(m, 64)
                ds = [
                    Experiment(zeros(T, 1024), permutedims([x x]), 1.0; id = "sum"),
                    Experiment(z, permutedims([z -z]), 1.0; id = "difference"),
                ]
                truth = 1 + Int(BigFloat(m) > BigFloat(2eps(T)) * BigFloat(a))
                for blockrows in (0, 16, 256)
                    q = solve(pair, ds; blockrows)
                    @test q.rank == truth
                    if truth == 2
                        @test q.condition ≈ Float64(BigFloat(a) / BigFloat(m)) rtol = tol
                        @test q.coefficients ≈ [0.5, -0.5] rtol = tol
                    else
                        @test isinf(q.condition)
                        @test norm(q.coefficients, Inf) <= tol
                    end
                end
            end
        end
    end
end
