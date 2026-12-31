module DenseRidge32Tests
using Test, LinearAlgebra
using ..NonlinearIdentification

const Q = Rational{BigInt}

@testset "Dense Float32 ridge correction" begin
    @testset "Physical coefficients and 1024 free steps" begin
        n, h = 65536, 1024
        rho = 1 - 2.0^-10
        x = repeat(Float32[1, 1, -1, -1], n ÷ 4)
        z = circshift(x, -1)
        s = NARX([constant(), Y(1), U(1)])
        for (c, lambda, method, b) in (
                (0.0f0, 1.0, :auto, 0), (32.0f0, 1.0, :qr, 0),
                (44.0f0, 0.017, :auto, n - 3), (1.0f0, 1.0, :qr, n),
            )
            d = Experiment([x;first(x)] .+ c, [z .- Float32(rho) .* x;0.0f0], 1)
            budget = n * 4 * sizeof(Float32)
            ls = LeastSquares(; ridge = lambda, method)
            @test_throws ArgumentError fit(s, d, ls; blockrows = b, max_bytes = budget - 1)
            m = fit(s, d, ls; blockrows = b, max_bytes = budget)
            e = only(m.equations)
            @test e.rank == 3 && e.stop === :ridge && e.condition < inv(sqrt(eps(Float32)))
            @test eltype(e.coefficients) === Float32
            # x,z orthogonal and centered. Eliminate the free intercept.
            q = Q(lambda) / n
            den = (1 + q) * (1 + Q(rho)^2 + q) - Q(rho)^2
            pole = Q(rho) / den
            @test e.coefficients[2:3] == Float32.([pole, (1 + q) / den])
            # Below a tenth of a rounding of the signals. The order of a sum over 65,536 rows depends on the processor.
            @test abs(e.coefficients[1] - Float32(Q(c) * (1 - pole))) <= 1.0e-8
            past = Experiment(fill(c + 1.0f0, 2), zeros(Float32, 2), 1; id = "held")
            plan = InputPlan(zeros(Float32, h + 2), 1; id = past.id, issued_at = -Inf)
            actual = forecast(m, past, plan; horizon = h).values[1, end]
            truth = Float64(c) + Float64(pole)^h
            if iszero(c)
                @test abs(actual - truth) < 1.0e-5
            else
                # Separate accumulation at a large offset from fit error.
                @test abs(actual - truth) <= h * eps(c + 1.0f0)
            end
        end
    end

    @testset "Unequal records, pivot order, both intercept policies" begin
        s = NARX([U(0), constant(), U(0, 2)]; contemporaneous = [1, 2])
        for (k, c) in ((-10, 0), (0, 17), (-2, 3)), weighting in (:records, :rows)
            H = zeros(Q, 3, 3)
            h = zeros(Q, 3)
            data = map((1552, 784)) do n
                x = Float32[1, -1, 1, -1]
                z = Float32[1, 1, -1, -1]
                t = Float32(c) .+ x .+ ldexp.(z, k)
                y = 0.25f0 .+ 1.75f0 .* x .- z .+ 0.125f0 .* x .* z
                w = weighting === :rows ? 1.0f0 : inv(sqrt(Float32(n)))
                # Literal Float32 row products, then an exact reference
                # using the four distinct rows and their multiplicities.
                B = Q.(w .* [x ones(Float32, 4) t])
                H .+= (n ÷ 4) .* (B' * B)
                h .+= (n ÷ 4) .* (B' * Q.(w .* y))
                Experiment(repeat(y, n ÷ 4), repeat(permutedims([x t]), 1, n ÷ 4), 1; id = string(n))
            end
            for lambda in (2.0^-22, 0.037, 7.3), penalize in (false, true)
                ref = (H + Diagonal(Q[lambda, penalize ? lambda : 0, lambda])) \ h
                ls = LeastSquares(; ridge = lambda, penalize_intercept = penalize)
                e = only(fit(s, collect(data), ls; weighting).equations)
                @test e.rank == 3 && e.stop === :ridge
                @test all(isapprox.(e.coefficients, Float64.(ref); rtol = 8eps(Float32), atol = eps(Float32)))
            end
        end
    end

    @testset "Tiny and partial panels, odd and even augmented lengths" begin
        s = NARX([U(0)]; contemporaneous = [1])
        for n in (3, 4, 5, 7, 253, 511, 512, 513, 2046, 2047, 2048, 2049, 2050)
            x = Float32[isodd(i) ? 1 : -1 for i in 1:n]
            y = 0.125f0 .+ 0.75f0 .* x
            d = Experiment(y, x, 1)
            for lambda in (0.03, 17.0)
                e = only(fit(s, d, LeastSquares(ridge = lambda)).equations)
                truth = (Q(3 // 4) * n + Q(1 // 8) * isodd(n)) / (n + Q(lambda))
                @test only(e.coefficients) == Float32(truth)
            end
        end
    end
    @testset "Original row callbacks are evaluated once" begin
        calls = Ref(0)
        f(x) = (calls[] += 1; x)
        s = NARX([basis(:identity, f, U(0))]; contemporaneous = [1])
        x = repeat(Float32[1, -1], 1024)
        d = Experiment(x, x, 1)
        e = only(fit(s, d, LeastSquares(ridge = 0.075)).equations)
        @test only(e.coefficients) == Float32(length(x) / (length(x) + 0.075))
        @test calls[] == length(x)
    end
end
end
