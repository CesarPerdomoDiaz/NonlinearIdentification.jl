module ScoreContrastTests
using Test, LinearAlgebra
using ..NonlinearIdentification

const pair = NARX([U(0), U(0, 2)]; contemporaneous = [1, 2])
@testset "Float32 score under cancellation" begin
    @testset "The residual can dwarf the fitted contrast" begin
        for n in (3072, 12288), k in (-10, 0), grouped in (false, true)
            m = n - 16
            x = Float32[i <= m for i in 1:n]
            z = Float32[isodd(i) ? 1 : -1 for i in 1:n]
            u = Float32[iszero((i - 1) & 2) ? 1 : -1 for i in 1:n]
            if grouped
                z[1:(m ÷ 2)] .= 1
                z[(1 + m ÷ 2):m] .= -1
            end
            # The leading m entries of u are orthogonal to x and z.
            # The last 16 rows carry the only component along z.
            v = x .+ ldexp.(z, k)
            y = ldexp.(x .* (1.5f0 .+ 0.125f0 .* u), 55) .+ z .* (1 .- x)
            d = Experiment(y, permutedims([x v]), 1)
            e = only(fit(pair, d; blockrows = 39).equations)
            @test e.rank == 2 && e.condition < inv(sqrt(eps(Float32)))
            @test e.coefficients[2] ≈ ldexp(16 / n, -k) rtol = 8eps(Float32)
        end
    end

    @testset "A tiny design entry carries the only signal" begin
        n = 3072
        m = n - 16
        x = Float32[i <= m for i in 1:n]
        z = Float32[isodd(i) ? 1 : -1 for i in 1:n]
        for (h, shift) in ((90, 0), (90, 55), (20, 55))
            v = x .+ z
            v[(m + 1):end] .= ldexp.(z[(m + 1):end], -h)
            y = ldexp.(1.5f0 .* x, shift) .+ z .* (1 .- x)
            d = Experiment(y, permutedims([x v]), 1)
            e = only(fit(pair, d; blockrows = 39).equations)
            @test e.rank == 2 && e.condition < 3
            @test e.coefficients[2] ≈ ldexp(16.0, -h) / (m + ldexp(16.0, -2h)) rtol = 8eps(Float32)
        end
    end
end
end
