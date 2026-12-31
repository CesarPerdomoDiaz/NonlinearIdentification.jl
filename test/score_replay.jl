module ScoreReplayTests
using Test, LinearAlgebra
using ..NonlinearIdentification

const pair = NARX([U(0), U(0, 2)]; contemporaneous = [1, 2])
const four = NARX([U(1), constant(), U(1, 2), U(1, 3)])
const Q = Rational{BigInt}

function coded(T, n, k, c, id; grouped = false)
    w(j) = T[iszero((grouped ? div(16i, n) : i) & j) ? 1 : -1 for i in 0:(n - 1)]
    x, z, t, r = w(1), w(2), w(4), w(8)
    y = T(0.25) .+ T(1.5) .* x .- T(0.75) .* z .+ T(0.125) .* t .+ T(2.0^-20) .* r
    v = T(c) .+ x .+ T(k) .* z
    return Experiment([zero(T);y], [permutedims([x v t]) ones(T, 3)], 1; id)
end

# Exact objective on the actual rounded row products. Use just the sixteen
# distinct rows of each record, with their known multiplicities.
function expected(ds, weighting, lambda)
    T = mapreduce(d -> eltype(d.y), promote_type, ds)
    H = zeros(Q, 4, 4)
    h = zeros(Q, 4)
    for (j, d) in enumerate(ds)
        n = length(d) - 1
        w = weighting === :records ? inv(sqrt(T(n))) : one(T)
        for t in 0:15
            i = 1 + (j == 1 ? div(n * t, 16) : t)
            a = Q.(w .* T[d.u[1, i], 1, d.u[2, i], d.u[3, i]])
            y = Q(w * T(d.y[1, i + 1]))
            H .+= (n ÷ 16) .* (a * a')
            h .+= ((n ÷ 16) * y) .* a
        end
    end
    return (H + Diagonal(Q[lambda, 0, lambda, lambda])) \ h
end

@testset "Float32 blocked score replay" begin
    @testset "Rational reference with unequal records and a free middle intercept" begin
        for (T, k, c, lambda) in (
                (Float32, 1.0, 0.0, 0.0), (Float32, 2.0^-10, 0.0, 0.0),
                (Float32, 1.0, 16.0, 0.0), (Float32, 1.0, 0.0, 0.125), (Float64, 1.0, 0.0, 0.0),
            )
            ds = [coded(Float32, 4096, k, c, "x"; grouped = true), coded(T, 752, k, c, "y")]
            for weighting in (:rows, :records)
                ref = expected(ds, weighting, lambda)
                for blockrows in (1, 127), method in (:auto, :qr)
                    m = fit(four, ds, LeastSquares(; method, ridge = lambda); weighting, blockrows)
                    e = only(m.equations)
                    @test e.rank == 4 && e.condition < inv(sqrt(eps(T)))
                    @test eltype(e.coefficients) === T
                    @test norm(Float64.(e.coefficients) - Float64.(ref), Inf) <=
                        (T === Float32 ? 2eps(T) : 1.0e-11) * max(1, norm(Float64.(ref), Inf))
                    # An independent last input, with no supplied response at horizon 1.
                    @test abs(forecast(m, first(ds); horizon = 1).values[1, end] - Float64(sum(ref))) <=
                        (T === Float32 ? 8eps(T) : 1.0e-11) * norm(Float64.(ref), 1)
                end
            end
        end
    end

    @testset "A small contrast after a large response" begin
        for n in (256, 16384), shift in (0, 35, 55)
            x = Float32[i > n - 16 ? 0 : 1 for i in 1:n]
            z = Float32[isodd(i) ? 1 : -1 for i in 1:n]
            # x'z = 0, z'z = n, z'y = 16, even at condition close to 1.
            y = ldexp.(x, shift) .+ z .* (1 .- x)
            d = Experiment(y, permutedims([x z]), 1.0)
            for blockrows in (1, 64)
                e = only(fit(pair, d; blockrows).equations)
                @test e.rank == 2 && e.condition < 1.04
                @test e.coefficients[1] == ldexp(1.0f0, shift)
                @test e.coefficients[2] ≈ Float32(16 / n) rtol = 2eps(Float32)
            end
        end
    end

    @testset "A rounded initial estimate can overwhelm a small correction" begin
        n = 4096
        x = Float32[i > n - 16 ? 0 : 1 for i in 1:n]
        for grouped in (false, true), k in (-5, -10)
            z = Float32[isodd(i) ? 1 : -1 for i in 1:n]
            if grouped
                z[1:(n - 16)] .= 1
                z[1:div(n - 16, 2)] .= -1
            end
            # x'z = 0 and z'y = 16. The exact slope on x+2^k*z is
            # 16/(n*2^k), independently of the size of the first slope.
            v = x .+ ldexp.(z, k)
            y = ldexp.(1.375f0 .* x, 55) .+ z .* (1 .- x)
            d = Experiment(y, permutedims([x v]), 1)
            e = only(fit(pair, d; blockrows = 23).equations)
            @test e.rank == 2 && e.condition < inv(sqrt(eps(Float32)))
            @test e.coefficients[2] ≈ ldexp(16 / n, -k) rtol = 8eps(Float32)
        end
    end

    @testset "Tiny component at ordinary operand exponents" begin
        n = 4096
        x = Float32[i > n - 16 ? 0 : 1 for i in 1:n]
        z = Float32[isodd(i) ? 1 : -1 for i in 1:n]
        z[1:(n - 16)] .= 1
        z[1:div(n - 16, 2)] .= -1
        v = x .+ ldexp.(z, -10)
        for lo in (-20, -55, -100)
            # The design and the dominant response both fit the ordinary
            # working range. Their norms alone cannot detect this contrast.
            y = ldexp.(prevfloat(2.0f0) .* x, 55) .+ ldexp.(z, lo) .* (1 .- x)
            d = Experiment(y, permutedims([x v]), 1)
            e = only(fit(pair, d; blockrows = 23).equations)
            @test e.rank == 2 && e.condition < inv(sqrt(eps(Float32)))
            @test e.coefficients[2] ≈ ldexp(4.0f0, lo) rtol = 8eps(Float32)
        end
    end

    @testset "Offset pole, 1024 free steps" begin
        n, h = 65536, 1024
        rho = 1 - 2.0^-10
        x = repeat(Float32[1, 1, -1, -1], n ÷ 4)
        z = circshift(x, -1)
        s = NARX([constant(), Y(1), U(1)])
        for c in (0.0f0, 32.0f0), b in (1, 64)
            d = Experiment([x;first(x)] .+ c, [z .- Float32(rho) .* x;0.0f0], 1)
            m = fit(s, d; blockrows = b)
            e = only(m.equations)
            @test e.rank == 3 && e.condition < inv(sqrt(eps(Float32)))
            @test e.coefficients[2] == Float32(rho)
            @test e.coefficients[3] == 1.0f0
            @test abs(e.coefficients[1] - c * (1 - rho)) <= eps(Float32)
            past = Experiment(fill(c + 1.0f0, 2), zeros(Float32, 2), 1; id = "future")
            plan = InputPlan(zeros(Float32, h + 2), 1; id = past.id, issued_at = -Inf)
            actual = forecast(m, past, plan; horizon = h).values[1, end]
            # Bound the accumulation of rounding at the physical output scale.
            @test abs(actual - c - rho^h) <= h * eps(c + 1.0f0)
        end
    end

    @testset "Callbacks, budget, weak replay and abrupt failure" begin
        n = 1024
        x = repeat(Float32[1, -1, 1, -1], n ÷ 4)
        z = repeat(Float32[1, 1, -1, -1], n ÷ 4)
        calls = Ref(0)
        pass(v) = (calls[] += 1; v)
        spec = NARX([basis(:count, pass, U(0)), U(0, 2)]; contemporaneous = [1, 2])
        b = 11
        budget = (b + 3) * 3 * sizeof(Float32)
        for (v, opt, passes, rank) in (
                (z, LeastSquares(), 2, 2), (z, LeastSquares(method = :svd), 2, 2),
                (z, LeastSquares(ridge = 1), 1, 2), (x, LeastSquares(), 2, 1),
                (x .+ ldexp.(z, -12), LeastSquares(), 3, 2),
            )
            d = Experiment(x .+ z, permutedims([x v]), 1)
            calls[] = 0
            @test_throws ArgumentError fit(spec, d, opt; blockrows = b, max_bytes = budget - 1)
            @test iszero(calls[])
            e = only(fit(spec, d, opt; blockrows = b, max_bytes = budget).equations)
            @test calls[] == passes * n
            @test e.rank == rank
        end
        d = Experiment(x .+ z, permutedims([x z]), 1)
        for stop in (n - 1, n + 1, 2n)
            calls[] = 0
            fail(v) = (calls[] += 1; calls[] == stop ? throw(DomainError(v)) : v)
            bad = NARX([basis(:fail, fail, U(0)), U(0, 2)]; contemporaneous = [1, 2])
            err = try
                fit(bad, d; blockrows = b)
            catch ex
                ex
            end
            @test err isa EstimationError && err.reason === :undefined_term
            @test calls[] == stop
        end
    end
end
end
