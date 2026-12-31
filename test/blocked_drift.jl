module BlockedDriftTests
using Test, LinearAlgebra, Random
using ..NonlinearIdentification

# The four sign patterns are exactly orthogonal, all data are dyadic.
# y[1] is warm-up. The last observed input can be used to call forecast
# without exposing a single target value to the fitted model.
function signals(T, n; noise = 2.0^-20, grouped = true, k = 1.0, offset = 0.0, id = "a")
    @assert n % 16 == 0
    w(j) = T[iszero((grouped ? div(16i, n) : i) & j) ? 1 : -1 for i in 0:(n - 1)]
    x, z, t, r = w(1), w(2), w(4), w(8)
    y = T(0.25) .+ T(1.5) .* x .- T(0.75) .* z .+ T(0.125) .* t .+ T(noise) .* r
    u = [x T(offset) .+ T(k) .* z t]
    return Experiment([zero(T);y], [permutedims(u) ones(T, 3)], 1; id)
end

# The intercept here is free, even when it is the second coefficient.
function expected(mass, λ, k = 1, offset = 0)
    Q = Rational{BigInt}
    w = Q(λ) / mass
    b = -Q(3 // 4) * Q(k) / (Q(k)^2 + w)
    return [Q(3 // 2) / (1 + w), Q(1 // 4) - Q(offset) * b, b, Q(1 // 8) / (1 + w)]
end

@testset "Repeated compression in single precision" begin
    n = 2^15
    s = NARX([U(1), constant(), U(1, 2), U(1, 3)])
    for (noise, grouped) in ((1.0, true), (2.0^-20, false))
        d = signals(Float32, n; noise, grouped)
        for (b, λ, method) in (
                (1, 0.0, :auto), (1, 1.0, :qr), (8, n / 8, :svd), (4096, 1.0, :auto),
                (8, 2.0^44, :auto),
            )
            m = fit(s, d, LeastSquares(method = method, ridge = λ); blockrows = b)
            e = only(m.equations)
            target = expected(n, λ)
            @test e.rank == 4
            @test e.condition ≈ 1 atol = 8eps(Float32)
            @test eltype(e.coefficients) === Float32
            @test e.coefficients ≈ Float32.(target) rtol = 8eps(Float32)
            @test forecast(m, d; horizon = 1).values[1, end] ≈ Float64(sum(target)) atol = 12eps(Float32)
        end
    end
    for (k, c, λ) in ((1.0, 1000.0, 0.125), (2.0^20, 0.0, 0.125), (2.0^-12, 0.0, 2.0^-30))
        d = signals(Float32, 2^14; k, offset = c)
        for method in (:auto, :qr, :svd)
            m = fit(s, d, LeastSquares(; method, ridge = λ); blockrows = 7, weighting = :records)
            e = only(m.equations)
            @test e.rank == 4
            @test all(isapprox.(e.coefficients, Float32.(expected(1, λ, k, c)); rtol = 8eps(Float32)))
        end
    end
    # Unequal dyadic record lengths. The sum of record weights is two.
    x = signals(Float32, 4096; id = "x")
    y = signals(Float64, 1024; id = "y")
    for ds in ([x, y], [y, x])
        e = only(fit(s, ds, LeastSquares(ridge = 0.125); blockrows = 3, weighting = :records).equations)
        @test eltype(e.coefficients) === Float64
        @test e.coefficients ≈ Float64.(expected(2, 0.125)) rtol = 1.0e-11
    end
end

@testset "Rank ignores the size of a column and the design budget is unchanged" begin
    n = 4096
    p, b = 3, 5
    budget = sizeof(Float32) * p * (p + b)
    s = NARX([U(1), U(1, 2)])
    # A small second channel is still a second direction. Only k = 0 has rank
    # one. Until December 2026 the cutoff was relative to the largest channel.
    for (k, r) in ((0.0, 1), (eps(Float32), 2), (4eps(Float32), 2), (2.0^-60, 2))
        d = signals(Float32, n; k)
        for λ in (0.0, 1.0)
            opt = LeastSquares(ridge = λ)
            e = only(fit(s, d, opt; blockrows = b, max_bytes = budget).equations)
            @test e.rank == r
            @test isfinite(e.condition) == (r == 2)
            @test e.stop === (r == 1 ? :rank_deficient : λ > 0 ? :ridge : :fixed)
            @test_throws ArgumentError fit(s, d, opt; blockrows = b, max_bytes = budget - 1)
        end
    end
    # Distinct output units and dictionaries. Solve every equation in the
    # physical units of its own response.
    d = signals(Float32, n)
    ys = [ldexp.(d.y, 80);ldexp.(d.y, -100)]
    m = fit(
        NARX([[constant(), U(1), U(1, 2), U(1, 3)], [U(1, 3), U(1)]]),
        Experiment(ys, d.u, 1), LeastSquares(ridge = 1); blockrows = 3
    )
    target = Float32.(expected(n, 1))
    @test ldexp.(m.equations[1].coefficients, -80) ≈ target[[2, 1, 3, 4]] rtol = 8eps(Float32)
    @test ldexp.(m.equations[2].coefficients, 100) ≈ target[[4, 1]] rtol = 8eps(Float32)
end

@testset "A stable ridge pole under repeated compression" begin
    n, h = 65536, 1024
    ρ = 1 - 2.0^-10
    x = repeat(Float32[1, 1, -1, -1], n ÷ 4)
    z = circshift(x, -1)
    # x and z are orthogonal with squared norms n. For [x, z-ρx]
    # the normalized cross-product with z is [0,1].
    d = Experiment([x;first(x)], [z .- Float32(ρ) .* x;0.0f0], 1)
    m = fit(NARX([constant(), Y(1), U(1)]), d, LeastSquares(ridge = 1); blockrows = 1)
    δ = 1 / n
    pole = ρ / ((1 + δ) * (1 + ρ^2 + δ) - ρ^2)
    e = only(m.equations)
    @test e.condition < 3
    @test e.coefficients[2] ≈ pole atol = eps(Float32)
    @test abs(e.coefficients[2]) < 1
    past = Experiment(Float32[1, 1], zeros(Float32, 2), 1; id = "future")
    plan = InputPlan(zeros(Float32, h + 2), 1; id = past.id, issued_at = -Inf)
    @test forecast(m, past, plan; horizon = h).values[1, end] ≈ pole^h atol = 6.0e-5
end

@testset "Blocks in single precision with many lags of an input that rests" begin
    # Equal columns leave the rounding of a rounding, 1e-16 of it at each lag. After some twenty lags
    # that is below the smallest normal number, and rotations with it had changed the later gains.
    for seed in 1:3, level in (20.5, -0.37), lags in (24, 38)
        rng = Xoshiro(seed)
        n = 6000
        valve = level .* (1 .+ [k <= 3600 ? 0.0 : 0.2v for (k, v) in enumerate(repeat(randn(rng, 60); inner = 100))])
        flow = randn(rng, n)
        y = [k == 1 ? 0.0 : 1.5flow[k - 1] + 0.4valve[k - 1] / level + 0.1randn(rng) for k in 1:n]
        d = Experiment(Float32.(y), Float32.(permutedims([valve flow])), 1.0)
        spec = NARX([[U(l, 1) for l in 1:lags];[U(l, 2) for l in 1:lags]])
        m = designmatrix(spec, d)
        X, z = Float64.(m.X), Float64.(m.y)
        lengths = norm.(eachcol(X))
        for ridge in (0.0, 1.0e-3), weighting in (:rows, :records), blockrows in (100, 1000)
            w = weighting === :rows ? 1.0 : 1 / sqrt(length(z))
            b = [w .* X;Matrix(sqrt(ridge) * I, 2lags, 2lags)] \ [w .* z;zeros(2lags)]
            q = only(fit(spec, d, LeastSquares(; ridge); weighting, blockrows).equations)
            @test q.rank == 2lags && isempty(q.warnings)
            @test norm(lengths .* (q.coefficients - b)) <= 1.0e-4norm(lengths .* b)
        end
        pick(blockrows) = only(fit(spec, d, FROLS(max_terms = 5); blockrows).equations).selected
        @test pick(0) == pick(1000)
    end
end
end
