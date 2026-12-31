using NonlinearIdentification, LinearAlgebra, Random, Test

@testset "Distinguish a missing direction from small real changes in tall designs" begin
    # The intercept, x and z are mutually orthogonal with squared norm n.
    # For columns [x, x+δz], λ+λ-=δ² and λ++λ-=2+δ² after dividing
    # the Gram matrix by n. The singular ratio is |δ|/λ+, independent of n.
    # Use points on either side of, never directly on, the rounding boundary.
    s = NARX([constant(), U(0), U(0, 2)]; contemporaneous = [1, 2])
    for T in (Float32, Float64), n in (256, 16384, 65536)
        x = repeat(T[1, 1, -1, -1], n ÷ 4)
        z = repeat(T[1, -1, 1, -1], n ÷ 4)
        for k in (0, 3, 5, 7, 12)
            δ = k * eps(T)
            data = Experiment(x .+ z / 4, permutedims(hcat(x, x .+ δ .* z)), 1.0)
            high = BigFloat(δ)
            λ = (2 + high^2 + sqrt(4 + high^4)) / 2
            ratio = high / λ
            expected = ratio > 3eps(T) ? 3 : 2
            eq = only(fit(s, data).equations)
            @test eq.rank == expected
            @test all(isfinite, eq.coefficients)
            # Float32 records are promoted in the diagnostic but retain
            # their Float32 default cutoff.
            d = design_report(s, data)
            @test d.rank == expected
            actual = last(d.singular_values) / first(d.singular_values)
            @test abs(actual - Float64(ratio)) <= 0.1eps(T)
            if iszero(k)
                @test eq.coefficients ≈ [0.0, 0.5, 0.5] atol = 128eps(T)
                report = design_report(s, data; leverage = true, probe = data, probe_leverage = true)
                @test report.rank == 2 && all(p -> ismissing(p.leverage), report.probes)
                @test sum(p -> p.leverage, report.rows) ≈ 2.0 atol = 2.0e-10
                @test maximum(p -> p.relative_residual, report.probes) < 1.0e-10
            end
        end
    end
end

# LAPACK does not converge on this factor of an online fit, on Windows and Linux, with Julia
# 1.10 and 1.13. Fits must not end with its error.
@testset "A decomposition on which LAPACK stops" begin
    A = [
        64.60992541307402 101.19288512538799 1.8088361607770191e-12 1.6279525446993168e-12
        0.0 3.0203911022840113e-7 -3.926577393308247e-18 -3.4361586011054354e-18
        0.0 0.0 1.0925280567868768e-10 9.84991263762828e-11
        0.0 0.0 118.25757923892593 -2.490579630397778e-14
        0.0 0.0 0.0 112.18899029185437
        0.0 0.0 0.0 0.0
        0.0 0.0 0.0 0.0
    ]
    values = svdvals(A)
    function sound(F, B, k)
        @test F.S ≈ values rtol = 1.0e-12
        @test size(F.U) == (size(B, 1), k) && size(F.Vt, 2) == size(B, 2)
        @test F.U'F.U ≈ I && F.Vt * F.Vt' ≈ I
        @test F.U[:, 1:4] * Diagonal(F.S) * F.Vt[1:4, :] ≈ B atol = 1.0e-12
        @test F isa typeof(svd(ones(3, 2)))
    end
    sound(NonlinearIdentification._svd(A), A, 4)
    sound(NonlinearIdentification._svd(A; full = true), A, 7)
    sound(NonlinearIdentification._svd(transpose(A); full = true), transpose(A), 4)
    sound(NonlinearIdentification._svd!(() -> A, copy(A)), A, 4)
    # Also with the second way alone, for any shape and precision.
    for T in (Float64, Float32), (n, m) in ((9, 4), (4, 9), (5, 5), (3, 1)), full in (false, true)
        B = randn(Xoshiro(n + m), T, n, m)
        F, G = NonlinearIdentification._mirrored_svd(B; full), svd(B; full)
        k = length(G.S)
        @test F isa typeof(G) && size(F.U) == size(G.U) && size(F.Vt) == size(G.Vt)
        @test F.S ≈ G.S
        @test F.U[:, 1:k] * Diagonal(F.S) * F.Vt[1:k, :] ≈ B
        @test F.Vt * F.Vt' ≈ I
    end
    # The second step of a refined fit relies on a short column that stays accurate.
    x, z = randn(Xoshiro(41), 60), randn(Xoshiro(42), 60)
    for (T, gap) in ((Float64, 1.0e-8), (Float64, 1.0e-12), (Float32, 1.0e-4))
        X = T.([x x .+ gap .* z])
        B = NonlinearIdentification._rotate_design!(similar(X), X, svd(X).Vt)
        @test NonlinearIdentification._mirrored_svd(B).S[2] ≈ svd(B).S[2] rtol = 20eps(T)
    end
    # So does the small triangular factor of a fit in blocks. Zeros keep its short columns
    # accurate, and the reflection fills them. The rotation leaves the shortest one last.
    for seed in 1:20
        z = randn(Xoshiro(seed), 60, 4)
        B = Matrix(qr(Float32.(z .* [1 1 1 1.0f-5])).R)
        @test NonlinearIdentification._mirrored_svd(B).S[4] ≈ svd(Float64.(B)).S[4] rtol = 1.0e-6
    end
    # Other errors are not hidden.
    @test_throws ArgumentError NonlinearIdentification._svd([NaN 1.0; 0.0 1.0])
end

@testset "A near copy in a design with few rows" begin
    # LAPACK alone errs by up to 4 % of the gains here, against 1e-13 with two rows per term.
    for (n, p) in ((6, 4), (10, 6), (21, 12), (35, 20)), seed in 1:10
        rng = Xoshiro(seed)
        X = randn(rng, n, p)
        X[:, 2] = X[:, 1] + 1.0e-12 * randn(rng, n)
        y = X * randn(rng, p) + 0.1randn(rng, n)
        exact = setprecision(() -> Float64.((big.(X)'big.(X)) \ (big.(X)'big.(y))), BigFloat, 500)
        for method in (:auto, :svd)
            e = only(fit(NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p), Experiment(y, permutedims(X), 1.0), LeastSquares(; method)).equations)
            @test e.rank == p && norm(e.coefficients - exact) <= 1.0e-9norm(exact)
        end
    end
end

@testset "Small singular values without the rounding of the column lengths" begin
    # Two columns, or two rows, give a Gram matrix of size two with a closed formula. The division of the
    # regressors by the column lengths had moved the smaller value by 2 % of its size in the median.
    function smaller(X)
        B = BigFloat.(X)
        B ./= sqrt.(sum(abs2, B; dims = 1))
        G = size(X, 2) == 2 ? B'B : B * B'
        half = (G[1, 1] + G[2, 2]) / 2
        det = G[1, 1] * G[2, 2] - G[1, 2]^2
        sqrt(det / (half + sqrt(half^2 - det)))
    end
    for seed in 1:200, (n, p) in ((40, 2), (2, 3)), blockrows in (0, n ÷ 2)
        rng = Xoshiro(seed)
        X = randn(rng, n, p)
        near = 2p * eps() * exp2(2rand(rng) - 1)
        if p == 2
            X[:, 2] = X[:, 1] .* (1 .+ near .* randn(rng, n))
        else
            X[2, :] = X[1, :] .* (1 .+ near .* randn(rng, p))
        end
        X .*= exp10.(6rand(rng, p)' .- 3)
        d = Experiment(randn(rng, n), permutedims(X), 1.0)
        r = design_report(NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p), d; blockrows)
        @test r.singular_values[2] ≈ Float64(smaller(X)) rtol = 1.0e-6
    end
end

@testset "Columns of very different length" begin
    decide(A) = NonlinearIdentification._refinement(svd(A), qr(A); left = true)
    # Orthonormal columns times lengths down to 1e-40. The values that decide a rank keep the relative
    # precision of each.
    for seed in 1:20, T in (Float64, Float32), p in (1, 2, 7, 30)
        rng = Xoshiro(seed)
        n = p + rand(rng, 0:40)
        lengths = exp10.(-(T === Float64 ? 40 : 20) .* sort(rand(rng, p)))
        A = T.(Matrix(qr(randn(rng, n, p)).Q) .* lengths')
        F = decide(A)
        exact = [sqrt(sum(abs2, BigFloat.(a))) for a in eachcol(A)]
        tol = 1.0e3eps(T)
        @test maximum(abs.(F.values ./ Float64.(sort(exact; rev = true)) .- 1)) <= tol
        @test NonlinearIdentification._graded_values(copy(A)) ≈ F.values rtol = tol
        @test norm(F.left'F.left - I) <= tol && norm(F.basis'F.basis - I) <= tol
        @test all(j -> norm(F.left * (F.values .* F.basis[j, :]) - A[:, j]) <= tol * norm(A[:, j]), 1:p)
        @test F.U * (F.S .* F.Vt) ≈ A rtol = tol
    end
    # Columns of zeros get directions of their own, and dependent ones a value of zero or of a rounding.
    F = decide([1.0 0 2; 1 0 2; 1 0 2; 0 0 0])
    @test F.values ≈ [sqrt(15), 0, 0] atol = 1.0e-14
    @test norm(F.left'F.left - I) <= 1.0e-12 && norm(F.basis'F.basis - I) <= 1.0e-12
    # What is left of a vanished column can be a residue instead of zero, depending on the processor.
    for residue in (1.0e-160, 1.0e-200, 5.0e-324)
        G = NonlinearIdentification._refinement(svd([1.0 1 0; 0 residue 0; 0 0 1]), qr([1.0 1 0; 0 residue 0; 0 0 1]); left = true)
        @test norm(G.left'G.left - I) <= 1.0e-12 && norm(G.basis'G.basis - I) <= 1.0e-12
    end
end

@testset "Gains of nearly equal terms in small blocks" begin
    # The last rows of a fit in blocks are not compressed. Of 1,451 such designs some 50 had a gain that
    # was wrong by more than a hundredth, with `:ill_conditioned` as the only sign. The exact gains come
    # from the normal equations in 300 bits.
    setprecision(BigFloat, 300) do
        for seed in 1:120
            rng = Xoshiro(seed)
            p = rand(rng, 2:6)
            n = p + rand(rng, (2, p, 40))
            X = randn(rng, n, p)
            X[:, p] = X[:, 1] .+ p * eps() * exp10(0.2 + 3rand(rng)) * sqrt(2.0) .* X[:, p]
            y = X[:, 1] + 0.1 .* randn(rng, n)
            B = BigFloat.(X)
            exact = (B'B) \ (B'BigFloat.(y))
            d = Experiment(y, permutedims(X), 1.0)
            spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
            for blockrows in (0, 1, 2, p), method in (:auto, :qr, :svd)
                q = only(fit(spec, d, LeastSquares(; method); blockrows).equations)
                q.rank == p && @test norm(q.coefficients - exact) <= 1.0e-9norm(exact)
            end
        end
    end
end
