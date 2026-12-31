# A paired interval must come close to its stated level or refuse.

wilson_lower(k, n; z = 1.959964) =
    (k / n + z^2 / 2n - z * sqrt(k / n * (1 - k / n) / n + z^2 / 4n^2)) / (1 + z^2 / n)

@testset "Paired intervals reach their level or refuse" begin
    repetitions = 2000
    rng = Random.Xoshiro(5520100)
    for block in (1, 3), n in (2, 3, 4, 5, 6, 8, 12, 20)
        baseline = zeros(n)
        hits = 0
        refused = false
        for _ in 1:repetitions
            r = try
                paired_interval(randn(rng, n), baseline; block)
            catch err
                err isa ArgumentError || rethrow()
                refused = true
                break
            end
            hits += r.lower <= 0 <= r.upper
        end
        @test refused || wilson_lower(hits, repetitions) >= 0.9
    end
end

@testset "Paired interval against tables and dense algebra" begin
    # Published two-sided critical values of Student's t.
    table = (
        (
            0.95, (
                (1, 12.7062), (2, 4.30265), (3, 3.18245), (4, 2.77645), (5, 2.57058),
                (10, 2.22814), (30, 2.04227), (120, 1.97993),
            ),
        ),
        (0.99, ((1, 63.6567), (2, 9.92484), (5, 4.03214), (10, 3.16927), (30, 2.74999))),
        (0.5, ((1, 1.0), (2, 0.816497), (5, 0.726687))),
    )
    for (level, row) in table, (dof, t) in row
        n = dof + 1
        d = [cospi(k) + 0.1k for k in 1:n]
        r = paired_interval(d, zeros(n); level)
        se = sqrt(sum(abs2, d .- sum(d) / n) / (n * (n - 1)))
        @test r.dof == dof
        @test r.stderr ≈ se rtol = 1.0e-13
        @test (r.upper - r.lower) / 2se ≈ t rtol = 4.0e-6
        @test (r.upper + r.lower) / 2 ≈ r.estimate atol = 1.0e-13 * r.upper
    end
    # Form the quadratic form of the block sums explicitly. For independent
    # normal data its trace gives the mean and its square the variance.
    rng = Random.Xoshiro(5520101)
    for n in 2:15, block in 1:(n ÷ 2)
        N = n - block + 1
        B = [i <= j < i + block for i in 1:N, j in 1:n]
        C = B .- sum(B; dims = 1) ./ N
        Q = C' * C
        d = randn(rng, n)
        r = paired_interval(d, zeros(n); block)
        @test r.stderr ≈ sqrt(dot(d, Q, d) / (n * tr(Q))) rtol = 1.0e-12
        @test r.dof == floor(Int, tr(Q)^2 / tr(Q * Q) + 1.0e-9)
        @test r.lower < r.estimate < r.upper
    end
end

@testset "Paired interval properties and refusals" begin
    rng = Random.Xoshiro(5520102)
    a, b = randn(rng, 17), randn(rng, 17)
    r = paired_interval(a, b; block = 3)

    s = paired_interval(b, a; block = 3)
    @test (s.lower, s.upper) == (-r.upper, -r.lower)
    big = paired_interval(ldexp.(a, 900), ldexp.(b, 900); block = 3)
    @test (big.lower, big.upper) == ldexp.((r.lower, r.upper), 900)
    shifted = paired_interval(a .+ 7, b; block = 3)
    @test shifted.lower ≈ r.lower + 7
    # The estimate stays inside even with extreme endpoint records.
    ends = zeros(60)
    ends[1] = ends[60] = 10
    e = paired_interval(ends, zeros(60); block = 10)
    @test e.lower < e.estimate < e.upper
    for (n, block) in ((3, 2), (5, 3), (59, 30), (60, 59))
        @test_throws "two complete blocks" paired_interval(randn(rng, n), zeros(n); block)
    end
    @test_throws "block sums do not vary" paired_interval(repeat([1.0, -1.0], 5), zeros(10); block = 2)
    @test_throws "exceeds Float64 range" paired_interval([floatmax(), 0.0], zeros(2))
    tiny = paired_interval([nextfloat(0.0), 0.0, 0.0], zeros(3))
    @test tiny.lower < tiny.upper
end
