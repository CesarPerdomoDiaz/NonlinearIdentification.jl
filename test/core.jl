using Test, LinearAlgebra, Random, NonlinearIdentification

function tinyfixture(swapped = false)
    raw = readlines(joinpath(@__DIR__, "fixtures", "lagged.csv"))[2:end]
    rows = reduce(hcat, [parse.(Float64, split(s, ',')) for s in raw])
    order = swapped ? [4, 3] : [3, 4]
    names = swapped ? ["v", "u"] : ["u", "v"]
    ds = map(1:3) do i
        ix = rows[1, :] .== i
        Experiment(rows[5, ix], rows[order, ix], 1; id = i, unames = names)
    end
    a, b = swapped ? (2, 1) : (1, 2)
    y1, y2, u1, u2, v1 = Y(1), Y(2), U(1, a), U(2, a), U(1, b)
    terms = [y1, y2, u1, u2, v1, u2 * v1, y1 * v1, y1 * u1, u1^2, v1^2, constant()]
    return ds, NARX(terms)
end

@testset "Two inputs, independent trajectories, exhaustive path" begin
    expected = [split(s, ',') for s in readlines(joinpath(@__DIR__, "fixtures", "forward_path.csv"))[2:end]]
    names = ["y1", "y2", "u1", "u2", "v1", "u2*v1", "y1*v1", "y1*u1", "u1^2", "v1^2", "1"]
    for swapped in (false, true), order in ([1, 2], [2, 1]), block in (0, 32)
        ds, spec = tinyfixture(swapped)
        train = ds[order]
        a = designmatrix(spec, train)
        @test size(a.X) == (457, 11)
        @test a.rows[length(train[1]) - 1] == (id = train[2].id, k = 3)
        @test a.X[length(train[1]) - 1, 1] == train[2].y[1, 2]
        m = fit(spec, train, FROLS(max_terms = 5); blockrows = block)
        eq = only(m.equations)
        @test eq.selected == [3, 1, 6, 2, 7]
        @test eq.rank == 5 && m.warmup == 2
        @test eq.coefficients ≈ [0.32, 0.53, 0.21, -0.14, -0.17] atol = 1.0e-10
        path = selectionpath(m)
        for (i, p) in enumerate(path)
            @test names[p.index] == expected[i][2]
            @test abs(p.err - parse(Float64, expected[i][3])) < 1.0e-10
            @test abs(p.rss - parse(Float64, expected[i][4])) < 1.0e-10
            @test p.coefficients ≈ (a.X[:, eq.selected[1:i]] \ a.y) atol = 1.0e-10
        end
        @test sum(p.reduction for p in path) + path[end].rss ≈ sum(abs2, a.y)
        d = ds[3]
        sim = simulate(m, d.u; history = prefix(d, 2))
        @test count(sim.valid) == 243 && only(metrics(sim, d)).rmse < 1.0e-10
        @test only(metrics(predict(m, d), d)).rmse < 1.0e-10
        @test occursin("v[k-1]", equation(m))
    end
end

@testset "Lag declarations and dictionary limits" begin
    ds, _ = tinyfixture()
    d = ds[1]
    @test U(2) * Y(1) * U(2) == U(2)^2 * Y(1)
    @test constant() * U(3) == U(3)
    @test U(1)^0 == constant()
    @test_throws ArgumentError NARX([U(1) * Y(1), Y(1) * U(1)])
    @test_throws ArgumentError Y(0)
    @test_throws ArgumentError E(0)
    @test_throws ArgumentError U(-1)
    @test_throws ArgumentError U(1, 0)
    @test_throws ArgumentError fit(NARX([U(0, 2)]; contemporaneous = [1]), d)
    @test_throws ArgumentError fit(NARX([Y(250)]), d)
    @test_throws ArgumentError fit(NARX([E(1)]), d)
    @test_throws ArgumentError fit(NARX([U(1, 3)]), d)
    @test_throws ArgumentError fit(NARX([U(1)]), d; max_bytes = 100)
    @test_throws ArgumentError fit(NARX(ylags = 1:50, ulags = 1:50, basis = PolynomialBasis(6)), d)
    @test dictionary_size(150, 32) > typemax(Int)
    @test dictionary_size(4, 2; intercept = false) == 14
    m = fit(NARX(ylags = 1:2, ulags = [1:2, 1:1], basis = PolynomialBasis(2)), ds[1:2])
    @test length(only(m.equations).terms) == 21
    @test only(metrics(simulate(m, ds[3].u; history = prefix(ds[3], 2)), ds[3])).rmse < 1.0e-11
    a = designmatrix(
        NARX(
            ylags = [], ulags = [0:0, 3:3], contemporaneous = [1],
            basis = PolynomialBasis(2; intercept = false, allowed = t -> t != U(3, 2)^2)
        ), d
    )
    @test size(a.X) == (247, 4)
    @test a.X[1, 1:2] == [d.u[1, 4], d.u[2, 1]]
    @test_throws ArgumentError fit(NARX([basis(:bad, sqrt, U(1)), basis(:bad, sin, U(2))]), d)
    @test_throws EstimationError fit(NARX([basis(:bad, x -> NaN, U(1))]), d)
end

@testset "Rank, scale, support and weights" begin
    u = collect(range(-1.0, 1.0; length = 100))
    d = Experiment([0;u[1:(end - 1)]], permutedims(hcat(u, u, zeros(100))), 1)
    s = NARX([U(1), U(1, 2), U(1, 3)])
    for method in (:qr, :svd, :auto)
        q = only(fit(s, d, LeastSquares(; method)).equations)
        @test q.rank == 1 && q.stop == :rank_deficient && q.condition == Inf
        @test q.coefficients ≈ [0.5, 0.5, 0.0]
    end
    @test only(fit(s, d, FROLS()).equations).selected == [1]
    @test only(fit(s, d, FROLS(forbidden = [1])).equations).selected == [2]
    @test_throws EstimationError fit(s, d, FROLS(forced = [1, 2]))
    @test_throws EstimationError fit(s, d, FROLS(forced = [3]))
    @test_throws ArgumentError FROLS(forced = [2], forbidden = [2])
    @test_throws ArgumentError LeastSquares(ridge = -1)
    q = only(fit(s, Experiment(zeros(100), d.u, 1), FROLS()).equations)
    @test q.stop == :zero_energy && isempty(q.terms)
    # Large dynamic range, weak excitation and underdetermined cases
    z = Experiment(ones(100), u .* 1.0e-312, 1)
    @test isfinite(only(fit(NARX([constant(), U(1)]), z).equations).coefficients[1])
    wide = Experiment([1.0, 2.0, 3.0, 5.0], ones(8, 4), 1)
    @test only(fit(NARX(ylags = [], ulags = 1:1), wide).equations).rank == 1
    small = Experiment(ones(2), 1; id = 1)
    large = Experiment(zeros(8), 1; id = 2)
    for (weight, want) in ((:rows, 0.2), (:records, 0.5))
        m = fit(NARX([constant()]), [small, large], LeastSquares(ridge = 100); weighting = weight)
        @test only(m.equations).coefficients[1] ≈ want
    end
    reg = only(fit(NARX([constant()]), small, LeastSquares(ridge = 2, penalize_intercept = true)).equations)
    @test reg.coefficients[1] ≈ 0.5
end

@testset "Nonlinear maps and seeded oracle against every remaining extension" begin
    for T in (Float32, Float64)
        u = randn(MersenneTwister(303), T, 200)
        d = Experiment(T[0;0;2 .* tanh.(u[1:(end - 2)])], u, 0.02)
        m = fit(NARX([basis(:sat, tanh, U(2))]), d)
        @test only(m.equations).coefficients ≈ T[2]
        @test eltype(only(m.equations).coefficients) == T
        @test only(metrics(simulate(m, u; history = prefix(d, 2)), d)).rmse < 1.0e-5
    end
    rng = MersenneTwister(308)
    for i in 1:6
        d = Experiment(randn(rng, 120), randn(rng, 2, 120), 1)
        spec = NARX(ylags = 1:1, ulags = [1:2, 2:3], basis = PolynomialBasis(2))
        a = designmatrix(spec, d)
        path = selectionpath(fit(spec, d, FROLS(max_terms = 6, forced = [1], forbidden = [2])))
        selected = [1]
        @test path[1].forced
        for p in path[2:end]
            rest = setdiff(axes(a.X, 2), selected, [2])
            function rss(j)
                A = a.X[:, [selected;j]]
                sum(abs2, a.y - A * (A \ a.y))
            end
            @test p.index == argmin(rss, rest)
            push!(selected, p.index)
        end
    end
end
