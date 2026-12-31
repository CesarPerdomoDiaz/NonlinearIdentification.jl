using Test, LinearAlgebra, Random, NonlinearIdentification

@testset "Bartlett covariance without cross-trial pairs" begin
    rng = MersenneTwister(300)
    ds = [Experiment(randn(rng, n), randn(rng, n), 0.2; id = n) for n in (15, 9, 23)]
    s = NARX([constant(), U(1), U(2)^2])
    d = designmatrix(s, ds)
    A = pinv(d.X)
    e = d.y - d.X * (A * d.y)
    for lag in (0, 1, 6, 12)
        r = hac_uncertainty(s, ds; lags = lag)
        K = [a.id == b.id ? max(0.0, 1 - abs(a.k - b.k) / (lag + 1)) : 0.0 for a in d.rows, b in d.rows]
        reference = A * Diagonal(e) * K * Diagonal(e) * A'
        @test r.covariance ≈ reference atol = 1.0e-12
        @test r.stderr ≈ sqrt.(diag(reference)) atol = 1.0e-12
        @test r.coefficients ≈ A * d.y atol = 1.0e-12
        @test r.nrows == length(e)
        @test eigmin(Symmetric(r.covariance)) >= -1.0e-14
    end
    direct = hac_uncertainty(s, ds; horizon = 3, lags = 2)
    @test direct.warmup == 4
    @test direct.coefficients ≈ only(fitdirect(s, ds; horizon = 3).model.equations).coefficients
    @test_throws ArgumentError hac_uncertainty(s, ds; lags = -1)
    @test_throws ArgumentError hac_uncertainty(s, ds; lags = 21)
    @test_throws ArgumentError hac_uncertainty(s, ds; lags = 1, output = 2)
    @test_throws ArgumentError hac_uncertainty(s, Experiment(zeros(20), ones(20), 1.0); lags = 1)
    @test_throws ArgumentError hac_uncertainty(s, ds; lags = 2, max_bytes = 1)
end

@testset "Group resampling, selection and failure accounting" begin
    function trial(i)
        u = randn(MersenneTwister(i), 50)
        y = [0.0;0.0;(0.5 + 0.01i) .* u[1:(end - 2)] .+ 0.2 .* u[1:(end - 2)] .^ 2]
        Experiment(y, u, 0.2; id = i, yunits = ["V"])
    end
    ds = trial.(1:8)
    candidates = (linear = NARX([constant(), U(1)]), full = NARX([constant(), U(1), U(1)^2]))
    kwargs = (; horizon = 2, groups = repeat(1:4; inner = 2), draws = 30, probe = trial(9), preprocess = :standardize)
    r = selection_stability(candidates, ds; kwargs...)
    repeat_result = selection_stability(candidates, ds; kwargs...)
    @test r.replicates == repeat_result.replicates
    @test r.accepted == sum(x.selected for x in r.summary)
    @test r.accepted > 20
    @test r.summary[2].frequency == r.accepted / 30
    @test r.group_order == 1:4
    @test all(x -> length(x.sample) == 4, r.replicates)
    @test only(r.spread).n == r.accepted
    @test only(r.spread).lower <= only(r.spread).median <= only(r.spread).upper
    @test only(r.spread).unit == "V"
    for x in r.replicates
        if x.status === :ok
            ids = [i for j in x.sample for i in (2j - 1, 2j)]
            u = vcat((vec(ds[i].u[1, 1:(end - 2)]) for i in ids)...)
            y = vcat((vec(ds[i].y[1, 3:end]) for i in ids)...)
            b = hcat(ones(length(u)), u, u .^ 2) \ y
            z = last(kwargs.probe.u)
            @test only(x.values) ≈ dot(b, [1, z, z^2]) atol = 1.0e-11
        else
            @test x.status === :insufficient_groups && allequal(x.sample)
        end
    end
    tiny = selection_stability(candidates, ds[1:2]; horizon = 2, draws = 50, max_loss = 0.0)
    @test tiny.accepted == 0 && isnothing(tiny.spread)
    @test Set(x.status for x in tiny.replicates) == Set([:insufficient_groups, :rejected])
    @test all(iszero(x.frequency) for x in tiny.summary)
    @test_throws ArgumentError selection_stability(candidates, ds; horizon = 2, probe = ds[1])
    @test_throws ArgumentError selection_stability(candidates, ds; horizon = 2, draws = 1)
end
