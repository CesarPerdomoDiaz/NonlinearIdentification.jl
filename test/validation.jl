using Test, Random
using NonlinearIdentification
using NonlinearIdentification: Term

@testset "Full-window errors and divergence" begin
    d = Experiment([4, 8, -2, 7], [1, 2, -1, 0], 0.1)
    m = Model(NARX(Term[Y(1), U(1)]), d, [0.5, 2.0])
    p = predict(m, d)
    s = only(metrics(p, d))
    @test s.n == s.nfinite == 3
    @test s.rmse ≈ sqrt(72)
    @test s.mae ≈ 8
    @test s.bias ≈ -4 / 3
    @test s.p95 ≈ 10
    @test s.fit ≈ 100 * (1 - sqrt(216 / (182 / 3)))
    free = simulate(m, d.u; history = prefix(d, 1))
    @test only(metrics(free, d)).p95 ≈ 7.8
    @test only(metrics(free, d; start = 3)).rmse ≈ sqrt(50)
    @test ismissing(only(metrics(free, d; start = 4)).fit)
    @test_throws ArgumentError metrics(free, d; start = 1)
    @test_throws ArgumentError metrics(free, d; start = 5)
    @test_throws DimensionMismatch metrics(free, Experiment([1, 2], [1, 2], 0.1))
    failure = simulate(m, d.u; history = prefix(d, 1), limit = 5)
    failed = only(metrics(failure, d))
    @test failure.first_invalid == 3
    @test failed.rmse == failed.mae == failed.p95 == Inf
    @test failed.nfinite == 1 && failed.n == 3
    @test isnan(failed.bias) && ismissing(failed.fit)
    @test all(ismissing, only(diagnostics(failure, d)).acf)
    large = Experiment([0.0, 1.0e308, -1.0e308, 1.0e308, -1.0e308], zeros(5), 1.0)
    zero_response = Model(NARX(Term[U(1)]), large, [0.0])
    huge = only(metrics(predict(zero_response, large), large))
    @test huge.rmse == huge.mae == huge.p95 == 1.0e308
    @test huge.fit == 0.0
end

@testset "Residual direction and nonlinear correlations" begin
    u = [3.0, 1, 5, -2, 4, 8, 2, 6]
    d = Experiment([0.0; u[1:(end - 1)]], u, 0.25)
    model = Model(NARX(Term[U(1)]), d, [0.0])
    p = predict(model, d)
    r = only(diagnostics(p, d; maxlag = 6))
    @test length(r.acf) == 7
    @test size(r.input) == (1, 7)
    @test r.acf[1] ≈ 1
    @test r.squared_acf[1] ≈ 1
    @test r.input[1, 2] ≈ 1
    @test ismissing(r.acf[end])
    @test ismissing(r.input[1, end])
    quadratic = Experiment([0.0; u[1:(end - 1)] .^ 2], u, 0.25)
    @test only(diagnostics(predict(model, quadratic), quadratic)).squared_input[1, 2] ≈ 1
    perfect = Model(NARX(Term[U(1)]), d, [1.0])
    @test all(ismissing, only(diagnostics(predict(perfect, d), d)).input)
    @test_throws ArgumentError diagnostics(p, d; maxlag = -1)
end

@testset "Residual tests expose an omitted noise term" begin
    # Billings and Chen (1989), eq. 52. The deterministic part is correct and
    # the residual still depends on the past through u[k-1]e[k-1].
    rng = Xoshiro(20271223)
    n = 1200
    u, v = randn(rng, n), randn(rng, n)
    noise(c) = [k == 1 ? v[1] : v[k] + c * u[k - 1] * v[k - 1] for k in 1:n]
    function residual_tests(e; shift = 0.0)
        d = Experiment([0.0; [0.5u[k - 1] + e[k] for k in 2:n]], u .+ shift, 1.0)
        m = Model(NARX(Term[U(1), constant()]), d, [0.5, -0.5shift])
        d, predict(m, d), only(diagnostics(predict(m, d), d))
    end
    outside(r, x) = [!ismissing(v) && abs(v) > b for (v, b) in zip(x, r.band)]
    d, p, wrong = residual_tests(noise(0.25))
    @test wrong.band == [1.959963984540054 / sqrt(n - 1 - k) for k in 0:10]
    @test outside(wrong, wrong.input_residual[1, :])[2]
    @test abs(wrong.input_residual[1, 2]) > 2wrong.band[2]
    # The remaining statistics alone would have accepted this model.
    @test !any(outside(wrong, wrong.input[1, :])) && !outside(wrong, wrong.acf)[2]
    # An input offset turns part of the omitted term into a linear one.
    @test outside(residual_tests(noise(0.25); shift = 2.0)[3], wrong.input_residual[1, :])[2]
    _, _, right = residual_tests(noise(0.0))
    @test !outside(right, right.input_residual[1, :])[2]

    # Under a correct model each lag leaves the band about once in twenty.
    hits = zeros(6); draws = 400; m = 300
    for _ in 1:draws
        x = Experiment(randn(rng, m), 1 .+ randn(rng, m), 1.0)
        r = only(diagnostics(predict(Model(NARX([constant()]), x, [0.0]), x), x; maxlag = 5))
        stats = (r.acf, r.squared_acf, r.input[1, :], r.squared_input[1, :], r.squared_pair[1, :], r.input_residual[1, :])
        hits .+= [count(outside(r, s)[2:end]) for s in stats]
    end
    @test all(h -> 0.03 < h / (5draws) < 0.07, hits)

    # Errors of a simulation or a longer horizon are serially dependent even
    # when the model is right. No band applies to them.
    m = Model(NARX(Term[Y(1), U(1)]), d, [0.5, 0.5])
    @test all(ismissing, only(diagnostics(simulate(m, d.u; history = prefix(d, 1)), d)).band)
    @test all(ismissing, only(diagnostics(predict(m, d; horizon = 3), d)).band)
    @test !any(ismissing, only(diagnostics(predict(m, d), d)).band)
end

@testset "Fold-local structure search" begin
    function trial(i; poison = false)
        u = [sin(1.7k + i) + 0.2cos(0.3k) for k in 1:(40 + i)]
        y = [0.0; 3 .* u[1:(end - 1)]]
        poison && (y .+= 250)
        Experiment(y, u, 0.2; id = "trial-$i")
    end
    ds = trial.(1:4)
    options = [
        (NARX(Term[U(2)]), LeastSquares()),
        (NARX(Term[U(1)]), LeastSquares()),
        (NARX(Term[U(1), U(2)]), FROLS(max_terms = 1)),
    ]
    result = tune(options, ds; groups = [:a, :a, :b, :b])
    @test result.best in (2, 3)
    @test result.warmup == 2
    @test result.history[1].loss > 0.1
    @test result.history[2].loss < 1.0e-12
    @test result.history[3].frequency == [[1.0, 0.0]]
    @test result.history[2].folds[1].validation_ids == ["trial-1", "trial-2"]
    @test all(f -> isempty(intersect(f.train, f.validation)), result.folds)
    for h in result.history
        @test h.folds[1].scores[1].by_output[1].n == length(ds[1]) - 2
    end
    bad = [trial(i; poison = i <= 2) for i in 1:4]
    changed = tune(options, bad; groups = [:a, :a, :b, :b])
    @test changed.history[3].folds[1].coefficients == result.history[3].folds[1].coefficients
    @test changed.history[3].folds[1].loss > 200
    d = ds[1]
    chronology = tune(
        options, d; split = :chronological, cutoffs = [20, 30],
        objective = :horizon, horizon = 3
    )
    @test chronology.history[2].loss < 1.0e-12
    @test chronology.folds[2].train == 1:30
    @test chronology.folds[2].validation == 31:41
    @test chronology.history[1].folds[1].scores[1].by_output[1].n == 6
    tail = copy(d.y)
    tail[1, 21:end] .+= 50
    alternate = tune(
        options, Experiment(tail, d.u, d.Ts); split = :chronological,
        cutoffs = [20, 30], objective = :prediction
    )
    @test alternate.history[3].folds[1].coefficients == chronology.history[3].folds[1].coefficients
    @test alternate.history[3].folds[1].loss > 40
    failed = tune(options[2:2], ds; limit = 0.01)
    @test isnothing(failed.best) && isnothing(failed.chosen)
    @test failed.history[1].loss == Inf
    @test all(f -> only(f.scores).status == :diverged, failed.history[1].folds)
    @test_throws ArgumentError tune(options, ds; warmup = 1)
    @test_throws ArgumentError tune(options, ds; groups = fill(:same, 4))
    # A single equipment identifier must never be split into characters.
    for bad in ("AABB", :A, missing, [:A :A :B :B], Iterators.countfrom(1))
        @test_throws ArgumentError compare_direct((one = options[2],), ds; horizon = 1, groups = bad)
    end
    byrun = compare_direct((one = options[2],), ds; horizon = 1, groups = (cld(i, 2) for i in 1:4))
    @test first(byrun.history.one.folds).validation_ids == ["trial-1", "trial-2"]
    @test_throws ArgumentError tune(options, [d, d])
    @test_throws ArgumentError tune(options, d; split = :chronological, cutoffs = [20, 19])
    @test_throws ArgumentError tune(options, d; split = :chronological, cutoffs = 40)
    @test_throws ArgumentError tune(options, ds; objective = :simulation, horizon = 2)
    @test_throws ArgumentError tune(options, ds; scales = [0.0])
end

@testset "Objective choice and fold variation" begin
    y = [1.1 .^ (0:19); ones(30)]
    u = [repeat([1.0, -1.0], 10); zeros(30)]
    d = Experiment(y, u, 1.0)
    opts = [(NARX(Term[Y(1)]), LeastSquares()), (NARX(Term[U(1)]), LeastSquares())]
    one = tune(opts, d; split = :chronological, cutoffs = 20, objective = :prediction)
    sim = tune(opts, d; split = :chronological, cutoffs = 20, objective = :simulation)
    @test one.best == 1 && sim.best == 2
    @test one.history[1].loss ≈ 0.1
    @test sim.history[1].loss > 1
    @test sim.history[2].loss ≈ 1

    w = [sin(1.7k + 0.01k^2) for k in 1:40]
    firstlag = Experiment([0.0; w[1:(end - 1)]], w, 1.0; id = "first")
    secondlag = Experiment([0.0; 0.0; w[1:(end - 2)]], w, 1.0; id = "second")
    choices = [(NARX(Term[U(1), U(2)]), FROLS(max_terms = 1))]
    changed = tune(choices, [firstlag, secondlag])
    @test changed.history[1].frequency == [[0.5, 0.5]]
    rejected = tune(
        [(NARX(Term[U(2), E(1)]), ELS(max_innovation = 1.0e-8))],
        d; split = :chronological, cutoffs = 20
    )
    @test isnothing(rejected.best)
    @test only(rejected.history[1].folds).reason == :initial_divergence
    @test all(ismissing, only(rejected.history[1].frequency))
end

@testset "Chronological cutoffs are ordered training boundaries" begin
    d = Experiment(collect(1.0:40.0), 1.0)
    spec = NARX([constant(), Y(1)])
    direct(cuts) = compare_direct((; spec), d; horizon = 2, split = :chronological, cutoffs = cuts)
    for cuts in (
            :invalid, missing, [12 24], reshape([12, 24], 2, 1),
            (i for i in [12 24]), (), true, [12.0, 24.0], [12, missing],
            [12, 12], [24, 12], [12, 40], [12, typemax(UInt)], Iterators.countfrom(12),
        )
        @test_throws ArgumentError direct(cuts)
    end
    @test_throws ArgumentError tune([(spec, LeastSquares())], d; split = :chronological, cutoffs = [12 24])
    @test only(direct(12).history.spec.folds).validation_ids == ["record[13-40]"]
    for cuts in ((12, 24), UInt16[12, 24], 12:12:24, (12i for i in 1:2))
        folds = direct(cuts).history.spec.folds
        @test [only(f.train_ids) for f in folds] == ["record[1-12]", "record[1-24]"]
        @test [only(f.validation_ids) for f in folds] == ["record[13-24]", "record[25-40]"]
    end
end

@testset "Paired moving blocks and fixed-design uncertainty" begin
    a = Float64[1, 9, 3, 5, 8, 6]
    b = a .+ 0.5
    pair = paired_interval(a, b; block = 3)
    @test pair.estimate ≈ -0.5
    @test pair.lower ≈ pair.upper ≈ -0.5
    r = paired_interval(a, reverse(b); block = 2)
    @test r.lower < r.upper
    @test_throws ArgumentError paired_interval(a, b; block = 6)
    @test_throws ArgumentError paired_interval(a, fill(Inf, 6))
    @test_throws DimensionMismatch paired_interval(a, b[1:(end - 1)])
    # Orthogonal columns with residual orthogonal to both imply analytic variances.
    X = [1.0 -1.0; 1.0 0.0; 1.0 1.0]
    z = X * [3.0, 2.0] + [1.0, -2.0, 1.0]
    stats = ols_uncertainty(X, z)
    @test stats.dof == 1
    @test stats.sigma ≈ sqrt(6)
    @test stats.coefficients ≈ [3.0, 2.0]
    @test stats.stderr ≈ [sqrt(2), sqrt(3)]
    @test stats.covariance ≈ [2.0 0.0; 0.0 3.0]
    @test_throws ArgumentError ols_uncertainty(ones(3, 2), z)
    @test_throws ArgumentError ols_uncertainty(X[1:2, :], z[1:2])
end
