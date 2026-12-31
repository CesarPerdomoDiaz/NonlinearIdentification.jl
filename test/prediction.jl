using NonlinearIdentification, Test
using NonlinearIdentification: Term

@testset "Forecast information and timeline" begin
    raw = split.(readlines(joinpath(@__DIR__, "fixtures", "prediction.csv"))[2:end], ',')
    col(i; start = 1) = [parse(Float64, row[i]) for row in raw[start:end]]
    d = Experiment(
        col(3), col(2), 0.25; timestamps = 10.0:0.25:10.75,
        yunits = ["rad/s"], availability = :scheduled
    )
    m = Model(NARX(Term[Y(1), U(1)]), d, [0.5, 2.0])
    p = predict(m, d)
    @test p isa Prediction
    @test p.values[1, 2:end] == col(4; start = 2) == [4.0, 8.0, -3.0]
    @test p.valid == [false, true, true, true]
    @test p.initialization == p.horizon == 1
    @test isnan(p.values[1, 1]) && isnothing(p.first_invalid)
    @test p.timestamps == d.timestamps
    @test p.ynames == d.ynames && p.yunits == ["rad/s"]
    @test p.availability == [:scheduled] && isempty(p.warnings)
    h2 = predict(m, d; horizon = 2)
    @test h2.values[1, 3:end] == [6.0, 2.0]
    @test h2.valid == [false, false, true, true]
    @test h2.initialization == h2.horizon == 2
    @test predict(m, d; horizon = 3).values[1, 4] == 1.0
    h = prefix(d, 1)
    s = simulate(m, d.u; history = h)
    @test s.values[1, 2:end] == col(5; start = 2) == [4.0, 6.0, 1.0]
    @test s.status === :ok && isnothing(s.first_invalid) && isnothing(s.horizon)
    @test s.timestamps == d.timestamps
    @test s.valid == p.valid
    @test size(h.y) == (1, 1) && !hasproperty(h, :u)
    ext = simulate(m, vec(d.u); history = prefix(d, 2))
    @test ext.values[1, 3:end] == [8.0, 2.0]
    @test ext.initialization == 2
    # A record alone gives its own start and inputs. Its later outputs do not matter.
    @test isequal(simulate(m, d).values, s.values) && isequal(simulate(m, d; start = 2).values, ext.values)
    changed = Experiment([d.y[1, 1], 99.0, -99.0, 99.0], d.u, d.Ts; id = d.id, timestamps = d.timestamps, yunits = d.yunits, availability = d.availability)
    @test isequal(simulate(m, changed).values, s.values)
    @test_throws ArgumentError simulate(m, d; start = 0)
    @test_throws ArgumentError simulate(m, d.u; history = d)
    @test_throws ArgumentError simulate(m, d.u; history = prefix(d, 0))
    @test_throws ArgumentError simulate(m, d.u; history = prefix(d, 4))
    @test_throws ArgumentError simulate(m, d.u; history = h, limit = 0)
    @test_throws ArgumentError simulate(m, [1.0, 2.0, NaN, 0.0]; history = h)
    @test_throws ArgumentError simulate(m, 4; history = h)
    @test_throws DimensionMismatch simulate(m, zeros(2, 4); history = h)
    @test_throws ArgumentError predict(m, d; horizon = 0)
    @test_throws ArgumentError predict(m, d; horizon = 4)
    @test_throws ArgumentError predict(m, d; limit = NaN)
    # Guard against access to measured values hidden behind a prefix.
    d.y[:, 2:end] .= NaN
    @test isequal(simulate(m, d.u; history = prefix(d, 1)).values, s.values)
    d.y[1, 1] = -999
    @test isequal(simulate(m, d.u; history = h).values, s.values)
end

@testset "Coupled recursion, autonomous and zero-history models" begin
    d = Experiment([1.0 0 0 0; 2.0 0 0 0], [1.0, 3.0, -2.0, 4.0], 0.1)
    s = NARX([Term[Y(1, 1), Y(1, 2), U(1)], Term[Y(1, 2), Y(1, 1), U(1)^2]])
    m = Model(s, d, [[0.52, 0.12, 0.18], [0.35, -0.2, 0.1]])
    path = simulate(m, d.u; history = prefix(d, 1))
    a, b = 1.0, 2.0
    for k in 2:4
        x = d.u[1, k - 1]
        a, b = 0.52 * a + 0.12 * b + 0.18 * x, 0.35 * b - 0.2 * a + 0.1 * x^2
        @test path.values[:, k] ≈ [a, b]
    end
    @test predict(m, d; horizon = 2).values[:, 3] ≈ path.values[:, 3]
    @test :measured_inputs in path.warnings
    autonomous = Experiment([2.0, 0.0, 0.0, 0.0], 1.0)
    law = Model(NARX(Term[Y(1)^2]), autonomous, [0.25])
    a1 = simulate(law, 4; history = prefix(autonomous, 1))
    a2 = simulate(law, autonomous.u; history = prefix(autonomous, 1))
    @test isequal(a1.values, a2.values)
    @test a1.values[1, 2:end] == [1.0, 0.25, 0.015625]
    static = Experiment(
        zeros(Float32, 4), Float32[2, 3, 4, 5], 0.5;
        timestamps = 2.0:0.5:3.5
    )
    s0 = NARX(Term[U(0)^2]; contemporaneous = [1])
    law0 = Model(s0, static, Float32[2])
    base = simulate(law0, static.u)
    @test base.values == 2 .* static.u .^ 2
    @test base.initialization == 0 && all(base.valid)
    @test simulate(law0, static.u; history = prefix(static, 0)).timestamps == static.timestamps
    @test predict(law0, static; horizon = 2).values[:, 2:end] == base.values[:, 2:end]
end

@testset "Instability is never clipped or hidden" begin
    d = Experiment([1.0, 2.0, 3.0, 4.0, 5.0], 1.0)
    m = Model(NARX(Term[Y(1)]), d, [2.0])
    p = simulate(m, length(d); history = prefix(d, 1), limit = 4)
    @test p.status === :diverged && p.first_invalid == p.failed_step == 4
    @test p.valid == [false, true, true, false, false]
    @test p.values[1, 2:3] == [2.0, 4.0] && all(isnan, p.values[1, 4:end])
    @test :limit_exceeded in p.warnings
    q = predict(m, d; horizon = 3, limit = 3.0)
    @test q.first_invalid == 4 && q.failed_step == 3 && !any(q.valid)
    @test predict(m, d; limit = 4).first_invalid == 4
    blowup = Model(NARX(Term[Y(1)^2]), d, [1.0e300])
    fail = simulate(blowup, length(d); history = prefix(d, 1))
    @test :nonfinite in fail.warnings && fail.first_invalid == 3
    invalid = Model(NARX(Term[basis(:bad, x -> log(-x), Y(1))]), d, [1.0])
    @test :domain_error in predict(invalid, d).warnings
    buggy = Model(NARX(Term[basis(:throws, x -> error("callback bug"), Y(1))]), d, [1.0])
    @test_throws ErrorException predict(buggy, d)
end

@testset "Specified and seeded innovations" begin
    d = Experiment([0.0, 2.0, 0.0, 0.0], zeros(4), 1.0)
    m = Model(NARX(Term[U(1), E(1)]), d, [0.2, 0.5])
    h = prefix(d, 1)
    path = simulate(m, d.u; history = h, noise = [2.0, 4.0, 8.0])
    @test path.values[1, 2:end] == [2.0, 5.0, 10.0]
    longer = simulate(m, d.u; history = prefix(d, 2))
    @test longer.values[1, 3:end] == [1.0, 0.0]
    @test_throws DimensionMismatch simulate(m, d.u; history = h, noise = zeros(4))
    @test_throws ArgumentError simulate(m, d.u; history = h, noise = [1.0, 2.0, Inf])
    a = ensemble(m, d.u; history = h, seed = 441, draws = 4, sigma = 0.25)
    b = ensemble(m, d.u; history = h, seed = 441, draws = 4, sigma = [0.25])
    @test length(a) == 4
    @test all(isequal(x.values, y.values) for (x, y) in zip(a, b))
    @test a[1].values[1, 2] != a[2].values[1, 2]
    @test all(
        p -> p.status === :diverged,
        ensemble(m, d.u; history = h, seed = 441, draws = 4, limit = 1.0e-12)
    )
    @test_throws ArgumentError ensemble(m, d.u; history = h, seed = 42, sigma = -1.0)
    @test_throws ArgumentError ensemble(m, d.u; history = h, seed = 42, draws = 0)
end

@testset "An innovation beyond the numbers" begin
    m = Model(NARX([Y(1), E(1)]), Experiment([1.0, 2.0], 1.0), [-1.0, 0.1])
    p = predict(m, Experiment(fill(1.5e308, 4), 1.0))
    @test p.status === :diverged && p.warnings == [:nonfinite_innovation]
end
