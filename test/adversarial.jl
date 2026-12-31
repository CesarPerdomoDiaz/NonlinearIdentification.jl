using Test, NonlinearIdentification

@testset "Scaled input rank and monotone paths" begin
    x = repeat(Float32[1, 0, -1, 0], 2500)
    z = repeat(Float32[0, 1, 0, -1], 2500)
    for scale in (0.001f0, 1.0f-8)
        d = Experiment(2 * x + z, permutedims(hcat(x .* scale, z)), 1.0)
        s = NARX([U(0, 1), U(0, 2)]; contemporaneous = [1, 2])
        for blockrows in (0, 250)
            m = fit(s, d, FROLS(max_terms = 2); blockrows)
            q = only(m.equations)
            @test q.selected == [1, 2]
            @test q.rank == 2
            @test q.coefficients .* [scale, 1] ≈ [2, 1] rtol = 2.0e-4
            @test q.path[2].rss <= q.path[1].rss
            @test sum(p.reduction for p in q.path) + last(q.path).rss ≈ 25000 rtol = 2.0e-4
            @test only(metrics(predict(m, d), d)).rmse < 2.0e-4
        end
    end
end

@testset "Scoring and model isolation" begin
    d = Experiment(1:20, 1:20, 0.1; ynames = :speed, yunits = "m/s")
    m = Model(NARX([U(1)]), d, [1.0])
    p = predict(m, d)
    @test_throws ArgumentError metrics(p, Experiment(d.y, d.u, 0.1; ynames = :angle, yunits = "m/s"))
    @test_throws ArgumentError diagnostics(p, Experiment(d.y, d.u, 0.1; ynames = :speed, yunits = "mph"))
    shifted = Experiment(d.y, d.u, 0.1; ynames = :speed, yunits = "m/s", timestamps = d.timestamps .+ 0.1)
    @test_throws ArgumentError metrics(p, shifted)
    filtered = NARX(ylags = 1:10, ulags = Int[], basis = PolynomialBasis(1; intercept = false, allowed = t -> t == Y(1)))
    @test fit(filtered, d).warmup == 10
    @test_throws ArgumentError fit(filtered, Experiment(ones(4), 1.0))
    s = NARX([basis(:square, abs2, U(1))])
    q = fit(s, d)
    before = predict(q, d)
    only(only(s.terms)).args[1] = U(15)
    @test isequal(predict(q, d).values, before.values)
    r = Experiment(zeros(5), ones(5), 1.0)
    a = Model(NARX([U(0)^2]; contemporaneous = [1]), r, [1.0e-40])
    biginput = Experiment(zeros(Float32, 5), fill(1.0f20, 5), 1.0)
    @test predict(a, biginput).status == :ok
    @test predict(a, biginput).values == simulate(a, biginput.u).values
end

@testset "Wiener-Hammerstein synthetic latent state" begin
    # Stable pole 0.4, static cubic, then stable pole 0.2.
    u = [sin(0.73i) + 0.4cos(1.7i) for i in 1:400]
    x = zeros(400)
    y = zeros(400)
    for i in 2:400
        x[i] = 0.4 * x[i - 1] + 0.6 * u[i - 1]
        y[i] = 0.2 * y[i - 1] + 0.8 * x[i]^3
    end
    # Approximate the first filter by a finite, known input basis.
    function filtercube(signals...)
        sum(0.6 * 0.4^(j - 1) * r for (j, r) in enumerate(signals))^3
    end
    s = NARX([Y(1), basis(:filtered_cube, filtercube, U.(1:20)...)])
    d = Experiment(y[1:300], u[1:300], 1.0)
    holdout = Experiment(y[301:end], u[301:end], 1.0)
    m = fit(s, d)
    @test only(m.equations).coefficients ≈ [0.2, 0.8] atol = 1.0e-6
    @test only(metrics(simulate(m, holdout.u; history = prefix(holdout, 20)), holdout)).rmse < 1.0e-6
end
