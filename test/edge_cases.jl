using NonlinearIdentification, Random, Test

@testset "A failed fold cannot abort a model search" begin
    active = Experiment([1.0, 2.0, 3.0, 1.0, 0.0], ones(5), 1.0; id = "active")
    idle = Experiment([1.0, 2.0, 3.0, 1.0, 0.0], zeros(5), 1.0; id = "idle")
    fixed = (NARX([constant()]), LeastSquares())
    els = (NARX([U(1), E(1)]), ELS(selector = FROLS(max_terms = 1)))
    forced = (NARX([constant(), U(1)]), FROLS(max_terms = 2, forced = [2]))
    r = fit(els[1], idle, els[2])
    @test !r.converged && r.reason === :no_deterministic_terms && isempty(r.trace)
    cv = tune([fixed, els, forced], [active, idle])
    @test cv.best == 1
    @test isinf(cv.history[2].loss) && isinf(cv.history[3].loss)
    # Grouped folds hold out one record. Fold 1 therefore trains on "idle".
    for (i, reason) in ((2, :no_deterministic_terms), (3, :forced_term))
        bad = first(cv.history[i].folds)
        @test bad.train_ids == ["idle"] && bad.validation_ids == ["active"]
        @test !bad.converged && bad.reason === reason && isinf(bad.loss) && isempty(bad.scores)
    end
    @test occursin("forced", first(cv.history[3].folds).message)
    none = tune([els, forced], [active, idle])
    @test none.best === none.chosen === nothing && isempty(none.ties)
    # A term that is undefined for one fold fails that fold only.
    for f in (sqrt, x -> x < 0 ? Inf : x)
        root = (NARX([basis(:root, f, Y(1))]), LeastSquares())
        negative = Experiment([1.0, -2.0, 3.0, 1.0, 0.0], ones(5), 1.0; id = "negative")
        cv = tune([fixed, root], [active, negative])
        bad = first(cv.history[2].folds)
        @test cv.best == 1 && bad.reason === :undefined_term && !isempty(bad.message)
        @test_throws EstimationError fit(root[1], negative)
    end
    # A selector that can never keep a term is a mistake in the request.
    for s in (FROLS(max_terms = 0), FROLS(forbidden = [1]), FROLS(min_err = 1.0))
        @test_throws ArgumentError tune([fixed, (els[1], ELS(selector = s))], [active, idle])
    end
    # Invalid requests and programming errors still surface.
    @test_throws ArgumentError tune([fixed, (NARX([constant()]), FROLS(forced = [9]))], [active, idle])
    @test_throws ArgumentError tune([fixed, (NARX([U(1)]), ELS())], [active, idle])
    @test_throws ArgumentError tune([fixed, (NARX([U(1, 2)]), LeastSquares())], [active, idle])
    bug = NARX([basis(:bug, x -> error("callback bug"), U(1))])
    @test_throws ErrorException tune([fixed, (bug, LeastSquares())], [active, idle])
    stop = NARX([basis(:stop, x -> throw(InterruptException()), U(1))])
    @test_throws InterruptException tune([fixed, (stop, LeastSquares())], [active, idle])
end

@testset "Tied candidates are reported" begin
    flat(i) = Experiment([0.0;0.0;fill(2.0, 8)], ones(10), 1.0; id = "f$i")
    c = [(NARX([U(k)]), LeastSquares()) for k in 1:3]
    cv = tune(c, flat.(1:3))
    @test cv.best == 1 && cv.ties == [1, 2, 3]
    live(i) = (u = sin.(1.7 .* (1:30) .+ i); Experiment([0.0;u[1:(end - 1)]], u, 1.0; id = "l$i"))
    @test tune(c, live.(1:3)).ties == [1]
    # Equivalent structures tie at the precision of the data.
    same = [
        (NARX(ts), LeastSquares()) for ts in (
                [Y(1), constant()], [constant(), Y(1)],
                [Y(1), U(1)], [Y(1), U(1)^2], [Y(1), U(2)],
            )
    ]
    function level(T, i; noise)
        rng = Xoshiro(i); y = zeros(60); y[1] = i
        for k in 2:60
            y[k] = 0.6y[k - 1] + 0.5 + noise * randn(rng)
        end
        Experiment(T.(y), fill(T(0.7), 60), 1.0; id = "v$i")
    end
    for T in (Float32, Float64), noise in (0.0, 0.01)
        @test tune(same, level.(T, 1:4; noise)).ties == 1:5
    end
end

@testset "Correlations with small variation around an offset" begin
    function oracle(x, z, lag; fx = identity, fz = identity)
        setprecision(1024) do
            a = fx.(BigFloat.(x[(lag + 1):end])); b = fz.(BigFloat.(z[1:(end - lag)]))
            a .-= sum(a) / length(a); b .-= sum(b) / length(b)
            Float64(sum(a .* b) / sqrt(sum(abs2, a) * sum(abs2, b)))
        end
    end
    function check(e, u)
        d = Experiment(e, u, 1.0)
        zero_model = Model(NARX([constant()]), d, [0.0])
        s = only(diagnostics(predict(zero_model, d), d; maxlag = 3))
        for lag in 0:3
            @test s.acf[lag + 1] ≈ oracle(e, e, lag) atol = 1.0e-10
            @test s.squared_acf[lag + 1] ≈ oracle(e, e, lag; fx = abs2, fz = abs2) atol = 1.0e-10
            @test s.input[1, lag + 1] ≈ oracle(e, u, lag) atol = 1.0e-10
            @test s.squared_input[1, lag + 1] ≈ oracle(e, u, lag; fz = abs2) atol = 1.0e-10
            @test s.squared_residual[1, lag + 1] ≈ oracle(e, u, lag; fx = abs2) atol = 1.0e-10
            @test s.squared_pair[1, lag + 1] ≈ oracle(e, u, lag; fx = abs2, fz = abs2) atol = 1.0e-10
            iszero(lag) && continue
            @test s.input_residual[1, lag + 1] ≈ oracle(e, big.(e) .* big.(u), lag) atol = 1.0e-10
        end
        # At zero lag the product shares the current residual, so its
        # expectation is not zero even for a correct model.
        @test ismissing(s.input_residual[1, 1])
        s
    end
    wave = [1.5 + (k % 3) * eps(1.5) for k in 1:24]
    drive = [7.0 + (k % 5) * 4eps(7.0) for k in 1:24]
    alternating = repeat([1.5, nextfloat(1.5)], 12)
    @test check(alternating, drive).acf[2] == -1.0
    signed = [(-1)^(k ÷ 4) * wave[k] for k in 1:24]     # same size, changing sign
    for scale in (1.0, 2.0^900, 2.0^-900)
        check(scale .* wave, scale .* drive)
        check(scale .* signed, drive)
    end
    check([sin(1.3k) for k in 1:24], [cos(0.7k) + 3 for k in 1:24])
    check([1.0e308 * sin(1.3k) for k in 1:24], [1.0e-300 * cos(0.7k) for k in 1:24])
    # An excursion outside the overlap must not set the reference inside it.
    check([wave[1:21]; 1.0e9; -1.0e9; 5.0], drive)

    d = Experiment([1.0, -1.0, 1.0, -1.0], fill(3.0, 4), 1.0)
    z = only(diagnostics(predict(Model(NARX([constant()]), d, [0.0]), d), d; maxlag = 4))
    @test z.acf[1] == 1.0 && all(ismissing, z.squared_acf) && all(ismissing, z.input)
    @test all(ismissing, z.acf[4:5])
end
