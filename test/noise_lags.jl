using NonlinearIdentification, Test, Random

@testset "Noise terms of a generated library" begin
    library = NARX(ylags = 1:2, ulags = 1:1, elags = [1, 3], basis = PolynomialBasis(2))
    plain = NARX(ylags = 1:2, ulags = 1:1, basis = PolynomialBasis(2))
    rng = Xoshiro(5520901)
    runs = map(1:3) do i
        u, x = randn(rng, 200), zeros(200)
        for k in 2:200
            x[k] = 0.7x[k - 1] + u[k - 1]
        end
        Experiment(x + 0.3randn(rng, 200), u, 0.1; id = "run $i")
    end
    # The keyword is short for a list written by hand.
    offered = designmatrix(plain, runs).terms
    by_hand = NARX([offered; E(1); E(3)])
    for solver in (ELS(), ELS(selector = FROLS(max_terms = 2)))
        a, b = fit(library, runs, solver), fit(by_hand, runs, solver)
        @test a.converged && coefnames(a) == coefnames(b) && coef(a) == coef(b) && a.stderr == b.stderr
        @test coefnames(a)[(end - 1):end] == ["e1[k-1]", "e1[k-3]"] && a.model.warmup == 3
    end
    # FROLS chooses among the others only, and every noise term stays.
    kept = fit(library, runs, ELS(selector = FROLS(max_terms = 2)))
    @test Set(coefnames(kept)) == Set(["y1[k-1]", "u1[k-1]", "e1[k-1]", "e1[k-3]"])
    @test length(NARX(elags = 1:2).elags) == 2 && isempty(NARX().elags) && isempty(NARX(elags = []).elags)
    text = sprint(show, MIME"text/plain"(), library)
    @test occursin("noise lags: 1, 3", text) && occursin("warmup 3", text)
    @test !occursin("noise", sprint(show, MIME"text/plain"(), plain))

    @test_throws "write 1:2 for all lags" NARX(elags = 2)
    @test_throws "one list of positive lags" NARX(elags = 0:1)
    @test_throws "one list of positive lags" NARX(elags = [1:2, 1:1])
    @test_throws "duplicate channel lag" NARX(elags = [1, 1])
    for solver in (LeastSquares(), FROLS())
        @test_throws "only be fitted by ELS" fit(library, runs, solver)
    end
    @test_throws "only be fitted by ELS" design_report(library, runs)
    @test_throws "cannot have noise terms" fitdirect(library, runs; horizon = 2)
    @test_throws "cannot have noise terms" OnlineQR(library, first(runs))
    @test_throws "without noise terms" refine(kept, runs)
    @test_throws "elags=1:2" fit(plain, runs, ELS())
    two = Experiment(randn(rng, 2, 50), randn(rng, 50), 0.1)
    @test_throws "one output" fit(library, two, ELS())
end

# The examples of the manual with other runs. Noise of the sensor spoils a plain fit, and the noise terms repair it.
@testset "A search with noise terms" begin
    function motor(id, seed; noise)
        rng = Xoshiro(seed)
        throttle, speed = repeat(rand(rng, 0:0.1:1, 40), inner = 10), zeros(400)
        for k in 2:400
            speed[k] = 0.9speed[k - 1] + 2throttle[k - 1] - 0.05speed[k - 1]^2
        end
        Experiment(speed + noise * randn(rng, 400), throttle, 0.1; id, ynames = "speed", unames = "throttle")
    end
    lags, basis = (ylags = 1:2, ulags = 1:2), PolynomialBasis(2)
    error_of(r, d) = only(metrics(simulate(r, d), d)).rmse
    errors = map(1:10) do s
        train, clean = motor("train", 5521000 + s; noise = 0.3), motor("test", 5522000 + s; noise = 0.0)
        plain = fit(NARX(; lags..., basis), train, FROLS(max_terms = 3))
        with_noise = fit(NARX(; lags..., elags = 1:2, basis), train, ELS(selector = FROLS(max_terms = 3)))
        error_of(plain, clean), error_of(with_noise, clean)
    end
    middle(v) = sort(v)[cld(end, 2)]
    @test middle(last.(errors)) < 0.4middle(first.(errors))

    function spring(id, seed; noise = 0.005)
        rng = Xoshiro(seed)
        force = repeat(2 .* rand(rng, 120) .- 1, inner = 5)
        x, v, position = 0.0, 0.0, zeros(600)
        for k in 1:600
            position[k] = x
            for _ in 1:20
                v += 0.0025 * (6force[k] - 0.6v - 9x - 30x^3)
                x += 0.0025v
            end
        end
        Experiment(position + noise * randn(rng, 600), force, 0.05; id, ynames = "position", unames = "force")
    end
    for s in (5523000, 5523100)
        runs, test = [spring("run $i", s + i) for i in 1:4], spring("test", s + 9)
        cubic = PolynomialBasis(3)
        plain = tune([(NARX(; lags..., basis = cubic), FROLS(max_terms = n)) for n in 3:8], runs; refit = true)
        with_noise = tune([(NARX(; lags..., elags = 1:2, basis = cubic), ELS(selector = FROLS(max_terms = n))) for n in 4:6], runs; refit = true)
        @test error_of(with_noise, test) < 0.2error_of(plain, test)
    end
end

@testset "The shorter model of a search" begin
    row(loss, kept) = (; loss, candidate = (NARX([constant(), Y(1), U(1)]), FROLS()), folds = [(; converged = true, selected = [collect(1:kept)])])
    named(rows, best) = NonlinearIdentification._shorter((; history = rows, best))
    @test named([row(1.0, 3), row(1.005, 2), row(1.009, 1)], 1) == 3
    @test named([row(1.0, 3), row(1.02, 2), row(Inf, 1)], 1) === nothing
    @test named([row(1.0, 1), row(1.0, 2)], 1) === nothing
end
