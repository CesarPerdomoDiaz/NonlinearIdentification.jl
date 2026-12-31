using NonlinearIdentification, Test

@testset "Standardized selection uses the working precision" begin
    choices = (
        affine = NARX([constant(), U(1)]),
        quadratic = NARX([constant(), U(1), U(1)^2]),
    )
    for (T, b) in ((Float32, 0), (Float32, 2^20), (Float64, 2^20))
        function trial(j)
            u = [circshift(repeat(T[-1, 0, 1, 0], 16), j); zero(T)]
            y = [T(b); T(b) .+ T(4) .* u[1:(end - 1)] .^ 2 .- T(2)]
            Experiment(y, u, 1.0; id = "trial-$j")
        end
        choose(; kwargs...) = compare_direct(
            choices, trial.(1:3); horizon = 1,
            preprocess = :standardize, kwargs...
        )
        cv = choose(margin = 0)
        @test cv.summary[1].loss ≈ 2
        @test cv.summary[2].loss < 1.0e-10
        @test cv.best == cv.chosen == :quadratic
        @test 0 < cv.tie_tolerance < 1.0e-7
        @test eltype(only(cv.model.model.equations).coefficients) == Float64
        @test choose(margin = 2.1).chosen == :affine
        @test choose(margin = 2.1, max_loss = 1).chosen == :quadratic
    end
    for offset in (0.0f0, 1.0f6)
        pair(id, s) = Experiment(offset .+ 4.0f0 .* Float32[0;s], Float32[s;0], 1.0; id)
        ds = [pair("a", [1, -1, 1, -1]), pair("b", [-1, -1, 1, 1])]
        cv = compare_direct(
            (flat = NARX([constant()]), affine = choices.affine), ds;
            horizon = 1, preprocess = :standardize, margin = 0
        )
        @test cv.summary[1].loss == 4 && cv.summary[2].loss < 1.0e-9
        @test cv.best == cv.chosen == :affine
    end
end

@testset "Ties depend on the scored targets only" begin
    c = [(NARX([constant()]), LeastSquares()), (NARX([U(1)]), LeastSquares())]
    rec(y0; id = "case") = Experiment(Float32[y0, 1, 1, 1, 1, 1], Float32[1, 1, 1, 0, 0, 0], 1.0; id)
    runs = [tune(c, rec(y0); split = :chronological, cutoffs = [3]) for y0 in (1, 1.0e6, 1.0e30)]
    @test allequal([h.loss for h in r.history] for r in runs)
    @test all(r -> r.best == 1 && r.ties == [1], runs)
    @test allequal(r.tie_tolerance for r in runs)
    @test 0 < runs[1].tie_tolerance < 1.0e-4
    # The same holds for the initialization of every grouped validation record.
    grouped = [tune(c, [rec(1; id = "a"), rec(y0; id = "b")]) for y0 in (1, 1.0e6)]
    @test all(r -> r.ties == [1], grouped)
    @test grouped[1].tie_tolerance == grouped[2].tie_tolerance
    # Targets skipped by a longer horizon are not scored either.
    late(y) = Experiment(Float32[1, 1, 1, 1, y, y, 1, 1, 1, 1], ones(Float32, 10), 1.0; id = "h")
    h3 = [tune(c, late(y); split = :chronological, cutoffs = [4], objective = :horizon, horizon = 2) for y in (1, 1.0e6)]
    @test h3[1].tie_tolerance == h3[2].tie_tolerance

    # The floor follows each output's scale and the weights of the loss.
    two(a) = Experiment([0 1 1 1 1; 0 a a a a], [1.0, 1, 1, 1, 1], 1.0; id = "t$a")
    both = [(NARX([constant()]), LeastSquares()), (NARX([U(1)]), LeastSquares())]
    r = tune(both, [two(1000.0), two(1000.0 + 1.0e-9)]; scales = [1.0, 1000.0])
    @test r.ties == [1, 2]
    @test r.tie_tolerance ≈ 64eps() rtol = 1.0e-3

    # A failed candidate never ties, and nothing ties if every candidate fails.
    blow = (NARX([Y(1)^2]), LeastSquares())
    grow = [Experiment([2.0, 4.0, 16.0, 256.0, 65536.0], zeros(5), 1.0; id = "g$i") for i in 1:2]
    failing = tune([blow, blow], grow; limit = 10)
    @test isnothing(failing.best) && isempty(failing.ties) && isnan(failing.tie_tolerance)
    mixed = tune([blow, (NARX([constant()]), LeastSquares())], grow; limit = 2.0e4)
    @test mixed.best == 2 && mixed.ties == [2]
end

@testset "Issue times are compared exactly" begin
    for (t0, Ts) in ((1.7e9, 1.0e-6), (1.7e9, 0.1), (0.0, 0.1), (-5.0, 0.25))
        t = t0 .+ Ts .* (0:7)
        d = Experiment(zeros(8), collect(1.0:8), Ts; id = "a", timestamps = t)
        m = Model(NARX([U(0)]; contemporaneous = [1]), d, [1.0])
        seen = Experiment(d.y[:, 1:6], d.u[:, 1:6], Ts; id = "a", timestamps = d.timestamps[1:6])
        at(x; kw...) = InputPlan([(origin = 6, issued_at = x, values = [9.0])], Ts; id = "a", kw...)
        fixed(x; kw...) = InputPlan(d.u, Ts; id = "a", issued_at = x, kw...)
        origin = d.timestamps[6]
        for plan in (at, fixed)
            for early in (origin, prevfloat(origin), origin - Ts, -Inf)
                p = forecast(m, seen, plan(early); horizon = 1)
                @test p.status === :ok && p.clock_tolerance == p.lateness == 0
                @test !(:late_inputs in p.warnings)
            end
            for late in (nextfloat(origin), nextfloat(origin, 2), d.timestamps[7])
                @test_throws ArgumentError forecast(m, seen, plan(late); horizon = 1)
            end
            # A tolerance is an explicit request and stays visible.
            late = nextfloat(origin)
            p = forecast(m, seen, plan(late; clock_tolerance = Ts / 4); horizon = 1)
            @test p.status === :ok && p.clock_tolerance == Ts / 4 && p.lateness == late - origin > 0
            @test :late_inputs in p.warnings
            @test occursin("clock tolerance", sprint(show, MIME"text/plain"(), p))
            q = forecast(m, seen, plan(origin; clock_tolerance = Ts / 4); horizon = 1)
            @test q.clock_tolerance == Ts / 4 && q.lateness == 0 && !(:late_inputs in q.warnings)
            @test_throws ArgumentError forecast(m, seen, plan(origin + 0.6Ts; clock_tolerance = 0.49Ts); horizon = 1)
        end
        for bad in (-Ts, NaN, Inf, Ts / 2)
            @test_throws ArgumentError at(origin; clock_tolerance = bad)
        end
    end
end

@testset "Issue times in rolling scores and validation folds" begin
    n = 24
    u = [sin(1.7k) for k in 1:n]
    # Recorded times wander by up to 10 ms around the nominal grid.
    stamps = 1.7e9 .+ (0:(n - 1)) .+ [k == 1 ? 0.0 : 0.01 * (-1)^k for k in 1:n]
    rec(id) = Experiment([0.0; u[1:(end - 1)]], u, 1.0; id, timestamps = stamps, atol = 0.05)
    d = rec("a")
    c = [(NARX([U(1)]), LeastSquares())]
    m = Model(NARX([U(1)]), d, [1.0])
    plan(shift; id = "a", kw...) = InputPlan(
        [
            (origin = o, issued_at = shift(d.timestamps[o]), values = [u[o + 1]])
                for o in 1:(n - 1)
        ], 1.0; id, kw...
    )
    chrono = (; split = :chronological, cutoffs = [12], objective = :horizon, horizon = 2)
    group = (; objective = :horizon, horizon = 2)
    pair(shift; kw...) = [plan(shift; id, kw...) for id in ("a", "b")]
    @test predict(m, d; horizon = 2, plan = plan(identity)).status === :ok
    @test tune(c, d; chrono..., plans = plan(identity)).best == 1
    @test tune(c, rec.(["a", "b"]); group..., plans = pair(identity)).best == 1
    @test_throws ArgumentError predict(m, d; horizon = 2, plan = plan(nextfloat))
    @test_throws ArgumentError tune(c, d; chrono..., plans = plan(nextfloat))
    @test_throws ArgumentError tune(c, rec.(["a", "b"]); group..., plans = pair(nextfloat))
    # One late revision among punctual issues is enough.
    once(t) = t == d.timestamps[15] ? nextfloat(t) : t
    @test_throws ArgumentError tune(c, d; chrono..., plans = plan(once))
    ok = tune(c, d; chrono..., plans = plan(once; clock_tolerance = 1.0e-3))
    s = only(only(ok.history[1].folds).scores)
    @test s.clock_tolerance == 1.0e-3 && 0 < s.lateness < 1.0e-6 && :late_inputs in s.warnings
    @test :late_inputs in ok.history[1].trajectory_warnings
    rows = scorecard(m, d; horizons = 2, simulation = false, plans = plan(nextfloat; clock_tolerance = 1.0e-3))
    @test !(:late_inputs in rows[1].warnings) && :late_inputs in rows[2].warnings
    # Inputs that the equation never needs cannot be late.
    lagged = Model(NARX([U(2)]), d, [1.0])
    @test predict(lagged, d; horizon = 2, plan = plan(t -> t + 0.5)).lateness == 0
end

@testset "An undefined innovation probe is a diagnostic, not a crash" begin
    zero(i) = Experiment(zeros(8), 1.0; id = string(i))
    ds = zero.(1:2)
    spec(f) = NARX([constant(), basis(:f, f, E(1))])
    root = spec(x -> sqrt(-x))
    m = Model(root, ds[1], [0.0, 1.0])
    @test all(iszero, innovations(m, ds[1]))
    probe = innovation_check(m, ds[1])
    @test probe.status === :invalid_domain && probe.first_invalid == 3
    @test isnan(probe.peak_gain) && isnan(probe.tail_gain)
    r = fit(root, ds, ELS())
    @test !r.converged && r.reason === :rank_deficient
    @test all(c -> c.status === :invalid_domain && c.first_invalid == 3, r.checks)
    @test :undefined_probe in r.warnings && !(:possible_noninvertibility in r.warnings)
    cv = tune([(NARX([constant()]), LeastSquares()), (root, ELS())], ds)
    @test cv.best == 1 && cv.ties == [1] && isinf(cv.history[2].loss)
    @test all(f -> f.reason === :rank_deficient, cv.history[2].folds)
    # Numerical overflow is a divergence. Mistakes in a callback still surface.
    huge = innovation_check(Model(spec(x -> x > 0 ? Inf : 0.0), ds[1], [0.0, 1.0]), ds[1])
    @test huge.status === :diverged && huge.first_invalid == 3
    for err in (ErrorException("bug"), InterruptException(), BoundsError())
        buggy = spec(x -> x > 0 ? throw(err) : 0.0)
        @test_throws typeof(err) innovation_check(Model(buggy, ds[1], [0.0, 1.0]), ds[1])
        @test_throws typeof(err) tune([(NARX([constant()]), LeastSquares()), (buggy, ELS())], ds)
    end
end
