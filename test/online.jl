using Test, LinearAlgebra, Random, NonlinearIdentification
using NonlinearIdentification: Term

@testset "Streaming QR fits" begin
    rng = MersenneTwister(503)
    trial(i) = Experiment(randn(rng, 2, 100 + i), randn(rng, 2, 100 + i), 0.01; id = i)
    ds = trial.(1:4)
    spec = NARX(
        [
            [constant(), Y(2), U(4), U(1, 2)^2],
            [Y(1, 2), basis(:sine, sin, U(2)), U(1) * Y(2), U(3, 2), U(1)],
        ]
    )
    s = OnlineQR(spec, ds[1])
    @test_throws ArgumentError fit(s)
    for (i, d) in enumerate(ds)
        push!(s, d)
        @test s.nrows == sum(length, ds[1:i]) - 4i
        for solver in (LeastSquares(), LeastSquares(ridge = 0.1), FROLS(max_terms = 3))
            a, b = fit(s, solver), fit(spec, ds[1:i], solver)
            for (p, q) in zip(a.equations, b.equations)
                @test p.terms == q.terms
                @test p.coefficients ≈ q.coefficients atol = 2.0e-12
            end
        end
    end
    d = first(ds)
    direct = OnlineQR(spec, d; horizon = 7)
    for t in 1:length(d)
        push!(direct, d.y[:, t], d.u[:, t])
    end
    @test forecast(fit(direct), d).values ≈ forecast(fitdirect(spec, d; horizon = 7), d).values
    λ = 0.965
    z = OnlineQR(spec, d; forgetting = λ)
    push!(z, d)
    model = fit(z)
    for i in 1:2
        a = designmatrix(spec, d; output = i)
        w = sqrt.(λ .^ ((z.nrows - 1):-1:0))
        @test model.equations[i].coefficients ≈ (a.X .* w) \ (a.y .* w) atol = 1.0e-12
    end
    @test_throws ArgumentError OnlineQR(spec, d; forgetting = 0.0)
    @test_throws ArgumentError OnlineQR(spec, d; max_bytes = 1)
    @test_throws ArgumentError push!(z, Experiment(d.y, d.u, 0.2))
    @test_throws DimensionMismatch push!(z, 1.0, 1.0)
    @test_throws ArgumentError push!(z, [NaN, 0.0], [0.0, 0.0])
    @test z.seen == length(d)
    f = Experiment(zeros(2, 3), ones(3), 1.0)
    fail = OnlineQR(NARX([[constant()], [basis(:root, sqrt, U(0))]]; contemporaneous = [1]), f)
    push!(fail, [1.0, 2.0], 1.0)
    old = equation(fit(fail))
    @test_throws EstimationError push!(fail, [1.0, 4.0], -1.0)
    @test fail.nrows == fail.seen == 1
    @test equation(fit(fail)) == old
    push!(fail, [1.0, 4.0], 1.0)
    @test fit(fail).equations[2].coefficients[1] ≈ 3.0
    a = OnlineQR(NARX([Y(1)]), Experiment(1.0:3.0, 1.0))
    @test_throws ArgumentError OnlineQR(NARX([E(1)]), Experiment(1.0:3.0, 1.0))
    for k in 1:500
        push!(a, sin(k))
    end
    bytes = Base.summarysize(a)
    for k in 501:2000
        push!(a, sin(k))
    end
    @test Base.summarysize(a) == bytes
    reset_history!(a)
    push!(a, 500.0)
    @test a.nrows == 1999 && a.seen == 1
end

@testset "Acquisition timestamps and streaming discontinuities" begin
    rng = MersenneTwister(118)
    samples = setdiff(1:501, [19, 22, 23, 24, 44, 199, 212, 350, 490])
    y = randn(rng, 501)
    u = randn(rng, 501)
    t = 1.7e9 .+ 0.01 .* samples
    parts = split_gaps(y[samples], u[samples], 0.01; timestamps = t)
    template = first(parts.records)
    s = NARX([constant(), U(1), U(2)^2, Y(1)])
    for h in (nothing, 3)
        a = OnlineQR(s, template; on_gap = :reset, horizon = h)
        for (i, k) in enumerate(samples)
            push!(a, y[k], u[k]; timestamp = t[i])
        end
        long = filter(d -> length(d) > a.warmup, parts.records)
        @test a.gaps == length(parts.breaks) == 7
        @test a.nrows == sum(length(d) - a.warmup for d in long)
        @test a.seen == length(last(parts.records))
        @test a.last_time == last(t)
        online = isnothing(h) ? fit(a) : fit(a).model
        batch = isnothing(h) ? fit(s, long) : fitdirect(s, long; horizon = h).model
        @test only(online.equations).coefficients ≈ only(batch.equations).coefficients atol = 1.0e-12
    end
    @test_throws ArgumentError OnlineQR(s, template; on_gap = :skip)
    @test_throws ArgumentError OnlineQR(s, template; atol = 0.005)
    a = OnlineQR(s, template)
    push!(a, 2.0, 1.0; timestamp = 0.0)
    @test_throws ArgumentError push!(a, 2.0, 1.0; timestamp = 0.02)
    @test_throws ArgumentError push!(a, 2.0, 1.0)
    @test a.last_time == 0.0 && a.gaps == 0 && a.seen == 1
    push!(a, 2.0, 1.0; timestamp = 0.01)
    @test a.seen == 2
    reset_history!(a)
    push!(a, 2.0, 1.0)
    @test_throws ArgumentError push!(a, 2.0, 1.0; timestamp = 0.02)

    dt = 0.1
    b = OnlineQR(NARX([U(2)]), Experiment([0.0], [0.0], dt; atol = 0.002); on_gap = :reset)
    push!(b, 2.0, 3.0; timestamp = 0.0)
    push!(b, 3.0, 4.0; timestamp = 0.1015)
    for time in (0.1015, -1.0, NaN, Inf, 0.11, 0.203, missing)
        @test_throws ArgumentError push!(b, 0.0, 0.0; timestamp = time)
    end
    # A rejected gap sample must not erase a valid history or age a fit.
    @test_throws ArgumentError push!(b, 5.0, NaN; timestamp = 0.5)
    @test b.gaps == 0 && b.seen == 2 && b.last_time == 0.1015
    push!(b, 6.0, 5.0; timestamp = 0.2)
    @test only(only(fit(b).equations).coefficients) ≈ 2.0
    push!(b, 8.0, 6.0; timestamp = 0.5)
    @test b.gaps == 1 && b.seen == 1 && b.nrows == 1
    @test_throws ArgumentError push!(b, 8.0, 6.0; timestamp = 0.4)
    push!(b, 10.0, 7.0; timestamp = 0.6)
    push!(b, 12.0, 8.0; timestamp = 0.7)
    @test b.nrows == 2
    @test only(only(fit(b).equations).coefficients) ≈ 2.0
    reset_history!(b)
    @test b.gaps == 1 && isnothing(b.last_time)
end

@testset "Online subsets share rows, not coefficient positions" begin
    rng = MersenneTwister(962)
    d = Experiment(randn(rng, 2, 92), randn(rng, 92), 1.0)
    g(f) = Y(1) * basis(:shape, f, U(1))
    union_spec = NARX([[Y(4), U(1), constant(), g(sin)], [Y(2), Y(3, 2), U(1)^2]])
    subset = NARX([[g(sin), constant()], [U(1)^2, Y(2)]]; warmup = 4)
    for h in (nothing, 3)
        a = OnlineQR(union_spec, d; horizon = h, forgetting = 0.97)
        b = OnlineQR(subset, d; horizon = h, forgetting = 0.97)
        plan = OnlineSubset(a, subset)
        @test_throws ArgumentError fit(plan)
        @test_throws ArgumentError fit(a, subset)
        push!(a, d)
        push!(b, d)
        old = deepcopy(a.factors)
        for solver in (LeastSquares(), LeastSquares(ridge = 0.1), FROLS(max_terms = 1, forced = [1]))
            m, n = fit(a, subset, solver), fit(b, solver)
            prepared = fit(plan, solver)
            x, y = isnothing(h) ? (m, n) : (m.model, n.model)
            z = isnothing(h) ? prepared : prepared.model
            @test all(
                p.terms == q.terms && p.selected == q.selected &&
                    p.coefficients == q.coefficients for (p, q) in zip(z.equations, x.equations)
            )
            for (p, q) in zip(x.equations, y.equations)
                @test p.terms == q.terms
                @test p.selected == q.selected
                @test p.rank == q.rank
                @test p.coefficients ≈ q.coefficients atol = 2.0e-12
            end
            empty!(first(x.equations).terms[1].args)
        end
        @test old == a.factors
        @test length(subset.terms[1][1].args) == 2
        @test length(a.spec.terms[1][4].args) == 2
        @test_throws ArgumentError fit(a, NARX([[g(cos)], [Y(2)]]; warmup = 4))
        @test_throws ArgumentError fit(a, NARX([[Y(4)], [U(1)]]))
        @test_throws ArgumentError fit(a, NARX([[U(1)], [Y(2)]]))
        @test_throws ArgumentError fit(a, NARX([[U(1)], [Y(2)]]; warmup = 5))
        @test_throws ArgumentError fit(a, NARX([Term[], [Y(2)]]; warmup = 4))
    end
end

@testset "Prepared subsets follow accepted updates" begin
    d = Experiment([0.0], [0.0], 1.0)
    a = OnlineQR(
        NARX([constant(), U(0), Y(1)]; contemporaneous = [1]), d;
        forgetting = 0.93, on_gap = :reset
    )
    s = NARX([U(0), constant()]; contemporaneous = [1], warmup = 1)
    plan = OnlineSubset(a, s)
    ref = OnlineQR(s, d; forgetting = 0.93, on_gap = :reset)
    empty!(s.terms[1])
    empty!(s.contemporaneous)
    @test_throws ArgumentError OnlineSubset(a, NARX([U(2)]))
    @test_throws ArgumentError OnlineSubset(a, NARX([U(0)]; warmup = 1))
    @test_throws ArgumentError OnlineSubset(a, NARX([Y(1), U(1)]))
    for k in (1, 2, 3, 4, 8, 9, 10, 11, 12)
        for state in (a, ref)
            push!(state, sin(k), cos(k); timestamp = k)
        end
        k == 1 && continue
        model = fit(plan)
        eq = only(model.equations)
        @test model.contemporaneous == [1]
        @test eq.terms == [U(0), constant()]
        @test eq.coefficients ≈ only(fit(ref).equations).coefficients atol = 1.0e-12
        @test_throws ArgumentError push!(a, 1.0, NaN; timestamp = k + 1)
        @test only(fit(plan).equations).coefficients == eq.coefficients
    end
    @test a.nrows == 7 && a.gaps == 1
    old = fit(plan)
    saved = copy(only(old.equations).coefficients)
    reset_history!(a)
    push!(a, 5.0, 1.0)
    @test only(fit(plan).equations).coefficients == saved
    push!(a, 20.0, 2.0)
    @test only(fit(plan).equations).coefficients != saved
    @test only(old.equations).coefficients == saved
end

@testset "Reuse the full triangular factor only after screening" begin
    rng = MersenneTwister(4268)
    for h in (nothing, 3), delta in (1.0, 1.0e-10, 0.0)
        x = randn(rng, 256)
        u = permutedims(hcat(x, x .+ delta .* randn(rng, 256)))
        d = Experiment(randn(rng, 256), u, 1.0)
        spec = NARX([constant(), U(1), U(1, 2)])
        a = OnlineQR(spec, d; horizon = h, forgetting = 0.994)
        push!(a, d)
        saved = deepcopy(a.factors)
        eq(m) = only((isnothing(h) ? m : m.model).equations)
        auto = eq(fit(a))
        # A complete subset still uses the general solver on compressed data.
        general = eq(fit(a, spec))
        @test auto.rank == general.rank == (delta == 0 ? 2 : 3)
        @test auto.condition == general.condition
        @test auto.stop == general.stop
        if delta == 1
            @test auto.coefficients ≈ general.coefficients rtol = 1.0e-12
            @test auto.coefficients ≈ eq(fit(a, LeastSquares(method = :qr))).coefficients rtol = 1.0e-12
            @test norm(auto.coefficients - general.coefficients, Inf) < 1.0e-10
        else
            @test auto.condition > inv(sqrt(eps(Float64)))
            @test auto.coefficients == eq(fit(a, LeastSquares(method = :svd))).coefficients
        end
        for solver in (LeastSquares(ridge = 0.2), LeastSquares(method = :qr), LeastSquares(method = :svd))
            @test eq(fit(a, solver)).coefficients ≈ eq(fit(a, spec, solver)).coefficients rtol = 1.0e-14
        end
        @test saved == a.factors
    end
end

@testset "Online layout metadata survives independent snapshots" begin
    for T in (Float32, Float64)
        d = Experiment(
            T[1, 2, 3, 4], T[2 4 6 8; 1 4 9 16], 0.25;
            ynames = ["angle"], unames = ["power", "speed"],
            yunits = ["rad"], uunits = ["W", "m/s"], availability = (:scheduled, :forecast)
        )
        a = OnlineQR(NARX([U(1), U(1, 2)]), d)
        push!(a, d)
        m = fit(a)
        @test m.Ts == d.Ts == a.layout.Ts
        for key in (:ynames, :unames, :yunits, :uunits, :availability)
            labels = getproperty(m, key)
            source = getproperty(d, key)
            live = getproperty(a.layout, key)
            @test labels == source == live
            @test source !== live
            empty!(labels)
            @test !isempty(live) && live == source == getproperty(fit(a), key)
        end
        push!(a, d)
        @test a.nrows == 6
    end
end

# Two Float32 sensors that differ by their rounding. A state works in Float64 and could keep both, with
# gains that cancel. It has to decide like a batch fit, by the coarsest record.
@testset "Online fits decide the rank by the precision of the records" begin
    flags(m) = only((m isa DirectModel ? m.model : m).equations)
    batch(spec, ds, horizon, solver) = flags(isnothing(horizon) ? fit(spec, ds, solver) : fitdirect(spec, ds, solver; horizon))
    # Which of two sensors that agree to the last digit a selection takes first is a tie.
    function same(e, ref)
        @test (e.rank, e.rank_range, length(e.selected)) == (ref.rank, ref.rank_range, length(ref.selected))
        @test Set(e.warnings) == Set(ref.warnings)
        :ill_conditioned in ref.warnings || @test e.coefficients ≈ ref.coefficients rtol = 1.0e-3
    end
    spec = NARX([U(1, 1), U(1, 2)])
    for k in (2, 40), seed in 1:5
        rng = Xoshiro(seed)
        a = 1 .+ 0.3 .* randn(rng, 200)
        u = Float32.(permutedims([a a .* (1 .+ k * eps(Float32) .* randn(rng, 200))]))
        y = Float32.(permutedims(a .+ 0.05 .* randn(rng, 200)))
        d, wide = Experiment(y, u, 1.0; id = "a"), Experiment(Float64.(y), Float64.(u), 1.0; id = "b")
        for horizon in (nothing, 1, 3)
            state(ds...) = (s = OnlineQR(spec, d; horizon); foreach(d -> push!(s, d), ds); s)
            samples = OnlineQR(spec, wide; horizon)
            foreach(i -> push!(samples, y[:, i], u[:, i]), axes(y, 2))
            for solver in (LeastSquares(), LeastSquares(method = :svd), LeastSquares(ridge = 1.0e-3), FROLS(max_terms = 2, min_err = 0))
                ref = batch(spec, d, horizon, solver)
                @test solver isa LeastSquares && solver.ridge > 0 || !isempty(ref.warnings) || k == 2 && solver isa FROLS
                same(flags(fit(state(d), solver)), ref)
                same(flags(fit(samples, solver)), ref)
                # Numbers that are known to be exact beyond Float32 keep both sensors.
                @test isempty(flags(fit(state(wide), solver)).warnings)
                # One record in Float32 is enough, in any order.
                both = batch(spec, [d, wide], horizon, solver)
                same(flags(fit(state(d, wide), solver)), both)
                same(flags(fit(state(wide, d), solver)), both)
                @test (both.rank, Set(both.warnings)) == (ref.rank, Set(ref.warnings))
            end
        end
        @test isempty(flags(fit(push!(OnlineQR(NARX([U(1, 1)]), d), d))).warnings)
    end
    # Another lost direction, an idle input, a copy or a steady channel, must not hide the pair.
    rng = Xoshiro(3)
    a = 1 .+ 0.3 .* randn(rng, 200)
    pair = [a a .* (1 .+ 2eps(Float32) .* randn(rng, 200))]
    y = Float32.(permutedims(a .+ 0.05 .* randn(rng, 200)))
    for (extra, free) in ((zeros(200), false), (a, false), (fill(101325.0, 200), true))
        u = Float32.(permutedims([pair extra]))
        d = Experiment(y, u, 1.0)
        three = NARX([free ? [constant()] : [];[U(1, j) for j in 1:3]])
        for solver in (LeastSquares(), LeastSquares(ridge = 1.0e-14))
            e, ref = flags(fit(push!(OnlineQR(three, d), d), solver)), flags(fit(three, d, solver))
            @test e.rank == ref.rank == 1 + free && :rank_deficient in e.warnings
            @test maximum(abs, e.coefficients) < 3
        end
        # Without the second sensor nothing is left to warn about but the lost direction.
        sound = NARX([free ? [constant()] : [];[U(1, 1), U(1, 3)]])
        @test :ill_conditioned ∉ flags(fit(push!(OnlineQR(three, d), d), sound)).warnings
    end
    # The limit of `:ill_conditioned` is that of a batch fit, and a factor of two on either side decides.
    warned(spec, u, solver = LeastSquares()) = (
        d = Experiment(y, Float32.(permutedims(u)), 1.0);
        :ill_conditioned in flags(fit(push!(OnlineQR(spec, d), d), solver)).warnings
    )
    unit(X) = X ./ transpose([norm(c) for c in eachcol(X)])
    weakness(X) = (S = svdvals(unit(X)); last(S) / first(S) / sqrt(eps(Float32)))
    h = randn(rng, 200)
    near(m) = [a a .* (1 .+ m .* h)]
    m = 1.0e-3 / weakness(near(1.0e-3))
    @test warned(spec, near(m / 2)) && !warned(spec, near(2m))
    # Short parallel columns make the plain design look better than the one of unit length.
    many(m) = [near(m) 0.2 .* a .* (1 .+ 0.3 .* randn(Xoshiro(4), 200, 10))]
    X = many(1.4e-3 / weakness(many(1.0e-3)) / 2)
    @test weakness(X) < 0.8 && cond(X) * sqrt(eps(Float32)) < 1
    @test warned(NARX([U(1, j) for j in 1:12]), X)
    # A sensor in Pa that hardly moves. Its own penalty is tiny in that unit, and a free
    # constant has none, so nothing holds their difference.
    steady = 1.0e5 .* (1 .+ 1.0e-4 .* h)
    beside = NARX([constant(), U(1, 1)])
    @test warned(beside, steady[:, :], LeastSquares(ridge = 1.0))
    @test !warned(beside, steady[:, :], LeastSquares(ridge = 1.0, penalize_intercept = true))
    # A subset in another order and in unlike units decides like the batch fit of its terms.
    u = Float32.(permutedims([randn(rng, 200) 1.0e6 .* pair[:, 1] 1.0e-3 .* randn(rng, 200) 1.0e6 .* pair[:, 2]]))
    d = Experiment(y, u, 1.0)
    four = push!(OnlineQR(NARX([U(1, j) for j in 1:4]), d), d)
    for columns in ([4, 3, 2], [2, 4], [3, 1, 2], [4, 1], [3, 4, 1, 2])
        subset = NARX([U(1, j) for j in columns])
        for solver in (LeastSquares(), FROLS(max_terms = 4, min_err = 0))
            e, ref = flags(fit(four, subset, solver)), flags(fit(subset, d, solver))
            @test e.rank == ref.rank == length(columns) - (2 in columns && 4 in columns)
            @test Set(e.warnings) == Set(ref.warnings)
        end
    end
    # The coarsest numbers so far, for inputs and outputs apart. Counts are exact.
    fine, single = eps(), Float64(eps(Float32))
    state = OnlineQR(spec, Experiment(y, u[1:2, :], 1.0))
    @test (state.origin.y, state.origin.u) == ([fine], [fine, fine])
    push!(state, y[:, 1], [1, 2])
    @test (state.origin.y, state.origin.u) == ([single], [fine, fine])
    push!(state, y[:, 1], Real[1, 2.0f0])
    @test (state.origin.y, state.origin.u) == ([single], [fine, single])
    push!(state, 1.0, Float16[1, 2])
    @test (state.origin.y, state.origin.u) == ([single], Float64[eps(Float16), eps(Float16)])
    state = OnlineQR(spec, Experiment(y, u[1:2, :], 1.0))
    d = Experiment(randn(Xoshiro(1), Float32, 1, 100), randn(Xoshiro(2), Float32, 2, 100), 1.0)
    push!(state, Experiment(Float64.(d.y), d.u, 1.0))
    @test (state.origin.y, state.origin.u) == ([fine], [single, single])
    # A rejected sample leaves the precision as it was.
    state = OnlineQR(spec, d)
    @test_throws Exception push!(state, Float32[NaN], Float32[1, 2])
    @test state.origin.y == [fine]
    push!(state, d)
    @test isempty(flags(fit(state)).warnings)
    reset_history!(state)
    @test state.origin.u == [single, single]
end

# A row passes one rotation for each term of the state before the last ones. With 150 terms its rounding was larger
# than what a pair may differ by, and a copy in another unit counted as a second signal.
@testset "Late terms of a large state keep their digits" begin
    for (P, forgetting) in ((60, 1.0), (150, 1.0), (60, 0.99)), seed in 1:3
        rng = Xoshiro(100P + seed)
        n = 3P
        a = randn(rng, n)
        X = [randn(rng, n, P - 2) a a .* rand(rng, (3.7, 0.01, 7.5006))]
        d = Experiment(a .+ 0.1randn(rng, n), permutedims(X), 1.0)
        state = push!(OnlineQR(NARX([U(0, j) for j in 1:P]; contemporaneous = 1:P), d; forgetting), d)
        pair = NARX([U(0, P - 1), U(0, P)]; contemporaneous = 1:P)
        e = only(fit(state, pair).equations)
        @test (e.rank, e.rank_range, e.warnings) == (1, 1:1, [:rank_deficient])
        @test only(fit(state, pair, FROLS(max_terms = 2, min_err = 0)).equations).selected in ([1], [2])
        # The factor against one from exact sums, weighted by the forgetting.
        w = [big(forgetting)^(big(n - i) / 2) for i in 1:n]
        G = Float64.(sum(w[i]^2 .* big.(X[i, (P - 1):P]) .* big.(X[i, (P - 1):P])' for i in 1:n))
        R = first(state.factors)
        factor = [i <= j ? big(R[i, j]) + big(R[j + 1, i]) : big(0.0) for i in 1:P, j in (P - 1):P]
        # The decay rounds the weight of a whole row, for all its columns alike.
        @test Float64.(factor'factor) ≈ G rtol = (forgetting < 1 ? n : 32) * eps()
    end
end

@testset "A time without its keyword is not a sample" begin
    free = OnlineQR(NARX([Y(1)]), Experiment([1.0, 2.0, 3.0], nothing, 1.0))
    driven = OnlineQR(NARX([Y(1), U(1)]), Experiment([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0))
    push!(free, 1.0)
    push!(driven, 1.0, 2.0)
    for call in (
            () -> push!(free, 0.8, nothing, 1.0), () -> push!(driven, 0.8, 2.0, 1.0), () -> push!(driven, 0.8, 2.0, 1.0, 3.0),
            () -> push!(driven, 0.8, 2.0, 1.0; timestamp = 1.0),
        )
        @test_throws r"timestamp=t" call()
    end
    @test free.seen == driven.seen == 1
    @test push!(free, 0.8; timestamp = nothing).seen == 2
end

@testset "Many lags of an input that rests" begin
    # Equal columns leave the rounding of a rounding, 1e-16 of it at each lag. After some twenty lags
    # that is below the smallest normal number, and it is no reason to stop.
    for T in (Float64, Float32), level in (293.15, -0.37, 1.0e-3), forgetting in (1.0, 0.99), p in (20, 40)
        rng = Xoshiro(p)
        u = [k <= 150 ? level : level * (1 + 0.3randn(rng)) for k in 1:500]
        y = zeros(500)
        for k in 3:500
            y[k] = 0.5y[k - 1] + (u[k - 1] - 0.4u[k - 2]) / level + 0.01randn(rng)
        end
        d = Experiment(T.(y), T.(u), 1.0)
        spec = NARX([[constant(), Y(1)];[U(l) for l in 1:p]])
        state = OnlineQR(spec, d; forgetting)
        for k in 1:500
            push!(state, d.y[1, k], d.u[1, k])
        end
        q = only(fit(state).equations)
        @test q.rank == p + 2 && state.nrows == 500 - p
        m = designmatrix(spec, Experiment(Float64.(d.y), Float64.(d.u), 1.0))
        w = [forgetting^((length(m.y) - i) / 2) for i in eachindex(m.y)]
        @test q.coefficients ≈ (w .* m.X) \ (w .* m.y) rtol = 1.0e-6
    end
    # A channel in a tiny unit still raises the error.
    tiny = Experiment(randn(Xoshiro(1), 30), permutedims(1.0e-309 .* [randn(Xoshiro(2), 30) randn(Xoshiro(3), 30)]), 1.0)
    @test_throws EstimationError push!(OnlineQR(NARX([U(1, 1), U(1, 2)]), tiny), tiny)
end
