using NonlinearIdentification, Test
using NonlinearIdentification: Term

@testset "Design rank, scale and collinearity" begin
    u = Float64[1, 2, -1, 4, 0, 3, -2, 7]
    inputs = permutedims(hcat(u, -2u, zeros(length(u))))
    d = Experiment(reverse(u), inputs, 0.05; unames = ["a", "b", "idle"])
    spec = NARX([U(1), U(1, 2), U(1, 3), constant()])
    r = design_report(spec, d)
    @test (r.rank, r.nterms, r.nrows, r.warmup) == (2, 4, 7, 1)
    @test !r.full_rank && isinf(r.condition)
    @test r.columns[1].nearest == 2 && r.columns[2].nearest == 1
    @test r.columns[1].cosine ≈ -1
    @test r.columns[3].constant && r.columns[3].zero
    @test r.columns[4].constant && !r.columns[4].zero
    @test ismissing(r.columns[3].cosine) && ismissing(r.columns[3].nearest)
    @test r.columns[2].term == "b[k-1]"
    @test r.columns[1].maximum == 4 # The last input is unused.
    @test r.rtol == 4eps(Float64)
    long = Float32.(1:10000)
    near = design_report(NARX([U(1), U(2)]), Experiment(long, long, 1.0f0))
    @test near.full_rank && near.rtol == 2eps(Float32)
    h = design_report(spec, d; horizon = 5)
    @test (h.nrows, h.warmup, h.columns[1].maximum) == (3, 5, 2)
    @test h.columns[1].term == "a[k-5]"
    @test_throws ArgumentError design_report(spec, d; horizon = length(d))
    @test d.u == inputs
    @test length(r.singular_values) == 4
    s = NARX([U(1), U(2), constant()])
    shifted = design_report(s, Experiment(u, u, 1.0))
    @test shifted.full_rank && shifted.rank == 3 && isfinite(shifted.condition)
    for factor in (1.0e-200, 1.0e200)
        scaled = design_report(s, Experiment(u, u .* factor, 1.0))
        @test scaled.singular_values ≈ shifted.singular_values
        @test scaled.condition ≈ shifted.condition
    end
    wide = design_report(s, Experiment(zeros(3), u[1:3], 1.0))
    @test wide.rank == 1 && wide.nrows == 1 && isinf(wide.condition)
    zero = design_report(NARX([U(1, 3)]), d)
    @test zero.rank == 0 && zero.cutoff == 0
    @test design_report(s, Experiment(u, u, 1.0); rtol = 0.99).rank == 1
    @test_throws ArgumentError design_report(s, d; output = 2)
    @test_throws ArgumentError design_report(s, d; max_bytes = 1)
    @test_throws ArgumentError design_report(s, d; rtol = NaN)
    @test_throws ArgumentError design_report(NARX([E(1)]), d)
    @test_throws ArgumentError design_report(NARX(Term[]), d)
end

@testset "Compressed diagnostics preserve raw ranges and aligned rows" begin
    ds = [Experiment(sin.((1:n) ./ 13), cos.((1:n) ./ 9), 0.1; id = n) for n in (250, 315)]
    calls = Ref(0)
    phi(x) = (calls[] += 1; x^2)
    spec = NARX([constant(), U(3), Y(1), basis(:quad, phi, U(2))])
    dense = design_report(spec, ds; horizon = 4)
    @test_throws ArgumentError design_report(spec, ds; horizon = 4, max_bytes = 2048)
    calls[] = 0
    slim = design_report(spec, ds; horizon = 4, max_bytes = 2048, blockrows = 16)
    # One call for each row, and three that tell what rounding does in the function.
    @test calls[] == 4slim.nrows && slim.nrows == dense.nrows == 553
    @test slim.rank == dense.rank
    @test slim.singular_values ≈ dense.singular_values atol = 1.0e-12
    for (x, y) in zip(dense.columns, slim.columns)
        @test (x.minimum, x.maximum, x.constant, x.zero) == (y.minimum, y.maximum, y.constant, y.zero)
        @test x.cosine ≈ y.cosine atol = 1.0e-12
    end
end

@testset "Row leverage across runs and direct horizons" begin
    # In a simple linear regression h_i = 1/n + (x_i-mean(x))^2 / Sxx.
    # Direct lead 2 uses inputs 1:3 and 1:2, discarding the two end inputs.
    a = Experiment(zeros(5), [0.0, 1.0, 2.0, 30.0, 40.0], 1.0; id = "first")
    b = Experiment(zeros(4), [3.0, 4.0, 30.0, 40.0], 1.0; id = "second")
    linear = NARX([constant(), U(1)])
    ds = [a, b]
    @test !hasproperty(design_report(linear, ds), :rows)
    for scale in (:none, :standardize)
        info = design_report(linear, ds; horizon = 2, preprocess = scale, leverage = true)
        @test info.rank == 2
        @test getproperty.(info.rows, :target) == [3, 4, 5, 3, 4]
        @test getproperty.(info.rows, :record) == ["first", "first", "first", "second", "second"]
        h = getproperty.(info.rows, :leverage)
        @test h ≈ [0.6, 0.3, 0.2, 0.3, 0.6] atol = 2.0e-12
        @test sum(h) ≈ info.rank
    end
    # A unique transition supports a direction by itself.
    pulse = Experiment(zeros(7), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1.0)
    x = design_report(NARX([U(1), U(1)^2]), pulse; leverage = true)
    @test x.rank == 1
    @test getproperty.(x.rows, :leverage) ≈ [0.0, 0.0, 1.0, 0.0, 0.0, 0.0] atol = 1.0e-12
    w = design_report(
        NARX([constant(), Y(1), U(1)]), Experiment([0.0, 1.0], [1.0, 0.0], 1.0);
        leverage = true
    )
    @test w.rank == 1 && only(w.rows).leverage ≈ 1
    z = design_report(NARX([Y(1)]), pulse; leverage = true)
    @test z.rank == 0 && all(iszero, getproperty.(z.rows, :leverage))
    @test_throws ArgumentError design_report(linear, ds; blockrows = 1, leverage = true)
    @test_throws ArgumentError design_report(linear, ds; max_bytes = 1, leverage = true)
end

@testset "Training row space at new forecast origins" begin
    s = NARX([constant(), U(1), U(1)^2])
    train = Experiment(zeros(10), repeat([-1.0, 1.0], 5), 1.0)
    a = Experiment(zeros(5), [-1.0, 0.0, 1.0, 90.0, 91.0], 1.0; id = "a")
    b = Experiment(zeros(3), [2.0, 0.0, 0.0], 1.0; id = "b")
    @test !hasproperty(design_report(s, train), :probes)
    for blockrows in (0, 2)
        r = design_report(
            s, train; horizon = 2, preprocess = :standardize, blockrows,
            leverage = blockrows == 0, probe = [a, b]
        )
        @test r.scaling.ucenter == [0.0] && r.scaling.uscale == [1.0]
        @test r.rank == 2 && r.nrows == 8
        @test getproperty.(r.probes, :target) == [3, 4, 5, 3]
        @test getproperty.(r.probes, :record) == ["a", "a", "a", "b"]
        @test getproperty.(r.probes, :relative_residual) ≈
            [0.0, 1 / sqrt(2), 0.0, 3 / sqrt(42)] atol = 1.0e-12
        if blockrows == 0
            @test sum(row.leverage for row in r.rows) ≈ 2
        end
    end
    # More columns than rows. The thin right vectors omit null directions.
    wide = design_report(s, Experiment(zeros(2), [-1.0, 1.0], 1.0); probe = a)
    @test wide.rank == 1
    @test wide.probes[1].relative_residual < 1.0e-12
    @test wide.probes[2].relative_residual ≈ sqrt(2 / 3)
    shifted = Experiment(zeros(8), repeat([8.0, 12.0], 4), 1.0)
    q = Experiment(zeros(3), [8.0, 10.0, 1.0e8], 1.0)
    shifted_report = design_report(s, shifted; probe = q, preprocess = :standardize)
    @test shifted_report.scaling.ucenter == [10.0] && shifted_report.scaling.uscale == [2.0]
    @test getproperty.(shifted_report.probes, :relative_residual) ≈ [0.0, 1 / sqrt(2)] atol = 1.0e-12
    flat = Experiment(zeros(4), zeros(4), 1.0)
    z = design_report(NARX([U(1)]), flat; probe = a)
    @test z.probes[1].unseen_column && ismissing(z.probes[1].relative_residual)
    @test !z.probes[2].unseen_column && z.probes[2].relative_residual == 0
    @test all(x -> x.relative_residual ≈ 1, design_report(s, train; rtol = 1.0, probe = a).probes)
    @test_throws ArgumentError design_report(s, train; probe = Experiment(zeros(4), zeros(4), 2.0))
    @test_throws ArgumentError design_report(s, train; probe = b, horizon = 3)
    @test_throws ArgumentError design_report(s, train; probe = [a, a])
    @test_throws ArgumentError design_report(s, b; probe = train, max_bytes = 100)
end

@testset "Which switches excite a five-lag quadratic?" begin
    spec = NARX(ylags = Int[], ulags = 1:5, basis = PolynomialBasis(2))
    # A separate ten-sample record per history, one target at k=10.
    # Trailing held values do not enter the regressors.
    for (levels, ranks, counts) in (
            ((-1.0, 0.0, 1.0), [15, 18, 20, 21], [216, 180, 108, 0]),
            ((-1.0, 1.0), [10, 13, 15, 16], [22, 16, 8, 0]),
        )
        grid = vec(collect(Iterators.product(ntuple(_ -> levels, 5)...)))
        runs = [
            Experiment(zeros(10), vcat(collect(h), fill(last(h), 5)), 1.0; id = i)
                for (i, h) in enumerate(grid)
        ]
        switches = [findall(x -> !iszero(x), diff(collect(h))) for h in grid]
        for stage in 0:3
            # A missing product of two differences is nonzero iff there
            # are two switches farther apart than the allowed spacing.
            outside = [length(c) > 1 && last(c) - first(c) > stage for c in switches]
            train = [runs[i] for i in eachindex(runs) if !outside[i] && length(switches[i]) <= 2]
            r = design_report(spec, train; probe = runs, horizon = 5, preprocess = :standardize, rtol = 1.0e-10)
            @test (r.rank, r.nterms, r.nrows) == (ranks[stage + 1], 21, length(train))
            @test all(x -> x.target == 10 && !x.unseen_column, r.probes)
            @test [x.relative_residual > 1.0e-9 for x in r.probes] == outside
            @test count(outside) == counts[stage + 1]
        end
    end
end
