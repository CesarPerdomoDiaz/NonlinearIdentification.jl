using NonlinearIdentification, LinearAlgebra, Test

@testset "Probe geometry across units and direct horizons" begin
    s = NARX([U(1), U(1, 2)])
    # All training rows are multiples of (a,b). In normalized coordinates
    # the row space is span(1,1) for every positive pair of scales.
    for (a, b, x, y) in (
            (1.0, 1.0, 1.0, 1.0), (1.0e200, 1.0e200, 1.0e-200, 1.0e-200),
            (1.0e-200, 1.0e-200, 1.0e200, 1.0e200), (1.0e240, 1.0e-250, 1.0e230, 1.0e-260),
            (1.0, 1.0, nextfloat(0.0), nextfloat(0.0)),
        )
        train = Experiment(zeros(8), repeat([a, b], 1, 8), 1.0)
        probe = Experiment(zeros(5), [x x x 0.0 0.0; -y 0.0 y 0.0 0.0], 1.0)
        for blockrows in (0, 2)
            r = design_report(s, train; probe, blockrows, probe_leverage = true)
            @test r.rank == 1
            @test getproperty.(r.probes, :relative_residual) ≈ [1.0, inv(sqrt(2)), 0.0, 0.0] atol = 3.0e-14 rtol = 0
            @test all(row -> ismissing(row.leverage), r.probes)
        end
    end

    # An orthogonal projection residual cannot detect extrapolation from a
    # full rank design. Check sensitivity against the exact linear formula.
    line = NARX([constant(), U(1)])
    a = Experiment(zeros(5), [0.0, 1.0, 2.0, -7.0, 2.0], 1.0; id = "first")
    b = Experiment(zeros(4), [3.0, 4.0, 8.0, 3.0], 1.0; id = "second")
    q = Experiment(zeros(5), [2.0, 12.0, -8.0, 0.0, 0.0], 1.0)
    @test_throws ArgumentError design_report(line, a; probe_leverage = true)
    @test !hasproperty(first(design_report(line, a; probe = q).probes), :leverage)
    for blockrows in (0, 1), preprocess in (:none, :standardize)
        r = design_report(line, [a, b]; horizon = 2, probe = q, blockrows, preprocess, probe_leverage = true)
        @test getproperty.(r.probes, :target) == [3, 4, 5]
        @test maximum(getproperty.(r.probes, :relative_residual)) < 3.0e-14
        @test getproperty.(r.probes, :leverage) ≈ [0.2, 10.2, 10.2] rtol = 3.0e-14
        self = design_report(line, [a, b]; horizon = 2, probe = [a, b], blockrows, preprocess, probe_leverage = true)
        @test getproperty.(self.probes, :leverage) ≈ [0.6, 0.3, 0.2, 0.3, 0.6] atol = 3.0e-14
    end
    for v in (1.0e-140, 1.0e140, 1.0e200)
        d = Experiment(zeros(5), ones(5), 1.0)
        w = Experiment(zeros(2), [v, 0.0], 1.0)
        r = design_report(NARX([U(1)]), d; probe = w, probe_leverage = true)
        @test only(r.probes).leverage ≈ (v / 2)^2 rtol = 5.0e-14
    end
end

@testset "Bounded design buffer and independent probe weights" begin
    # Fixed nonlinear lag model. Recover the exact weights directly with a
    # 256-bit solve in unscaled coordinates, independent of the thin SVD.
    spec = NARX([constant(), Y(2), U(1), Y(2) * U(1)])
    rec(n, i) = Experiment(sin.((1:n) .* 0.131 .+ i), cos.((1:n) .* 0.07 .- i), 1.0; id = i)
    train = rec(256, 1)
    probe = rec(1024, 2)
    raw(d) = [
        f(t) for t in 2:(length(d) - 3), f in
            (t -> 1.0, t -> d.y[t - 1], t -> d.u[t], t -> d.y[t - 1] * d.u[t])
    ]
    A = BigFloat.(raw(train))
    Q = BigFloat.(raw(probe))
    weights = (A' * A) \ Q'
    ref = Float64[sum(Q[i, j] * weights[j, i] for j in 1:4) for i in axes(Q, 1)]
    for preprocess in (:none, :standardize)
        r = design_report(
            spec, train; probe, probe_leverage = true, horizon = 3, preprocess,
            blockrows = 8, max_bytes = 600
        )
        @test getproperty.(r.probes, :leverage) ≈ ref rtol = 2.0e-12
        @test getproperty.(r.probes, :target) == collect(5:length(probe))
        @test all(p -> p.record == probe.id && !p.unseen_column, r.probes)
    end
    @test_throws EstimationError design_report(
        NARX([basis(:root, sqrt, U(1))]),
        Experiment(ones(10), ones(10), 1.0); blockrows = 3, probe
    )
    @test_throws EstimationError design_report(
        NARX([basis(:f, x -> x < 0 ? Inf : x, U(1))]),
        Experiment(ones(10), ones(10), 1.0); blockrows = 3, probe
    )
end

@testset "Probe precision, raw histories and design-only compression" begin
    s = NARX([U(1)^2])
    for u in (1.0f-25, 1.0f20, 1.3f0), blockrows in (0, 1)
        a = Experiment(zeros(Float32, 3), fill(u, 3), 1.0; id = "narrow")
        b = Experiment(zeros(3), zeros(3), 1.0; id = "wide")
        for ds in ([a, b], [b, a])
            report = design_report(s, ds; probe = ds, blockrows, probe_leverage = true)
            @test all(
                p -> isapprox(
                    p.leverage, p.record == "narrow" ? 0.5 : 0.0;
                    atol = 16eps()
                ), report.probes
            )
            @test all(p -> p.relative_residual <= 16eps(), report.probes)
        end
    end
    linear = NARX([constant(), U(1)])
    x = repeat([-1.0e-260, 1.0e-260], 6)
    train = Experiment(x, x, 1.0)
    for blockrows in (0, 2)
        # Neither the unused output nor the last input belongs to a regressor.
        unused = Experiment(fill(1.0e100, 12), [x[1:11];1.0e100], 1.0)
        args = (; blockrows, preprocess = :standardize, probe_leverage = true)
        ref = design_report(linear, train; args..., probe = train)
        result = design_report(linear, train; args..., probe = unused)
        @test result.probes == ref.probes
        bad = Experiment(x, [1.0e100;x[2:end]], 1.0)
        @test_throws EstimationError design_report(linear, train; args..., probe = bad)
    end
    d = Experiment(fill(1.0e308, 32), collect(1.0:32.0), 1.0)
    full = design_report(linear, d)
    @test full.rank == 2
    for blockrows in (1, 8)
        r = design_report(linear, d; blockrows)
        @test r.rank == 2
        @test r.singular_values ≈ full.singular_values rtol = 2.0e-14
    end
    # The second record exceeds the budget. A callback which would run
    # on the first probe proves that rejection precedes row evaluation.
    f = basis(:verify, v -> v > 1 ? error("premature probe evaluation") : v, U(1))
    d0 = Experiment(zeros(5), ones(5), 1.0)
    early = Experiment(zeros(5), fill(2.0, 5), 1.0; id = "early")
    late = Experiment(zeros(1001), ones(1001), 1.0; id = "late")
    @test_throws ArgumentError design_report(
        NARX([constant(), f]), d0;
        probe = [early, late], max_bytes = 96
    )
    @test_throws ArgumentError design_report(linear, d0; output = true)
end
